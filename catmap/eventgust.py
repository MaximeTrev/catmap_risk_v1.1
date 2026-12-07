"""Rafale d'un événement aux points d'un portefeuille, par maille ERA5 de 0,25° (Copernicus CDS), avec période de retour.

Pour chaque maille : série journalière de la rafale maximale (``10m_wind_gust_since_previous_post_processing``, maximum de l'heure écoulée) de 1940 à l'année de l'événement,
lue une fois et mise en cache (``wind.ensure_cells``). Rafale de l'événement = maximum journalier sur la période ; période de retour = valeur comparée à la GEV (moments L)
ajustée sur les maxima annuels de la même série (années d'au moins 330 jours), même inversion que les autres scénarios.

Avec un cache de GEV (``gustcache``) : une maille déjà ajustée n'exige qu'une courte requête (la période de l'événement) ; sinon historique complet 1940 à l'année dernière,
ajustement, enregistrement aux paliers choisis (tuiles de 10°, dépôt GitHub privé ou disque). Les paramètres sont ajustés sur 1940-année dernière, quel que soit l'événement.

Limites : une requête CDS par maille (file d'attente, relance reprend où l'on s'est arrêté) : adapté à quelques dizaines de mailles, pas à un périmètre entier ; maille de 0,25°
(rafales lissées, extrêmes locaux sous-estimés) ; cache disque temporaire (perdu au redémarrage de l'application).
NON testé en réel (réseau bloqué) : tests avec séries synthétiques.
"""
from __future__ import annotations

import time
from datetime import date
from typing import Callable, Optional

import numpy as np
import pandas as pd

from . import gustcache as gc
from . import scendrought as sdr
from . import wind

Y0 = 1940
COLS = ("scenario_rafale_cellule", "scenario_rafale_max_ms", "scenario_rafale_T", "scenario_rafale_statut", "scenario_rafale_source", "scenario_rafale_p98_ms", "scenario_rafale_indice")


def event_gust(daily: pd.Series, start: date, end: date) -> Optional[float]:
    """Rafale maximale (m/s) sur [début, fin] ; None si la série ne couvre pas la période ou n'a pas de valeur."""
    if daily is None or len(daily) == 0:
        return None
    a, b = pd.Timestamp(start), pd.Timestamp(end)
    if daily.index[0] > a or daily.index[-1] < b:
        return None
    seg = daily[(daily.index >= a) & (daily.index <= b)].dropna()
    return float(seg.max()) if len(seg) else None


def event_rp(daily: pd.Series, start: date, end: date) -> tuple[Optional[float], Optional[float]]:
    x = event_gust(daily, start, end)
    if x is None:
        return None, None
    ann = wind.annual_maxima(daily)
    return x, sdr.rp_of_value(ann.to_numpy(float), "intensite", x)


def fit_cell(daily: pd.Series) -> Optional[tuple]:
    """(loc, échelle, forme, n, première année, dernière année) de la GEV des maxima annuels, ou None (< 30 années, série constante)."""
    ann = wind.annual_maxima(daily)
    if len(ann) < sdr.rf.MIN_YEARS:
        return None
    loc, al, k = (float(v[0]) for v in sdr.rf.gev_fit(ann.to_numpy(float)[None, :]))
    if not (al > 1e-12):
        return None
    p98 = float(np.nanpercentile(daily.to_numpy(float), 98))        # percentile 98 de la rafale journalière maximale (tous les jours), pour l'indice de sévérité
    return loc, al, k, int(len(ann)), int(ann.index.min()), int(ann.index.max()), p98


def severity(x, p98) -> Optional[float]:
    """Indice de sévérité de type Klawa et Ulbrich (2003) : ``(v / v98 − 1)³`` si la rafale ``v`` dépasse le percentile 98 local ``v98`` de la rafale journalière maximale, sinon 0.
    Sans dimension, comparable d'une maille à l'autre ; fonction croissante de la rafale, donc même période de retour que la rafale."""
    try:
        x, p = float(x), float(p98)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(x) and np.isfinite(p) and p > 0):
        return None
    return float(max(x / p - 1.0, 0.0) ** 3)


def levels(rec, rps) -> dict:
    """Rafale par période de retour d'une GEV en cache (loc, échelle, forme, ...) : ``{rp: m/s}`` (même formule que ``wind.return_levels_annual``)."""
    p = {"xi": rec[0], "alpha": rec[1], "k": rec[2]}
    return {r: round(wind.gev_return_level(p, r), 2) for r in rps}


def build_event_request(lat: float, lon: float, start: date, end: date) -> dict:
    return {"variable": [wind.GUST_VAR], "location": {"longitude": float(lon), "latitude": float(lat)},
            "date": [f"{start.isoformat()}/{end.isoformat()}"], "data_format": "csv"}


def fetch_event(client, cell, start: date, end: date, tmp_dir=None) -> pd.Series:
    """Rafale journalière maximale de la seule période de l'événement (requête courte)."""
    tmp = (tmp_dir or wind.CACHE_DIR) / f"tmp_ev_{cell[0]}_{cell[1]}_{start}_{end}.dat"
    data = wind._retrieve(client, wind.TS_DATASET, build_event_request(cell[0], cell[1], start, end), tmp)
    return wind.daily_max(wind.parse_gust_series(data))


def estimate(df: pd.DataFrame, lat_col: str, lon_col: str, start: date, end: date, client, max_cells: int = 30, budget_s: float = 240.0,
             on_progress: Optional[Callable[[int, int], None]] = None, cache: Optional[gc.Cache] = None, checkpoint_pct: int = 10) -> tuple[pd.DataFrame, dict]:
    """Rafale de l'événement et période de retour aux points. Mailles en cache : requête courte ; sinon historique complet, ajustement, mise en cache.
    ``checkpoint_pct`` : enregistre le cache à chaque palier de ce pourcentage de mailles traitées (0 : seulement à la fin)."""
    cache = cache or gc.Cache(gc.LocalStore())
    ylast = date.today().year - 1
    pc = wind.cells_of_points(df[lat_col], df[lon_col])
    cells = list(dict.fromkeys(c for c in pc if c is not None))
    skipped = max(0, len(cells) - max_cells)
    cells = cells[:max_cells]
    t0 = time.time()
    res: dict = {}                 # cellule -> (x, T, source)
    errs: dict = {}
    pend: list = []
    queue_full = False
    n_hit = n_new = 0
    next_mark = checkpoint_pct if checkpoint_pct and checkpoint_pct > 0 else 101
    for i, c in enumerate(cells):
        if queue_full or time.time() - t0 > budget_s:
            pend.append(c)
            continue
        try:
            rec = cache.lookup(c)
            if rec is not None:
                ev = fetch_event(client, c, start, end)
                x = event_gust(ev, start, end)
                res[c] = (x, None if x is None else sdr.rp_from_params(rec[0], rec[1], rec[2], x), "cache", rec[6] if len(rec) > 6 else float("nan"))
                n_hit += 1
            else:
                got = wind.ensure_cells([c], Y0, ylast, client, budget_s=max(1.0, budget_s - (time.time() - t0)))
                if got["errors"]:
                    errs[c] = got["errors"][c]
                elif got["pending"]:
                    pend.append(c)
                    queue_full = bool(got.get("queue_full"))
                else:
                    daily = wind.load_daily(wind.cell_path(c, Y0, ylast))
                    par = fit_cell(daily)
                    if par is not None:
                        cache.put(c, *par)
                    if end.year > ylast:
                        daily = pd.concat([daily, fetch_event(client, c, start, end)]).sort_index()
                        daily = daily[~daily.index.duplicated(keep="last")]
                    x = event_gust(daily, start, end)
                    res[c] = (x, None if (x is None or par is None) else sdr.rp_from_params(par[0], par[1], par[2], x), "calculé", par[6] if par is not None else float("nan"))
                    n_new += 1
        except Exception as e:                                       # noqa: BLE001
            msg = str(e)
            if wind._QUEUE_FULL.search(msg):
                pend.append(c)
                queue_full = True
            else:
                errs[c] = f"{type(e).__name__}: {msg[:120]}"
        pct = 100.0 * (i + 1) / max(1, len(cells))
        if pct >= next_mark:
            cache.flush()
            while next_mark <= pct:
                next_mark += checkpoint_pct
        if on_progress:
            on_progress(i + 1, len(cells))
    cache.flush()
    out = df.copy().reset_index(drop=True)
    cell_txt, gust, rp, stat, src, p98c, idx = [], [], [], [], [], [], []
    pset = set(pend)
    for c in pc:
        if c is None:
            cell_txt.append(None), gust.append(np.nan), rp.append(np.nan), stat.append("coordonnées invalides"), src.append(""), p98c.append(np.nan), idx.append(np.nan)
            continue
        cell_txt.append(f"{c[0]:+.2f};{c[1]:+.2f}")
        if c in res:
            x, t, so, p98 = res[c]
            gust.append(np.nan if x is None else round(x, 2)), rp.append(np.nan if t is None else round(t, 1))
            stat.append("ok" if x is not None else "période hors de la série ERA5")
            src.append(so)
            sv = severity(x, p98) if x is not None else None
            p98c.append(round(float(p98), 2) if (p98 is not None and np.isfinite(p98)) else np.nan), idx.append(np.nan if sv is None else round(sv, 4))
        elif c in errs:
            gust.append(np.nan), rp.append(np.nan), stat.append("échec CDS : " + str(errs[c])[:120]), src.append(""), p98c.append(np.nan), idx.append(np.nan)
        elif c in pset:
            gust.append(np.nan), rp.append(np.nan), stat.append("en attente (file CDS) : relancez"), src.append(""), p98c.append(np.nan), idx.append(np.nan)
        else:
            gust.append(np.nan), rp.append(np.nan), stat.append(f"maille au-delà de la limite de {max_cells} mailles"), src.append(""), p98c.append(np.nan), idx.append(np.nan)
    out[COLS[0]], out[COLS[1]], out[COLS[2]], out[COLS[3]], out[COLS[4]], out[COLS[5]], out[COLS[6]] = cell_txt, gust, rp, stat, src, p98c, idx
    return out, {"mailles": len(cells), "terminees": len(res), "en_attente": len(pend), "echecs": len(errs), "ignorees": skipped, "file_pleine": queue_full,
                 "en_cache": n_hit, "calculees": n_new, "enregistrees": cache.saved, "cache_erreur": cache.last_error, "cache_durable": cache.persistent}
