"""Rafale d'un événement aux points d'un portefeuille, par maille ERA5 de 0,25° (Copernicus CDS), avec période de retour.

Pour chaque maille : série journalière de la rafale maximale (``10m_wind_gust_since_previous_post_processing``, maximum de l'heure écoulée) de 1940 à l'année de l'événement,
lue une fois et mise en cache (``wind.ensure_cells``). Rafale de l'événement = maximum journalier sur la période ; période de retour = valeur comparée à la GEV (moments L)
ajustée sur les maxima annuels de la même série (années d'au moins 330 jours), même inversion que les autres scénarios.

Limites : une requête CDS par maille (file d'attente, relance reprend où l'on s'est arrêté) : adapté à quelques dizaines de mailles, pas à un périmètre entier ; maille de 0,25°
(rafales lissées, extrêmes locaux sous-estimés) ; cache disque temporaire (perdu au redémarrage de l'application).
NON testé en réel (réseau bloqué) : tests avec séries synthétiques.
"""
from __future__ import annotations

from datetime import date
from typing import Callable, Optional

import numpy as np
import pandas as pd

from . import scendrought as sdr
from . import wind

Y0 = 1940
COLS = ("scenario_rafale_cellule", "scenario_rafale_max_ms", "scenario_rafale_T", "scenario_rafale_statut")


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


def estimate(df: pd.DataFrame, lat_col: str, lon_col: str, start: date, end: date, client, max_cells: int = 30, budget_s: float = 240.0,
             on_progress: Optional[Callable[[int, int], None]] = None) -> tuple[pd.DataFrame, dict]:
    y1 = max(end.year, 2000)
    pc = wind.cells_of_points(df[lat_col], df[lon_col])
    cells = list(dict.fromkeys(c for c in pc if c is not None))
    skipped = max(0, len(cells) - max_cells)
    cells = cells[:max_cells]
    got = wind.ensure_cells(cells, Y0, y1, client, budget_s=budget_s, on_progress=on_progress)
    res: dict = {}
    for c in got["done"]:
        res[c] = event_rp(wind.load_daily(wind.cell_path(c, Y0, y1)), start, end)
    out = df.copy().reset_index(drop=True)
    cell_txt, gust, rp, stat = [], [], [], []
    pend, errs = set(got["pending"]), got["errors"]
    for c in pc:
        if c is None:
            cell_txt.append(None), gust.append(np.nan), rp.append(np.nan), stat.append("coordonnées invalides")
            continue
        cell_txt.append(f"{c[0]:+.2f};{c[1]:+.2f}")
        if c in res:
            x, t = res[c]
            gust.append(np.nan if x is None else round(x, 2)), rp.append(np.nan if t is None else round(t, 1))
            stat.append("ok" if x is not None else "période hors de la série ERA5")
        elif c in errs:
            gust.append(np.nan), rp.append(np.nan), stat.append("échec CDS : " + str(errs[c])[:120])
        elif c in pend:
            gust.append(np.nan), rp.append(np.nan), stat.append("en attente (file CDS) : relancez")
        else:
            gust.append(np.nan), rp.append(np.nan), stat.append(f"maille au-delà de la limite de {max_cells} mailles")
    out[COLS[0]], out[COLS[1]], out[COLS[2]], out[COLS[3]] = cell_txt, gust, rp, stat
    return out, {"mailles": len(cells), "terminees": len(got["done"]), "en_attente": len(got["pending"]), "echecs": len(errs), "ignorees": skipped, "file_pleine": bool(got.get("queue_full"))}
