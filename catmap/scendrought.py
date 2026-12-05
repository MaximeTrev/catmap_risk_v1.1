"""Scénario sécheresse : rejeu d'une période (début-fin, en mois entiers) sur un périmètre.

Pour chaque maille ERA5-Land (≈ 11 km) : indice d'humidité du sol (SWI relatif ou SSWI, référence 1951-2025) → indicateur observé sur la période (niveau, intensité,
variation) → période de retour de cette valeur par la loi GEV (moments L) ajustée sur la série annuelle du même indicateur, comme dans l'onglet Sécheresse.
Classe RGA observée : modèle ordinal calibré sur la carte du BRGM, appliqué à la valeur observée (même variable que les niveaux de retour utilisés pour l'ajustement).
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Callable, Optional

import numpy as np
import pandas as pd

from . import coastalhazard as ch
from . import drought as dg
from . import rainfall as rf
from . import rga
from . import runoff as rs

T_MAX = 10000.0
PREFIX = "scenario_secheresse"
STATUS = "scenario_secheresse_statut"
MAX_CELLS = 3000


def col(ind: str, idx: str, what: str = "val") -> str:
    return f"{PREFIX}_{ind}_{idx}_{'RP' if what == 'rp' else 'valeur'}"


# ───────────────────────────── fonctions pures ─────────────────────────────
def month_index(years: np.ndarray, months: np.ndarray) -> np.ndarray:
    return np.asarray(years, int) * 12 + np.asarray(months, int) - 1


def period_mask(years: np.ndarray, months: np.ndarray, start, end) -> np.ndarray:
    """Mois (entiers) touchés par [début, fin] : les données ERA5-Land sont mensuelles, un mois partiellement couvert est compté en entier."""
    a = start.year * 12 + start.month - 1
    b = end.year * 12 + end.month - 1
    mi = month_index(years, months)
    return (mi >= a) & (mi <= b)


def drop_series(s: np.ndarray, window: int) -> np.ndarray:
    d = np.full(len(s), np.nan)
    for j in range(len(s)):
        w = s[max(0, j - window + 1):j + 1]
        if np.isfinite(s[j]) and np.any(np.isfinite(w)):
            d[j] = np.nanmax(w) - s[j]
    return d


def annual_intensity_window(s: np.ndarray, years: np.ndarray, ref: np.ndarray, y_list, pct: float, n: int) -> np.ndarray:
    """Série annuelle de référence pour une période de n mois : pour chaque année, plus forte somme des écarts sous le percentile sur n mois glissants se terminant cette année-là
    (même durée que l'événement ; fenêtres incomplètes écartées)."""
    thr = np.nanpercentile(s[ref], pct)
    d = pd.Series(np.where(np.isfinite(s), np.maximum(0.0, thr - s), np.nan))
    roll = d.rolling(int(n), min_periods=int(n)).sum().to_numpy()
    return np.array([np.nanmax(roll[years == y]) if np.any(np.isfinite(roll[years == y])) else np.nan for y in y_list])


def rp_from_params(loc: float, al: float, k: float, yo: float) -> Optional[float]:
    """Période de retour (ans, entre 1 et 10 000) de ``yo`` pour une GEV de paramètres (loc, échelle, forme) : F = exp(−(1 − k(y − ξ)/α)^(1/k)), T = 1/(1 − F)."""
    if al <= 1e-12 or not np.isfinite(yo):
        return None
    if abs(k) < 1e-6:
        f = math.exp(-math.exp(-(yo - loc) / al))
    else:
        base = 1.0 - k * (yo - loc) / al
        if base <= 0:
            return T_MAX if k > 0 else 1.0
        f = math.exp(-base ** (1.0 / k))
    return float(min(max(1.0 / max(1.0 - f, 1.0 / T_MAX), 1.0), T_MAX))


def rp_of_value(annual: np.ndarray, ind: str, x: float) -> Optional[float]:
    """Période de retour (ans, entre 1 et 10 000) de la valeur ``x`` : GEV de moments L sur la série annuelle (niveau : on ajuste −x).
    None si moins de 30 années ou série constante."""
    a = np.asarray(annual, float)
    a = a[np.isfinite(a)]
    if len(a) < rf.MIN_YEARS or x is None or not np.isfinite(x):
        return None
    y = -a if ind == "niveau" else a
    yo = -x if ind == "niveau" else x
    loc, al, k = (float(v[0]) for v in rf.gev_fit(y[None, :]))
    return rp_from_params(loc, al, k, yo)


def observed(theta: np.ndarray, years: np.ndarray, months: np.ndarray, idx: str, ind: str, start, end, ref_years=(dg.START_YEAR, dg.END_YEAR),
             k: int = 3, pct: float = 20.0, window: int = 12) -> Optional[dict]:
    """Valeur observée de l'indicateur sur la période, série annuelle de référence et période de retour. None : série constante, vide ou période hors données."""
    ref = (years >= ref_years[0]) & (years <= ref_years[1])
    if not np.any(np.isfinite(theta[ref])) or np.nanmax(theta[ref]) - np.nanmin(theta[ref]) < 1e-9:
        return None
    s = dg.swi_relative(theta, ref, k) if idx == "swi" else dg.sswi(theta, months, ref, k)
    mask = period_mask(years, months, start, end)
    if not mask.any() or not np.any(np.isfinite(s[mask])):
        return None
    ylist = list(range(ref_years[0], ref_years[1] + 1))
    if ind == "niveau":
        val, ann = float(np.nanmin(s[mask])), dg.annual_level(s, years, ylist)
    elif ind == "intensite":
        thr = np.nanpercentile(s[ref], pct)
        val = float(np.nansum(np.maximum(0.0, thr - s[mask])))
        ann = annual_intensity_window(s, years, ref, ylist, pct, int(mask.sum()))
    else:
        d = drop_series(s, window)
        val, ann = float(np.nanmax(d[mask])), dg.annual_variation(s, years, ylist, window)
    return {"valeur": val, "T": rp_of_value(ann, ind, val)}


def check_data_period(start, end, last_ts_ms: int) -> None:
    last = datetime.fromtimestamp(last_ts_ms / 1000.0, tz=timezone.utc)
    if (start.year, start.month) > (last.year, last.month):
        raise ValueError(f"période postérieure aux données mensuelles ERA5-Land disponibles (dernier mois : {last:%m/%Y}).")


def months_in(start, end) -> int:
    return (end.year - start.year) * 12 + end.month - start.month + 1


def grid_cells(bbox: tuple, max_cells: int = MAX_CELLS) -> pd.DataFrame:
    """Centres de mailles ERA5-Land (0,05 + 0,1·n) dans la boîte (sud, ouest, nord, est), sous-échantillonnés régulièrement (pas multiple de 0,1°) pour tenir en ``max_cells``."""
    s, w, n, e = bbox
    if w > e:
        e += 360.0
    step = 1
    while True:
        la = np.arange(math.floor(s * 10) / 10 + 0.05, n, 0.1 * step)
        lo = np.arange(math.floor(w * 10) / 10 + 0.05, e, 0.1 * step)
        if len(la) * len(lo) <= max_cells or step > 200:
            break
        step += 1
    lo = np.where(lo > 180, lo - 360, lo)
    g = np.array([(a, b) for a in la for b in lo]) if len(la) * len(lo) else np.zeros((0, 2))
    return pd.DataFrame({"lat": np.round(g[:, 0], 4), "lon": np.round(g[:, 1], 4), "pas_mailles": step})


def rga_observed(res: pd.DataFrame, mode: str, rep: Optional[dict], src: str, aggr: str, sth: float, tsh: float, ind: str, idx: str) -> tuple[pd.DataFrame, str]:
    """Risque RGA observé : susceptibilité (argile) × aléa de la période (classe du SSWI de niveau observé), puis aggravants pente et arbre. Seul le SSWI de niveau a des classes d'aléa."""
    if (ind, idx) != ("niveau", "sswi"):
        return res, "les classes d'aléa n'existent que pour le SSWI de niveau : choisissez cet indice et cet indicateur."
    vc = col(ind, idx)
    if vc not in res:
        return res, "colonne de valeur observée absente."
    out = res.copy()
    try:
        c_ol = pd.to_numeric(out[dg.COLS["clay_ol"]], errors="coerce")
        sub = out
        if mode == "nofit":
            sub = out.copy()
            thr = dg.thresholds_for(src if src != "mean" else "ol")[0]
            sub[dg.COLS["clay_cls"]] = [dg.clay_class(v, thr) for v in rga.clay_values(out, src, dg.COLS["clay_ol"], dg.COLS["clay_sg"])]
        r = rga.risk(sub, mode, rep, src, dg.COLS["clay_cls"], pd.to_numeric(out[vc], errors="coerce").to_numpy(float), aggr,
                     pd.to_numeric(out[dg.COLS["slope"]], errors="coerce").to_numpy(float), pd.to_numeric(out[dg.COLS["tree"]], errors="coerce").to_numpy(float), sth, tsh,
                     dg.COLS["clay_ol"], dg.COLS["clay_sg"])
    except (ValueError, KeyError) as e:
        return res, str(e)
    out["scenario_rga_susceptibilite"] = r["susceptibilite"]
    out["scenario_rga_alea"] = r["alea"]
    out["scenario_rga_classe"] = r["classe"]
    if aggr != "none":
        out["scenario_rga_classe*"] = r["score"]                    # « * » : risque aggravé (pente et/ou arbres)
    return out, ""


# ───────────────────────────── Earth Engine ─────────────────────────────
def country_cells(ee, region, bbox_hint: Optional[tuple], max_cells: int = MAX_CELLS) -> pd.DataFrame:
    """Mailles dont le centre est dans la région (pays) : grille sur l'emprise, filtrée côté serveur."""
    b = region.bounds().getInfo()["coordinates"][0]
    lons, lats = [p[0] for p in b], [p[1] for p in b]
    g = grid_cells((min(lats), min(lons), max(lats), max(lons)), max_cells * 4)
    pts = [ee.Feature(ee.Geometry.Point([float(lo), float(la)]), {"i": int(i)}) for i, (la, lo) in enumerate(zip(g["lat"], g["lon"]))]
    keep: list = []
    for a in range(0, len(pts), 2000):
        res = ee.FeatureCollection(pts[a:a + 2000]).filterBounds(region).getInfo()
        keep += [int(f["properties"]["i"]) for f in res.get("features", [])]
    g = g.iloc[sorted(keep)].reset_index(drop=True)
    if len(g) > max_cells:                                         # sous-échantillonnage régulier supplémentaire
        g = g.iloc[np.linspace(0, len(g) - 1, max_cells).astype(int)].reset_index(drop=True)
    return g


def estimate(df: pd.DataFrame, lat_col: str, lon_col: str, ee_project: Optional[str], ee_account, start, end, indexes: list, inds: list, depth: str = "deep",
             k: int = 3, pct: float = 20.0, window: int = 12, with_static: bool = True, on_progress: Optional[Callable[[int, int], None]] = None,
             chunk: int = dg.CHUNK, workers: int = dg.WORKERS) -> tuple[pd.DataFrame, dict]:
    """Une requête par maille ERA5-Land (points d'une même maille regroupés). Colonnes ``scenario_secheresse_<indicateur>_<indice>_valeur`` et ``_RP``."""
    if depth not in dg.DEPTHS or not indexes or not inds or any(i not in dg.INDEXES for i in indexes) or any(i not in dg.INDICATORS for i in inds):
        raise ValueError("paramètre inconnu (profondeur, indice ou indicateur).")
    if k not in (1, 2, 3, 4, 6, 12) or not 1 <= pct <= 50 or not 2 <= window <= 24:
        raise ValueError("échelle (mois), percentile (1 à 50) ou fenêtre (2 à 24 mois) invalide.")
    if end < start:
        raise ValueError("la fin précède le début.")
    out = df.copy().reset_index(drop=True)
    lat = pd.to_numeric(out[lat_col], errors="coerce").to_numpy(float)
    lon = pd.to_numeric(out[lon_col], errors="coerce").to_numpy(float)
    valid = np.isfinite(lat) & np.isfinite(lon) & (abs(lat) <= 90) & (abs(lon) <= 180)
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    static, ok = dg._static_layers(ee) if with_static else (None, {})
    cells, _ = dg.era5_cells(ee_project, ee_account, lat, lon)
    groups: dict = {}
    for i in np.nonzero(valid)[0]:
        groups.setdefault(cells[i], []).append(int(i))
    keys = list(groups)
    batches = [[(j, float(lon[groups[keys[j]][0]]), float(lat[groups[keys[j]][0]])) for j in range(a, min(len(keys), a + chunk))] for a in range(0, len(keys), chunk)]
    series, stat, failed, times_ref, done = {}, {}, {}, [], 0

    def one_series(sub):
        t, s_ = dg._fetch_series(ee, sub, dg.DEPTHS[depth], dg.START_YEAR, dg.END_YEAR)
        times_ref[:] = times_ref or t
        return s_

    def one_static(sub):
        return dg._fetch_static(ee, sub, static, ok, dg.TREE_H_DEFAULT)
    pkeys: dict = {}                                            # terrain (argile, pente, arbres) lu pour chaque coordonnée, la série une seule fois par maille
    for i in np.nonzero(valid)[0]:
        pkeys.setdefault((round(float(lat[i]), 5), round(float(lon[i]), 5)), []).append(int(i))
    pu = list(pkeys)
    sb = [[(j, pu[j][1], pu[j][0]) for j in range(a, min(len(pu), a + dg.STATIC_CHUNK))] for a in range(0, len(pu), dg.STATIC_CHUNK)] if with_static else []
    jobs = [(one_series, b_, "s") for b_ in batches] + [(one_static, b_, "t") for b_ in sb]
    sfail = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(dg._robust, fn, b_): (b_, kind) for fn, b_, kind in jobs}
        for fu in as_completed(futs):
            b_, kind = futs[fu]
            try:
                got, bad_ = fu.result()
            except Exception as e:                              # noqa: BLE001
                got, bad_ = {}, {kk: f"{type(e).__name__}: {str(e)[:160]}" for kk, _, _ in b_}
            if kind == "s":
                series.update(got)
                failed.update(bad_)
            else:
                stat.update(got)
                sfail.update(bad_)
            done += 1
            if on_progress:
                on_progress(done, len(jobs))
    if not times_ref:
        raise ValueError("aucune série ERA5-Land lue : " + (next(iter(failed.values())) if failed else "périmètre vide ?"))
    check_data_period(start, end, times_ref[-1])
    dts = [datetime.fromtimestamp(t / 1000.0, tz=timezone.utc) for t in times_ref]
    years, months = np.array([d.year for d in dts]), np.array([d.month for d in dts])
    new = {}
    for ind in inds:
        for idx in indexes:
            new[col(ind, idx)] = [None] * len(out)
            new[col(ind, idx, "rp")] = [None] * len(out)
    for c_ in dg.COLS.values():
        new[c_] = [None] * len(out)
    status = ["ok"] * len(out)
    n_sea = 0
    for j, key in enumerate(keys):
        idxs = groups[key]
        if j in failed:
            for i in idxs:
                status[i] = "échec Earth Engine : " + failed[j]
            continue
        theta = series.get(j)
        if theta is None or len(theta) != len(years) or not np.any(np.isfinite(theta)):
            n_sea += len(idxs)
            for i in idxs:
                status[i] = "hors terre ou hors couverture (ERA5-Land sans valeur)"
            continue
        fill = {}
        got = False
        for idx in indexes:
            for ind in inds:
                r = observed(theta, years, months, idx, ind, start, end, (dg.START_YEAR, dg.END_YEAR), k, pct, window)
                if r is not None:
                    got = True
                    fill[col(ind, idx)] = round(r["valeur"], 4)
                    fill[col(ind, idx, "rp")] = None if r["T"] is None else round(r["T"], 2)
        if not got:
            for i in idxs:
                status[i] = "série constante (désert, glace ?) ou période sans donnée"
            continue
        for c_, v in fill.items():
            for i in idxs:
                new[c_][i] = v
    for jp, idxs in enumerate(pkeys.values()):
        s_ = stat.get(jp)
        if s_ is None:
            continue
        vals = {dg.COLS["clay_ol"]: rs._num(s_.get("clay_ol")), dg.COLS["clay_sg"]: rs._num(s_.get("clay_sg")), dg.COLS["tree"]: rs._num(s_.get("tree")), dg.COLS["slope"]: rs._num(s_.get("slope"))}
        for c_, v in vals.items():
            for i in idxs:
                new[c_][i] = v
    for i in range(len(out)):
        if not valid[i]:
            status[i] = "coordonnées invalides"
    for c_, v in new.items():
        out[c_] = v
    out[STATUS] = status
    return out, {"points": len(out), "mailles": len(keys), "echecs": len(failed), "hors_terre": n_sea, "mois_periode": months_in(start, end), "terrain_echecs": len(sfail),
                 "dernier_mois": f"{dts[-1]:%m/%Y}"}


def summary_text(res: pd.DataFrame, ind: str, idx: str) -> str:
    """Phrase du tableau de bord : période de retour médiane et maximale, part de mailles dans la classe la plus haute (mêmes classes que les autres scénarios)."""
    from . import scenario as scn
    c = col(ind, idx, "rp")
    if c not in res:
        return ""
    t = pd.to_numeric(res[c], errors="coerce").dropna().to_numpy(float)
    if len(t) == 0:
        return "Aucune maille avec une période de retour."
    sm = scn.rp_summary(t)
    return (f"Période de retour médiane : {sm['mediane']:.0f} ans. Période la plus haute : {sm['maximum']:.0f} ans "
            f"(classe « {sm['classe_haute']} » : {sm['part_classe_haute']:.1f} % des {sm['n']} mailles).")
