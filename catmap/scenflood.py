"""Hauteurs d'eau d'un événement d'inondation (rejeu historique) aux points d'un portefeuille : stagnation (ruissellement) et débordement.

Pluie : série horaire ERA5-Land de la maille du point sur la période choisie (``rainfall`` : ``total_precipitation_hourly``, m/h → mm/h).
Saturation du sol au début de la période, deux méthodes au choix :
* « era5 » : humidité du sol ERA5-Land 0–28 cm (couches 1 et 2, pondérées par l'épaisseur) à l'heure de début, comparée aux valeurs mensuelles du même mois sur 1951-2025 ;
  rang centile < 1/3 → condition AMC I (sec), > 2/3 → III (humide), sinon II (seuils de tiers : hypothèse CatMap, sans référence) ;
* « p5 » : pluie des 5 jours précédant la période (SCS, NEH-4 : seuils 36/53 mm en saison de végétation, 13/28 mm au repos ; saison de végétation = avril à septembre au nord de
  l'équateur, octobre à mars au sud, toujours en zone tropicale : approximation CatMap).
Stagnation : ruissellement SCS-CN cumulé (Q(P cumulée)) → volume amont × f → hydrogramme unitaire triangulaire du SCS (Tp = Δt/2 + 0,6 Tc) → bilan de la maille avec évacuation de
Manning (implicite) au pas de 30 min, jusqu'à 24 h après la fin → hauteur MAXIMALE (m). Débordement : pluie maximale sur la durée choisie → SCS-CN → débit de pointe → Manning
(largeur de Moody et Troutman) → hauteur − HAND (``depth.point_model``).
NON testé en réel (réseau bloqué) : parties pures testées ; ``getRegion`` d'Earth Engine à valider.
Limites : ERA5-Land (≈ 11 km) sous-estime les pluies convectives ; une série par maille ; les hyétogrammes réels ne sont pas redistribués dans la maille.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from typing import Callable, Optional

import numpy as np
import pandas as pd

from . import coastalhazard as ch
from . import depth as dp
from . import drought as dg
from . import rainfall as rf
from . import runoff as rs
from . import scenario as sc
from . import stagnation as sg

TileError = ch.TileError
SM_BANDS = ("volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2")
MONTHLY = "ECMWF/ERA5_LAND/MONTHLY_AGGR"
SAT_METHODS = {"era5": "Humidité du sol ERA5-Land au début", "p5": "Pluie des 5 jours précédents (SCS)"}
STEP_S = 1800.0                                  # pas du bilan de maille (2 par heure)
TAIL_H = 24
COLS = {"cumul": "scenario_cumul_mm", "pic": "scenario_pic_mm_h", "p5": "scenario_pluie_5j_mm", "sat": "scenario_saturation_centile", "amc": "scenario_amc",
        "s_ruiss": "scenario_stagnation_ruiss_mm", "s_vol": "scenario_stagnation_volume_m3", "s_h": "scenario_stagnation_hauteur_max_m",
        "d_ruiss": "scenario_debordement_ruiss_mm", "d_q": "scenario_debordement_debit_m3s", "d_chenal": "scenario_debordement_chenal_m",
        "d_h": "scenario_debordement_hauteur_m"}
STATUS = "scenario_statut"


# ───────────────────────────── fonctions pures ─────────────────────────────
def scs_q(p_mm: float, cn: float) -> float:
    if p_mm <= 0 or not 0 < cn <= 100:
        return 0.0
    s = 25400.0 / cn - 254.0
    ia = 0.2 * s
    return 0.0 if p_mm <= ia else (p_mm - ia) ** 2 / (p_mm - ia + s)


def runoff_increments(p_hourly, cn: float) -> np.ndarray:
    """Ruissellement horaire (mm) : différences du ruissellement SCS-CN de la pluie cumulée (le déficit initial Ia se remplit avant tout ruissellement)."""
    cum = np.cumsum(np.nan_to_num(np.asarray(p_hourly, float)))
    q = np.array([scs_q(float(c), cn) for c in cum])
    return np.diff(np.concatenate([[0.0], q]))


def unit_hydrograph(tc_h: float, dt_h: float = 1.0) -> np.ndarray:
    """Poids (somme 1) de l'hydrogramme unitaire triangulaire du SCS discrétisé au pas ``dt_h`` : Tp = Δt/2 + 0,6 Tc, base 2,67 Tp."""
    tp = dt_h / 2.0 + 0.6 * max(tc_h, 0.05)
    tb = 2.67 * tp
    n = int(math.ceil(tb / dt_h))
    edges = np.arange(n + 1) * dt_h

    def cdf(t):
        t = np.minimum(t, tb)
        return np.where(t <= tp, t * t / (tp * tb), 1.0 - (tb - t) ** 2 / (tb * (tb - tp)))
    w = np.diff(cdf(edges))
    return w / w.sum()


def route_series(inflow_m3s, n: float, slope: float, width_m: float, cell_m2: float, drain_mm_h: float = 0.0, step_s: float = STEP_S) -> tuple:
    """Bilan de la maille avec évacuation de Manning (Newton implicite), entrée horaire constante par heure. Renvoie (hauteur maximale m, hauteur finale m)."""
    s = min(max(slope, sg.SLOPE_BOUNDS[0]), sg.SLOPE_BOUNDS[1])
    k = width_m * math.sqrt(s) / n
    qdrain = drain_mm_h / 1000.0 / 3600.0 * cell_m2
    sub = int(round(3600.0 / step_s))
    a = step_s / cell_m2
    h = hmax = 0.0
    for q_in in inflow_m3s:
        for _ in range(sub):
            x = h
            for _ in range(12):
                fx = x - h - a * (q_in - qdrain - k * x ** (5 / 3))
                dfx = 1 + a * k * (5 / 3) * x ** (2 / 3)
                nx = max(0.0, x - fx / dfx)
                if abs(nx - x) < 1e-7:
                    x = nx
                    break
                x = nx
            h = x
            hmax = max(hmax, h)
    return hmax, h


def tc_hours(upa_km2: float, slope: float) -> float:
    a_mi2 = max(float(upa_km2), 1e-6) / 2.58999
    l_m = 1.4 * a_mi2 ** 0.6 * 1609.344
    s = min(max(slope, 0.001), 0.1)
    return max(0.1, 0.0195 * l_m ** 0.77 * s ** -0.385 / 60.0)


def stagnation_event(p_hourly, cn: float, upa: float, slope_deg: float, geom, lc, amc: str, width_m: float = sg.CELL_M, drain_mm_h: float = 0.0,
                     tail_h: int = TAIL_H) -> dict:
    """Stagnation d'un événement : hauteur maximale, ruissellement total (mm) et volume amont (m³) ; ``None`` si une donnée manque."""
    vals = (cn, upa, slope_deg)
    if any(v is None or not math.isfinite(float(v)) for v in vals) or not len(p_hourly):
        return {"ruiss": None, "volume": None, "hauteur": None}
    cn2 = sg.cn_amc(float(cn), amc)
    dq = runoff_increments(p_hourly, cn2)
    f = sg.f_from_geom(geom)
    slope = math.tan(math.radians(float(slope_deg)))
    tc = tc_hours(float(upa), slope)
    vol_h = dq / 1000.0 * float(upa) * 1e6 * f                    # m³ par heure de pluie
    w = unit_hydrograph(tc)
    q = np.convolve(vol_h, w)                                     # m³ par heure à l'entrée de la maille
    q = np.concatenate([q, np.zeros(tail_h)]) / 3600.0
    hmax, _ = route_series(q, sg.manning_n(lc), slope, width_m, sg.CELL_M ** 2, drain_mm_h)
    return {"ruiss": round(float(dq.sum()), 1), "volume": round(float(vol_h.sum()), 0), "hauteur": round(hmax, 3)}


def max_window(p_hourly, d_h: int) -> float:
    p = np.nan_to_num(np.asarray(p_hourly, float))
    if len(p) == 0:
        return 0.0
    d = min(int(d_h), len(p))
    return float(np.max(np.convolve(p, np.ones(d), mode="valid")))


def debordement_event(p_hourly, cn: float, upr: float, slope_deg: float, hand, amc: str, d_h: int = 24, manning: float = dp.MANNING_N) -> dict:
    """Débordement : pluie maximale sur ``d_h`` heures de l'événement, CN corrigé de l'humidité antérieure, chaîne de ``depth.point_model``."""
    if cn is None or not math.isfinite(float(cn)) or not len(p_hourly):
        return {"ruiss": None, "debit": None, "chenal": None, "eau": None}
    d = min(int(d_h), len(p_hourly))
    return dp.point_model(max_window(p_hourly, d), sg.cn_amc(float(cn), amc), upr, slope_deg, hand, float(d), manning)


def amc_from_percentile(pc: float) -> str:
    return "I" if pc < 1 / 3 else ("III" if pc > 2 / 3 else "II")


def growing_season(lat: float, month: int) -> bool:
    if abs(lat) <= 23.5:
        return True
    return 4 <= month <= 9 if lat > 0 else (month >= 10 or month <= 3)


def saturation(theta0: float, clim) -> Optional[float]:
    """Rang centile (0 à 1) de l'humidité de début parmi les valeurs mensuelles du même mois ; ``None`` si la climatologie manque."""
    c = np.asarray(clim, float)
    c = c[np.isfinite(c)]
    if len(c) < 20 or theta0 is None or not math.isfinite(theta0):
        return None
    return float((c <= theta0).mean())


def parse_region(rows: list, bands: list) -> pd.DataFrame:
    """Réponse de ``getRegion`` (liste de listes avec en-tête) → tableau trié par temps."""
    if not rows or len(rows) < 2:
        return pd.DataFrame(columns=["time"] + list(bands))
    d = pd.DataFrame(rows[1:], columns=rows[0])
    d["time"] = pd.to_datetime(d["time"], unit="ms", utc=True)
    return d[["time"] + list(bands)].sort_values("time").reset_index(drop=True)


# ───────────────────────────── Earth Engine ─────────────────────────────
def _cell_series(ee, lat: float, lon: float, start: date, end: date, sat: str) -> dict:
    pt = ee.Geometry.Point([lon, lat])
    t0 = datetime(start.year, start.month, start.day, tzinfo=timezone.utc)
    ta = t0 - timedelta(days=sc.ANTECEDENT_DAYS)
    t1 = datetime(end.year, end.month, end.day, tzinfo=timezone.utc) + timedelta(days=1)
    bands = [rf.BAND] + (list(SM_BANDS) if sat == "era5" else [])
    coll = ee.ImageCollection(rf.ERA5L).filterDate(ta.strftime("%Y-%m-%d"), t1.strftime("%Y-%m-%d")).select(bands)
    h = parse_region(coll.getRegion(pt, rf.SCALE_M).getInfo(), bands)
    out = {"hourly": h, "t0": t0, "t1": t1}
    if sat == "era5":
        m = start.month
        mc = ee.ImageCollection(MONTHLY).filter(ee.Filter.calendarRange(m, m, "month")).select(list(SM_BANDS))
        out["clim"] = parse_region(mc.getRegion(pt, rf.SCALE_M).getInfo(), list(SM_BANDS))
    return out


def _theta(l1, l2):
    return (7.0 * np.asarray(l1, float) + 21.0 * np.asarray(l2, float)) / 28.0


def event_inputs(cs: dict, lat: float, sat: str) -> dict:
    """Pluie de l'événement (mm/h), pluie des 5 jours précédents, condition d'humidité, centile de saturation à partir des séries d'une maille."""
    h = cs["hourly"]
    if h.empty:
        return {"p": np.array([]), "p5": None, "amc": None, "pc": None}
    t = h["time"]
    pr = h[rf.BAND].to_numpy(float) * 1000.0
    ev = (t >= cs["t0"]) & (t < cs["t1"])
    ant = t < cs["t0"]
    p5 = float(np.nansum(pr[ant.to_numpy()])) if ant.any() else None
    pc = None
    if sat == "era5" and "clim" in cs and not cs["clim"].empty:
        first = h[ev.to_numpy()].head(1)
        if len(first):
            th0 = float(_theta(first[SM_BANDS[0]].iloc[0], first[SM_BANDS[1]].iloc[0]))
            pc = saturation(th0, _theta(cs["clim"][SM_BANDS[0]], cs["clim"][SM_BANDS[1]]))
    if sat == "era5":
        amc = None if pc is None else amc_from_percentile(pc)
    else:
        amc = None if p5 is None else sc.scs_amc_from_antecedent(p5, growing_season(lat, cs["t0"].month))
    return {"p": pr[ev.to_numpy()], "p5": p5, "amc": amc, "pc": pc}


def estimate(df: pd.DataFrame, lat_col: str, lon_col: str, ee_project: Optional[str], ee_account, start, end, hazards=("stag", "deb"), sat: str = "era5",
             duration_h: int = 24, width_m: float = sg.CELL_M, drain_mm_h: float = 0.0, manning: float = dp.MANNING_N, gsw_min: float = sg.GSW_MIN_DEFAULT,
             on_progress: Optional[Callable[[int, int], None]] = None, workers: int = 4) -> tuple[pd.DataFrame, dict]:
    s, e = sc.check_period(start, end)
    if sat not in SAT_METHODS or not hazards or any(h not in ("stag", "deb") for h in hazards):
        raise ValueError("méthode de saturation ou aléa inconnu.")
    out = df.copy().reset_index(drop=True)
    lat = pd.to_numeric(out[lat_col], errors="coerce").to_numpy(float)
    lon = pd.to_numeric(out[lon_col], errors="coerce").to_numpy(float)
    valid = np.isfinite(lat) & np.isfinite(lon) & (abs(lat) <= 90) & (abs(lon) <= 180)
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    cells, origin = dg.era5_cells(ee_project, ee_account, lat[valid], lon[valid])
    cell_of = {i: c for i, c in zip(np.nonzero(valid)[0], cells)}
    rep = {}
    for i, c in cell_of.items():
        rep.setdefault(c, i)
    series, failed = {}, {}
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_cell_series, ee, float(lat[i]), float(lon[i]), s, e, sat): c for c, i in rep.items()}
        for fu in as_completed(futs):
            c = futs[fu]
            try:
                series[c] = fu.result()
            except Exception as ex:                             # noqa: BLE001
                failed[c] = f"{type(ex).__name__}: {str(ex)[:160]}"
            done += 1
            if on_progress:
                on_progress(done, len(rep) + 1)
    static: dict = {}
    pts = [(int(i), float(lon[i]), float(lat[i])) for i in np.nonzero(valid)[0]]
    jobs = []
    if "stag" in hazards:
        lay, bands = sg._layers(ee)
        jobs.append((lay, ["slope", "upa", "cn"] + [k for k in ("geom", "lc", "wth", "gsw") if bands.get(k)]))
    if "deb" in hazards:
        lay, has_hand = dp._layers(ee)
        jobs.append((lay, ["slope", "upr", "cn"] + (["hand"] if has_hand else [])))
    for lay, names in jobs:
        for a in range(0, len(pts), 200):
            for k, v in rs._point_values(ee, lay, pts[a:a + 200], names).items():
                static.setdefault(k, {}).update(v)
    if on_progress:
        on_progress(len(rep) + 1, len(rep) + 1)
    new = {c: [None] * len(out) for c in COLS.values()}
    status = ["ok"] * len(out)
    for i in range(len(out)):
        if not valid[i]:
            status[i] = "coordonnées invalides"
            continue
        c = cell_of[i]
        if c in failed:
            status[i] = "échec Earth Engine : " + failed[c]
            continue
        ins = event_inputs(series[c], float(lat[i]), sat)
        if not len(ins["p"]) or ins["amc"] is None:
            status[i] = "pluie ou saturation ERA5-Land indisponible (hors terre ?)"
            continue
        v = static.get(i, {})
        new[COLS["cumul"]][i] = round(float(np.nansum(ins["p"])), 1)
        new[COLS["pic"]][i] = round(float(np.nanmax(ins["p"])), 2)
        new[COLS["p5"]][i] = None if ins["p5"] is None else round(ins["p5"], 1)
        new[COLS["sat"]][i] = None if ins["pc"] is None else round(100 * ins["pc"], 0)
        new[COLS["amc"]][i] = ins["amc"]
        if "stag" in hazards:
            if sg.in_water(v.get("wth"), v.get("gsw"), gsw_min):
                status[i] = "dans un cours d'eau ou un plan d'eau permanent : voir Débordement"
            else:
                r = stagnation_event(ins["p"], rs._num(v.get("cn")), rs._num(v.get("upa")), rs._num(v.get("slope")), v.get("geom"), v.get("lc"), ins["amc"], width_m, drain_mm_h)
                new[COLS["s_ruiss"]][i], new[COLS["s_vol"]][i], new[COLS["s_h"]][i] = r["ruiss"], r["volume"], r["hauteur"]
        if "deb" in hazards:
            r = debordement_event(ins["p"], rs._num(v.get("cn")), rs._num(v.get("upr")), rs._num(v.get("slope")), rs._num(v.get("hand")), ins["amc"], duration_h, manning)
            new[COLS["d_ruiss"]][i], new[COLS["d_q"]][i], new[COLS["d_chenal"]][i], new[COLS["d_h"]][i] = r["ruiss"], r["debit"], r["chenal"], r["eau"]
    for c, x in new.items():
        out[c] = x
    out[STATUS] = status
    return out, {"points": len(out), "mailles": len(rep), "echecs": len(failed), "grille": origin, "saturation": sat, "periode": (str(s), str(e)),
                 "amc": pd.Series([x for x in new[COLS["amc"]] if x]).value_counts().to_dict()}
