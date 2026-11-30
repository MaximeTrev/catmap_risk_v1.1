"""Hauteur d'eau de ruissellement par point : bilan de volume au point (INDICATIF, ordre de grandeur, non validé).

Pour un point, une période de retour T et une durée de pluie D (celle de la pluie de période de retour ; la « fin de l'événement » est la fin de D) :
1. lame ruisselée par SCS-CN (NRCS, NEH-630 ch. 10) : S = 25400/CN − 254, Ia = 0,2 S, Q = (P − Ia)² / (P − Ia + S) ; CN de GCN250 (condition d'humidité moyenne,
   II) ramené à la condition sèche (I) ou saturée (III) au choix : CN_I = 4,2 CN / (10 − 0,058 CN), CN_III = 23 CN / (10 + 0,13 CN) ;
2. volume reçu : Q × aire amont MERIT Hydro × f, f = part de l'aire amont qui passe par la maille (MERIT n'a qu'un sens d'écoulement par pixel alors que l'eau se
   répartit sur plusieurs chenaux) ; f = 0,25 + 0,25 × score de géomorphon de Barjot et al. (2023), hypothèse CatMap sans référence ;
3. arrivée de l'eau : hydrogramme triangulaire SCS (Tp = D/2 + 0,6 Tc, base 2,67 Tp, Tc de Kirpich) tronqué à la fin de D ;
4. évacuation : écoulement en nappe de Manning hors de la maille, q_sortie = h^(5/3) · L · √S / n (L = largeur de sortie, 90 m par défaut ; n selon l'occupation
   du sol WorldCover, valeurs d'écoulement en nappe dans l'ordre de grandeur de USDA-NRCS TR-55) ; bilan dh/dt = (q_entrée − q_sortie(h)) / surface de la maille résolu par
   pas de temps (implicite) jusqu'à la fin de D ; la hauteur est celle à la fin de D ; capacité de réseau pluvial optionnelle (mm/h, 0 par défaut) ;
5. masque après calcul : les points situés dans un lit de cours d'eau ou un plan d'eau permanent (largeur MERIT Hydro > 0 ou occurrence d'eau JRC ≥ seuil) sont
   vidés (leur cas relève du débordement).

Limites : une maille qui évacue librement ne retient presque rien (la hauteur est surtout de l'écoulement en nappe, pas de la stagnation en cuvette : le MNT
mondial ne donne pas la forme locale) ; la hauteur dépend beaucoup de L et de n ; ni réseau pluvial réel, ni infiltration pendant l'événement au-delà du CN, ni
évacuation après la fin de D. NON testé en réel (réseau bloqué).
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Optional

import numpy as np
import pandas as pd

from . import coastalhazard as ch
from . import rainfall as rf
from . import runoff as rs

RISK = "stagnation"
TileError = ch.TileError
STATUS = "stagnation_statut"
GSW_ASSET = "JRC/GSW1_4/GlobalSurfaceWater"                   # bande occurrence (0-100 %)
GSW_MIN_DEFAULT = 50
CELL_M = 90.0
CELL_N_DEFAULT = None
SLOPE_BOUNDS = (0.001, 0.2)
AMC = {"I": "Sol sec (condition I)", "II": "Sol moyen (condition II, jeu GCN250 tel quel)", "III": "Sol saturé (condition III)"}
# écoulement en nappe, ordre de grandeur TR-55 (à relire) par classe WorldCover
N_BY_CLASS = {10: 0.40, 20: 0.24, 30: 0.15, 40: 0.17, 50: 0.05, 60: 0.05, 70: 0.011, 80: 0.03, 90: 0.24, 95: 0.40, 100: 0.15}
N_DEFAULT = 0.15
STEPS = 120
CHUNK = 200
WORKERS = 4
RAW = {"cn": "stagnation_cn", "upa": "stagnation_aire_km2", "f": "stagnation_f", "n": "stagnation_manning", "tc": "stagnation_tc_h"}


def col(kind: str, n: int, T: int) -> str:
    return f"{RISK}_d{n}h_RP{T}_" + {"ruiss": "ruiss_mm", "volume": "volume_m3", "hauteur": "hauteur_m"}[kind]


def cn_amc(cn: float, amc: str = "II") -> float:
    if amc == "I":
        return 4.2 * cn / (10 - 0.058 * cn)
    if amc == "III":
        return 23 * cn / (10 + 0.13 * cn)
    if amc == "II":
        return cn
    raise ValueError("condition d'humidité inconnue (I, II ou III).")


def f_from_geom(geom) -> float:
    """f = 0,25 + 0,25 × score de géomorphon (0 à 3) ; 1 si le géomorphon est inconnu (aucune réduction)."""
    try:
        return 0.25 + 0.25 * rs.GEOM_SCORE[int(round(float(geom)))]
    except (KeyError, TypeError, ValueError):
        return 1.0


def manning_n(lc) -> float:
    try:
        return N_BY_CLASS[int(round(float(lc)))]
    except (KeyError, TypeError, ValueError):
        return N_DEFAULT


def in_water(wth, gsw, gsw_min: float = GSW_MIN_DEFAULT) -> bool:
    w, g = rs._num(wth), rs._num(gsw)
    return (w is not None and w > 0) or (g is not None and g >= gsw_min)


def route_depth(volume_m3: float, d_h: float, tp_h: float, n: float, slope: float, width_m: float = CELL_M, cell_m2: float = CELL_M ** 2,
                drain_mm_h: float = 0.0, steps: int = STEPS) -> float:
    """Hauteur (m) à la fin de ``d_h`` : bilan de la maille, entrée = hydrogramme triangulaire tronqué, sortie = Manning (implicite, Newton)."""
    if volume_m3 <= 0 or d_h <= 0:
        return 0.0
    tb = 2.67 * tp_h * 3600.0
    tp = tp_h * 3600.0
    qpk = 2.0 * volume_m3 / tb
    s = min(max(slope, SLOPE_BOUNDS[0]), SLOPE_BOUNDS[1])
    k = width_m * math.sqrt(s) / n
    dt = d_h * 3600.0 / steps
    h = 0.0
    qdrain = drain_mm_h / 1000.0 / 3600.0 * cell_m2
    for i in range(steps):
        t = (i + 1) * dt
        q_in = qpk * t / tp if t <= tp else (qpk * (tb - t) / (tb - tp) if t < tb else 0.0)
        a = dt / cell_m2
        x = h
        for _ in range(12):                                      # h1 = h + a (q_in − qdrain − k h1^(5/3)), racine par Newton
            fx = x - h - a * (q_in - qdrain - k * x ** (5 / 3))
            dfx = 1 + a * k * (5 / 3) * x ** (2 / 3)
            nx = max(0.0, x - fx / dfx)
            if abs(nx - x) < 1e-7:
                x = nx
                break
            x = nx
        h = x
    return h


def point_model(p_mm, cn, upa, slope_deg, geom, lc, d_h: float, amc: str = "II", width_m: float = CELL_M, drain_mm_h: float = 0.0,
                f_override: Optional[float] = None) -> dict:
    vals = (p_mm, cn, upa, slope_deg)
    if any(v is None or not math.isfinite(float(v)) for v in vals):
        return {"ruiss": None, "volume": None, "hauteur": None, "tc": None, "f": None, "n": None}
    cn2 = cn_amc(float(cn), amc)
    q = 0.0
    if p_mm > 0 and 0 < cn2 <= 100:
        sr = 25400.0 / cn2 - 254.0
        ia = 0.2 * sr
        q = 0.0 if p_mm <= ia else (p_mm - ia) ** 2 / (p_mm - ia + sr)
    f = f_override if f_override is not None else f_from_geom(geom)
    n = manning_n(lc)
    slope = math.tan(math.radians(float(slope_deg)))
    a_mi2 = max(float(upa), 1e-6) / 2.58999
    l_m = 1.4 * a_mi2 ** 0.6 * 1609.344
    s = min(max(slope, 0.001), 0.1)
    tc = max(0.1, 0.0195 * l_m ** 0.77 * s ** -0.385 / 60.0)
    vol = q / 1000.0 * float(upa) * 1e6 * f
    h = route_depth(vol, d_h, d_h / 2.0 + 0.6 * tc, n, slope, width_m, drain_mm_h=drain_mm_h)
    return {"ruiss": round(q, 1), "volume": round(vol, 0), "hauteur": round(h, 3), "tc": round(tc, 2), "f": f, "n": n}


def _optional(ee, build):
    try:
        img = build()
        img.bandNames().getInfo()
        return img
    except Exception:                                           # noqa: BLE001
        return None


def _layers(ee):
    """(image, bandes disponibles) : pente, aire, CN obligatoires ; géomorphon, occupation du sol, largeur de rivière, eau permanente si lisibles."""
    base = rs.build_layers(ee, {"gcn": True}).select(["slope", "upa", "cn"])
    proj = ee.Image(rs.MERIT_ASSET).select("elv").projection()
    opt = {
        "geom": lambda: rs.load_asset(ee, rs.GEOM_ASSET).select(0).rename("geom"),
        "lc": lambda: ee.ImageCollection(rs.WORLDCOVER_ASSET).first().select("Map").reduceResolution(ee.Reducer.mode(), maxPixels=4096).reproject(proj).rename("lc"),
        "wth": lambda: ee.Image(rs.MERIT_ASSET).select("wth").rename("wth"),
        "gsw": lambda: ee.Image(GSW_ASSET).select("occurrence").reduceResolution(ee.Reducer.max(), maxPixels=4096).reproject(proj).rename("gsw"),
    }
    got, bands = [], {}
    for k, b in opt.items():
        img = _optional(ee, b)
        bands[k] = img is not None
        if img is not None:
            got.append(img)
    return ee.Image.cat([base] + got), bands


def estimate(df: pd.DataFrame, lat_col: str, lon_col: str, ee_project: Optional[str], ee_account, duration_h: int = 24, periods: Optional[list] = None,
             amc: str = "II", width_m: float = CELL_M, drain_mm_h: float = 0.0, gsw_min: float = GSW_MIN_DEFAULT,
             on_progress: Optional[Callable[[int, int], None]] = None, chunk: int = CHUNK, workers: int = WORKERS) -> tuple[pd.DataFrame, dict]:
    """``df`` doit contenir ``rf.col_rp(duration_h, T)`` (étape 2)."""
    periods = list(periods or rf.RETURN_PERIODS)
    if duration_h not in rf.DURATIONS_H:
        raise ValueError("durée inconnue.")
    if amc not in AMC:
        raise ValueError("condition d'humidité inconnue.")
    if not 10 <= width_m <= 1000 or drain_mm_h < 0:
        raise ValueError("largeur de sortie (10 à 1000 m) ou capacité de réseau (≥ 0) invalide.")
    miss = [rf.col_rp(duration_h, T) for T in periods if rf.col_rp(duration_h, T) not in df.columns]
    if miss:
        raise ValueError("colonnes de pluie absentes (lancez d'abord les pluies de période de retour) : " + ", ".join(miss))
    out = df.copy().reset_index(drop=True)
    lat = pd.to_numeric(out[lat_col], errors="coerce").to_numpy(float)
    lon = pd.to_numeric(out[lon_col], errors="coerce").to_numpy(float)
    valid = np.isfinite(lat) & np.isfinite(lon) & (abs(lat) <= 90) & (abs(lon) <= 180)
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    layers, bands = _layers(ee)
    names = ["slope", "upa", "cn"] + [k for k in ("geom", "lc", "wth", "gsw") if bands.get(k)]
    keys: dict = {}
    for i in np.nonzero(valid)[0]:
        keys.setdefault((round(float(lat[i]), 4), round(float(lon[i]), 4)), []).append(int(i))
    uniq = list(keys)
    batches = [[(j, uniq[j][1], uniq[j][0]) for j in range(a, min(len(uniq), a + chunk))] for a in range(0, len(uniq), chunk)]
    vals: dict = {}
    failed: dict = {}
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(rs._point_values, ee, layers, b, names): b for b in batches}
        for fu in as_completed(futs):
            b = futs[fu]
            try:
                vals.update(fu.result())
            except Exception as e:                              # noqa: BLE001
                for k, _, _ in b:
                    failed[k] = f"{type(e).__name__}: {str(e)[:160]}"
            done += 1
            if on_progress:
                on_progress(done, len(batches))
    new = {c: [None] * len(out) for c in list(RAW.values()) + [col(k, duration_h, T) for T in periods for k in ("ruiss", "volume", "hauteur")]}
    status = ["ok"] * len(out)
    n_sea = n_water = 0
    for j, idxs in enumerate(keys.values()):
        if j in failed:
            for i in idxs:
                status[i] = "échec Earth Engine : " + failed[j]
            continue
        v = vals.get(j, {})
        if any(rs._num(v.get(k)) is None for k in ("slope", "upa", "cn")):
            n_sea += len(idxs)
            for i in idxs:
                status[i] = "hors terre ou hors couverture (MERIT Hydro ou GCN250 sans valeur)"
            continue
        if in_water(v.get("wth"), v.get("gsw"), gsw_min):          # masque appliqué après calcul : le résultat est vidé
            n_water += len(idxs)
            for i in idxs:
                status[i] = "dans un cours d'eau ou un plan d'eau permanent : voir Débordement"
            continue
        for i in idxs:
            last = None
            for T in periods:
                r = point_model(rs._num(out.at[i, rf.col_rp(duration_h, T)]), v["cn"], v["upa"], v["slope"], v.get("geom"), v.get("lc"), duration_h, amc,
                                width_m, drain_mm_h)
                last = r
                for k in ("ruiss", "volume", "hauteur"):
                    new[col(k, duration_h, T)][i] = r[k]
            if last:
                new[RAW["cn"]][i], new[RAW["upa"]][i], new[RAW["f"]][i], new[RAW["n"]][i], new[RAW["tc"]][i] = v["cn"], v["upa"], last["f"], last["n"], last["tc"]
    for i in range(len(out)):
        if not valid[i]:
            status[i] = "coordonnées invalides"
    for c, x in new.items():
        out[c] = x
    out[STATUS] = status
    return out, {"points": len(out), "invalides": int((~valid).sum()), "pixels_uniques": len(uniq), "echecs": len(failed), "hors_terre": n_sea,
                 "en_eau": n_water, "jeux": bands, "duree_h": duration_h, "periodes": periods, "amc": amc, "largeur_m": width_m, "reseau_mm_h": drain_mm_h}


def diagnose(ee_project: Optional[str], ee_account) -> list:
    rows = []

    def add(step, ok, detail=""):
        rows.append({"étape": step, "résultat": "OK" if ok else "ÉCHEC", "détail": detail})
    try:
        ch.init_ee(ee_project, ee_account)
        ee = ch._ee()
    except Exception as e:                                      # noqa: BLE001
        add("authentification Earth Engine", False, str(e)[:200])
        return rows
    add("authentification Earth Engine", True)
    try:
        layers, bands = _layers(ee)
    except Exception as e:                                      # noqa: BLE001
        add("construction des couches", False, f"{type(e).__name__}: {str(e)[:160]}")
        return rows
    for k, lab in (("geom", "géomorphons (f)"), ("lc", "occupation du sol (n de Manning)"), ("wth", "largeur de rivière MERIT (masque)"),
                   ("gsw", "eau permanente JRC (masque)")):
        add(f"jeu {lab}", bands.get(k, False), "" if bands.get(k) else "illisible : facteur écarté (f = 1, n par défaut, ou masque partiel)")
    places = {"Loire à Tours (dans le lit)": (47.3925, 0.6870), "plateau de Beauce": (48.2, 1.8), "versant près de Grenoble": (45.19, 5.73)}
    try:
        names = ["slope", "upa", "cn"] + [k for k in ("geom", "lc", "wth", "gsw") if bands.get(k)]
        got = rs._point_values(ee, layers, [(i, lo, la) for i, (la, lo) in enumerate(places.values())], names)
        for i, nm in enumerate(places):
            v = got.get(i, {})
            add(f"valeurs : {nm}", all(v.get(k) is not None for k in ("slope", "upa", "cn")),
                ", ".join(f"{k} {None if v.get(k) is None else round(float(v[k]), 2)}" for k in names) + f" ; dans l'eau : {in_water(v.get('wth'), v.get('gsw'))}")
    except Exception as e:                                      # noqa: BLE001
        add("lecture des valeurs", False, f"{type(e).__name__}: {str(e)[:160]}")
    return rows
