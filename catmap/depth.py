"""Phase 3 : hauteur d'eau INDICATIVE par point et par période de retour (ordre de grandeur, à valider).

Chaîne simplifiée, entièrement analytique après lecture de quelques valeurs dans Earth Engine :
1. pluie de période de retour P (mm) sur la durée D : colonnes de ``rainfall`` (étape 2) ;
2. lame ruisselée par SCS-CN (NRCS, NEH-630 ch. 10) : S = 25400/CN − 254, Ia = 0,2 S, Q = (P − Ia)² / (P − Ia + S) si P > Ia, sinon 0 (CN GCN250, condition
   d'humidité moyenne) ;
3. débit de pointe par l'hydrogramme unitaire triangulaire SCS (NEH-630 ch. 16) : Qp = 0,208 · A · Q / Tp (A en km², Q en mm, Tp en h), Tp = D/2 + 0,6 Tc ;
   temps de concentration de Kirpich (1940) : Tc(min) = 0,0195 · L^0,77 · S^−0,385 (L en m, S en m/m), longueur du cours d'eau par la loi de Hack (1957) :
   L = 1,4 · A^0,6 (milles, milles²) ; A = aire drainée MERIT Hydro (maximum dans 1 km autour du point, pour viser le cours d'eau voisin) ;
4. hauteur dans le chenal par Manning, chenal large rectangulaire : h = (n · Qp / (W · √S))^0,6, largeur W = 7,2 · Qp^0,5 (relation largeur-débit de Moody et Troutman
   (2002), reprise par Andreadis et al. (2013) pour le débit de plein bord ≈ pointe de période de retour 2 ans ; CatMap l'applique à des débits de pointe de
   toute période de retour : extension non validée ; stable, chenal unique), n = 0,05 par défaut, pente S = pente locale du MNT bornée à [0,001 ; 0,1] ;
5. hauteur au point = max(0, h − HAND), HAND = hauteur au-dessus du drainage le plus proche (jeu communautaire Earth Engine, Donchyts et al. 2016) ; sans HAND
   lisible, seule la hauteur dans le chenal est donnée.

Hypothèses fortes : pluie uniforme sur le bassin et de même période de retour que le débit (la pluie ponctuelle d'ERA5-Land n'est pas réduite par un facteur
d'abattement spatial) ; ni écrêtement, ni débordement dans la plaine (le niveau n'est pas réparti sur la section), ni remous, ni réseau pluvial ; pente locale
de 90 m peu fiable ; aucune calibration. NON testé en réel (réseau bloqué) : le jeu HAND (bande, unité) est à confirmer par ``diagnose``.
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

RISK = "debordement"
TileError = ch.TileError
HAND_ASSET = "users/gena/GlobalHAND/90m-global/hand-1000"     # Image ; bande et unité non documentées
HAND_FALLBACKS = ("users/gena/GlobalHAND/30m/hand-1000",)
FOCAL_M = 1000
MANNING_N = 0.05
SLOPE_BOUNDS = (0.001, 0.1)
CHUNK = 200
WORKERS = 4
STATUS = "debordement_hydro_statut"
RAW = {"cn": "debordement_hydro_cn", "upa": "debordement_hydro_aire_km2", "slope": "debordement_hydro_pente", "hand": "debordement_hydro_hand_m",
       "tc": "debordement_hydro_tc_h"}


def col(kind: str, T: int) -> str:
    """``debordement_RP100_hydro`` (hauteur au point, m) ; détails ``_hydro_ruiss_mm`` / ``_hydro_debit_m3s`` / ``_hydro_chenal_m`` (une seule durée de pluie
    par calcul : elle figure dans le résumé)."""
    suffix = {"ruiss": "_ruiss_mm", "debit": "_debit_m3s", "chenal": "_chenal_m", "eau": ""}[kind]
    return f"{RISK}_RP{int(T)}_hydro{suffix}"


def scs_runoff_mm(p_mm: float, cn: float) -> float:
    """Lame ruisselée (mm) par SCS-CN, Ia = 0,2 S."""
    if p_mm is None or cn is None or not (0 < cn <= 100) or p_mm <= 0:
        return 0.0
    s = 25400.0 / cn - 254.0
    ia = 0.2 * s
    return 0.0 if p_mm <= ia else (p_mm - ia) ** 2 / (p_mm - ia + s)


def concentration_time_h(area_km2: float, slope: float) -> float:
    """Kirpich (1940) avec longueur de Hack (1957) ; minimum 0,1 h."""
    a_mi2 = max(area_km2, 1e-6) / 2.58999
    l_m = 1.4 * a_mi2 ** 0.6 * 1609.344
    s = min(max(slope, SLOPE_BOUNDS[0]), SLOPE_BOUNDS[1])
    return max(0.1, 0.0195 * l_m ** 0.77 * s ** -0.385 / 60.0)


def peak_discharge(q_mm: float, area_km2: float, d_h: float, tc_h: float) -> float:
    """Débit de pointe (m³/s) : hydrogramme triangulaire SCS."""
    if q_mm <= 0 or area_km2 <= 0:
        return 0.0
    tp = d_h / 2.0 + 0.6 * tc_h
    return 0.208 * area_km2 * q_mm / tp


def channel_depth_m(qp: float, slope: float, manning: float = MANNING_N) -> float:
    """Hauteur d'eau (m) par Manning, chenal large ; largeur W = 7,2 Q^0,5 (Moody et Troutman, 2002)."""
    if qp <= 0:
        return 0.0
    s = min(max(slope, SLOPE_BOUNDS[0]), SLOPE_BOUNDS[1])
    w = 7.2 * qp ** 0.5
    return (manning * qp / (w * math.sqrt(s))) ** 0.6


def point_model(p_mm, cn, upa, slope_deg, hand, d_h: float, manning: float = MANNING_N) -> dict:
    """Chaîne complète pour un point ; ``None`` si une donnée indispensable manque."""
    if None in (p_mm, cn, upa, slope_deg) or not all(math.isfinite(float(x)) for x in (p_mm, cn, upa, slope_deg)):
        return {"ruiss": None, "debit": None, "chenal": None, "eau": None, "tc": None}
    slope = math.tan(math.radians(float(slope_deg)))
    q = scs_runoff_mm(float(p_mm), float(cn))
    tc = concentration_time_h(float(upa), slope)
    qp = peak_discharge(q, float(upa), d_h, tc)
    h = channel_depth_m(qp, slope, manning)
    eau = None if hand is None or not math.isfinite(float(hand)) else max(0.0, h - float(hand))
    return {"ruiss": round(q, 1), "debit": round(qp, 2), "chenal": round(h, 2), "eau": None if eau is None else round(eau, 2), "tc": round(tc, 2)}


def _hand_image(ee):
    for path in (HAND_ASSET,) + HAND_FALLBACKS:
        try:
            img = ee.Image(path)
            img.bandNames().getInfo()
            return img.select(0).rename("hand")
        except Exception:                                       # noqa: BLE001
            continue
    return None


def _layers(ee):
    base = rs.build_layers(ee, {"gcn": True}).select(["slope", "upa", "cn"])
    upr = ee.Image(rs.MERIT_ASSET).select("upa").focalMax(FOCAL_M, "circle", "meters").rename("upr")
    bands = [base, upr]
    hand = _hand_image(ee)
    if hand is not None:
        bands.append(hand)
    return ee.Image.cat(bands), hand is not None


def estimate(df: pd.DataFrame, lat_col: str, lon_col: str, ee_project: Optional[str], ee_account, duration_h: int = 24,
             periods: Optional[list] = None, manning: float = MANNING_N, on_progress: Optional[Callable[[int, int], None]] = None,
             chunk: int = CHUNK, workers: int = WORKERS) -> tuple[pd.DataFrame, dict]:
    """``df`` doit contenir les colonnes de pluie ``rf.col_rp(duration_h, T)`` (résultat de l'étape 2)."""
    periods = list(periods or rf.RETURN_PERIODS)
    if duration_h not in rf.DURATIONS_H:
        raise ValueError("durée inconnue.")
    miss = [rf.col_rp(duration_h, T) for T in periods if rf.col_rp(duration_h, T) not in df.columns]
    if miss:
        raise ValueError("colonnes de pluie absentes (lancez d'abord les pluies de période de retour) : " + ", ".join(miss))
    if not 0.01 <= manning <= 0.2:
        raise ValueError("coefficient de Manning hors de 0,01 à 0,2.")
    out = df.copy().reset_index(drop=True)
    lat = pd.to_numeric(out[lat_col], errors="coerce").to_numpy(float)
    lon = pd.to_numeric(out[lon_col], errors="coerce").to_numpy(float)
    valid = np.isfinite(lat) & np.isfinite(lon) & (abs(lat) <= 90) & (abs(lon) <= 180)
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    layers, has_hand = _layers(ee)
    names = ["slope", "upr", "cn"] + (["hand"] if has_hand else [])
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
    new = {c: [None] * len(out) for c in list(RAW.values()) + [col(k, T) for T in periods for k in ("ruiss", "debit", "chenal", "eau")]}
    status = ["ok"] * len(out)
    n_sea = 0
    for j, idxs in enumerate(keys.values()):
        if j in failed:
            for i in idxs:
                status[i] = "échec Earth Engine : " + failed[j]
            continue
        v = vals.get(j, {})
        if rs._num(v.get("upr")) is None or rs._num(v.get("slope")) is None or rs._num(v.get("cn")) is None:
            n_sea += len(idxs)
            for i in idxs:
                status[i] = "hors terre ou hors couverture (MERIT Hydro ou GCN250 sans valeur)"
            continue
        hand = rs._num(v.get("hand"))
        for i in idxs:
            tc = None
            for T in periods:
                p = rs._num(out.at[i, rf.col_rp(duration_h, T)])
                r = point_model(p, v["cn"], v["upr"], v["slope"], hand, duration_h, manning)
                tc = r["tc"] if r["tc"] is not None else tc
                for k in ("ruiss", "debit", "chenal", "eau"):
                    new[col(k, T)][i] = r[k]
            new[RAW["cn"]][i], new[RAW["upa"]][i], new[RAW["hand"]][i], new[RAW["tc"]][i] = v["cn"], v["upr"], hand, tc
            new[RAW["slope"]][i] = round(min(max(math.tan(math.radians(v["slope"])), SLOPE_BOUNDS[0]), SLOPE_BOUNDS[1]), 4)
    for i in range(len(out)):
        if not valid[i]:
            status[i] = "coordonnées invalides"
    for c, x in new.items():
        out[c] = x
    out[STATUS] = status
    return out, {"points": len(out), "invalides": int((~valid).sum()), "pixels_uniques": len(uniq), "echecs": len(failed), "hors_terre": n_sea,
                 "hand": has_hand, "duree_h": duration_h, "periodes": periods, "manning": manning}


def diagnose(ee_project: Optional[str], ee_account) -> list:
    """Sonde le jeu HAND (bandes, valeurs) sur 3 lieux de contrôle ; n'affiche jamais la clé."""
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
    hand = None
    for path in (HAND_ASSET,) + HAND_FALLBACKS:
        try:
            bn = ee.Image(path).bandNames().getInfo()
            add(f"jeu HAND {path}", True, "bandes : " + ", ".join(map(str, bn)))
            hand = hand or path
        except Exception as e:                                  # noqa: BLE001
            add(f"jeu HAND {path}", False, f"{type(e).__name__}: {str(e)[:160]}")
    places = {"Loire à Tours (près du lit)": (47.39, 0.69), "plateau de Beauce": (48.2, 1.8), "Rhône à Lyon": (45.76, 4.84)}
    if hand:
        try:
            layers, _ = _layers(ee)
            got = rs._point_values(ee, layers, [(i, lo, la) for i, (la, lo) in enumerate(places.values())], ["slope", "upr", "cn", "hand"])
            for i, nm in enumerate(places):
                v = got.get(i, {})
                add(f"valeurs : {nm}", all(v.get(k) is not None for k in ("slope", "upr", "cn")), "pente {} °, aire {} km², CN {}, HAND {} (unité à confirmer)".format(
                    *[None if v.get(k) is None else round(float(v[k]), 2) for k in ("slope", "upr", "cn", "hand")]))
        except Exception as e:                                  # noqa: BLE001
            add("lecture des valeurs", False, f"{type(e).__name__}: {str(e)[:160]}")
    return rows


CROSS_MODES = {"max": "Maximum des deux", "mean": "Moyenne des deux", "jrc": "JRC prioritaire (CatMap si JRC = 0 ou absent)", "both": "Garder les deux (sans fusion)"}


def cross_columns(T: int) -> tuple:
    return f"{RISK}_RP{int(T)}_croise", f"{RISK}_RP{int(T)}_source"


def cross(df: pd.DataFrame, periods: list, mode: str = "max", jrc_kind: str = "raw") -> pd.DataFrame:
    """Croise, pour chaque période de retour présente dans les deux méthodes, la hauteur JRC (``debordement_RP{T}_raw``) et la hauteur CatMap
    (``debordement_RP{T}_hydro``). Un point n'a un doublon que si les deux valent plus de 0 ; il n'y a alors fusion selon ``mode`` ; si une seule est
    positive, elle est retenue ; sinon 0 (une des deux est 0) ou vide. ``both`` ne crée aucune colonne fusionnée."""
    if mode not in CROSS_MODES:
        raise ValueError("mode de croisement inconnu.")
    out = df.copy()
    if mode == "both":
        return out
    for T in periods:
        cj, ch_ = f"{RISK}_RP{int(T)}_{jrc_kind}", col("eau", T)
        if cj not in out.columns or ch_ not in out.columns:
            continue
        j = pd.to_numeric(out[cj], errors="coerce")
        h = pd.to_numeric(out[ch_], errors="coerce")
        val, src = [], []
        for a, b in zip(j, h):
            pa, pb = pd.notna(a) and a > 0, pd.notna(b) and b > 0
            if pa and pb:
                if mode == "max":
                    val.append(max(a, b)), src.append("JRC et CatMap (max)")
                elif mode == "mean":
                    val.append((a + b) / 2), src.append("JRC et CatMap (moyenne)")
                else:
                    val.append(a), src.append("JRC (prioritaire)")
            elif pa:
                val.append(a), src.append("JRC")
            elif pb:
                val.append(b), src.append("CatMap")
            elif pd.notna(a) or pd.notna(b):
                val.append(0.0), src.append("aucune inondation")
            else:
                val.append(None), src.append("sans donnée")
        c_val, c_src = cross_columns(T)
        out[c_val], out[c_src] = val, src
    return out
