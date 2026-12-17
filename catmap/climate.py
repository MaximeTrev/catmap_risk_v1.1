"""Changement climatique par scénario d'émission : scénarios, niveaux de réchauffement, facteurs par aléa, colonnes « futures » pour l'analyse globale.

Scénarios (rapport du GIEC AR6, groupe I) : faible = SSP1-2.6, médian = SSP2-4.5, fort = SSP5-8.5 (équivalents approximatifs RCP2.6 / RCP4.5 / RCP8.5).
Horizons « 2030 / 2050 / 2080 » = périodes AR6 2021-2040, 2041-2060, 2081-2100.

Honnêteté des données :
- Réchauffement mondial (AR6, résumé pour décideurs, tableau SPM.1, par rapport à 1850-1900) : lu dans le texte du résumé.
- Le réchauffement DÉJÀ présent dans l'échantillon historique (ex. 1951-2025) n'est PAS sourcé ici : il est un paramètre ``baseline`` (0 par défaut = majorant
  de l'effet, car tout le réchauffement serait compté comme à venir). À renseigner avec une valeur sourcée.
- Précipitations extrêmes : environ +7 % par °C (AR6, SPM B.2.4, confiance élevée). Séisme : facteur 1 (le climat n'agit pas sur la sismicité tectonique).
- Vent, tempête : le signe du changement en Europe n'est pas robuste (dispersion entre modèles) ; AUCUN facteur par défaut, uniquement un facteur saisi
  par l'utilisateur. Grêle et sécheresse : pas de facteur mondial, non modifiés.
- Submersion marine : profondeurs WRI Aqueduct (RCP4.5 et RCP8.5) ; le scénario faible est interpolé par le réchauffement entre l'historique et RCP4.5.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from . import globalrisk as gr

SCENARIOS = {
    "faible": {"label": "Faible (SSP1-2.6 ≈ RCP2.6)", "ssp": "SSP1-2.6", "rcp": "RCP2.6"},
    "median": {"label": "Médian (SSP2-4.5 ≈ RCP4.5)", "ssp": "SSP2-4.5", "rcp": "RCP4.5"},
    "fort": {"label": "Fort (SSP5-8.5 ≈ RCP8.5)", "ssp": "SSP5-8.5", "rcp": "RCP8.5"},
}
HORIZONS = {2030: "2021-2040", 2050: "2041-2060", 2080: "2081-2100"}
HORIZON_COLORS = {2030: "#1e88e5", 2050: "#8e24aa", 2080: "#d81b60"}
# Code couleur des courbes du radar : historique bleu, scénario faible jaune, médian orange, fort rouge.
HIST_COLOR = "#1e88e5"
SCENARIO_COLORS = {"faible": "#f9c000", "median": "#fb8c00", "fort": "#e53935"}


def curve_color(key: str) -> str:
    return HIST_COLOR if key == "hist" else SCENARIO_COLORS[key]
# Réchauffement mondial moyen en °C par rapport à 1850-1900, AR6 WGI SPM tableau SPM.1 (meilleure estimation).
WARMING = {("faible", 2030): 1.5, ("faible", 2050): 1.7, ("faible", 2080): 1.8,
           ("median", 2030): 1.5, ("median", 2050): 2.0, ("median", 2080): 2.7,
           ("fort", 2030): 1.6, ("fort", 2050): 2.4, ("fort", 2080): 4.4}
WARMING_RANGE = {("faible", 2030): (1.2, 1.8), ("faible", 2050): (1.3, 2.2), ("faible", 2080): (1.3, 2.4),
                 ("median", 2030): (1.2, 1.8), ("median", 2050): (1.6, 2.5), ("median", 2080): (2.1, 3.5),
                 ("fort", 2030): (1.3, 1.9), ("fort", 2050): (1.9, 3.0), ("fort", 2080): (3.3, 5.7)}
RGA_MAX = 3.5                                   # classe 3 plus les deux bonus d'aggravants (0,2 + 0,3)
RAIN_PER_DEG = 0.07
# Cyclones tropicaux, Knutson et al. (2020, BAMS 101(3), résumé lu) : à +2 °C, vent maximal sur la durée de vie +5 % (fourchette 1 à 10 %). Passage à un coefficient
# par °C : hypothèse de linéarité de CatMap (non issue de l'article). Zone concernée : bande de latitude choisie par l'utilisateur (hypothèse, non sourcée).
TC_WIND_PER_DEG = {"central": 0.025, "bas": 0.005, "haut": 0.05}
AQUEDUCT = {"median": "rcp4p5", "fort": "rcp8p5"}          # scénarios directement disponibles dans WRI Aqueduct

REF_NOTE = ("Réchauffement : GIEC AR6 GTI, résumé pour décideurs, tableau SPM.1. Précipitations extrêmes : +7 % par °C (AR6 SPM B.2.4, confiance élevée). "
            "Submersion : WRI Aqueduct Floods v2 (RCP4.5 et RCP8.5) ; scénario faible interpolé par le réchauffement. Vent et tempête : aucun facteur par défaut "
            "(signe non robuste en Europe, Severino et al. 2024, NHESS 24, 1555). Réchauffement déjà présent dans l'historique : paramètre à renseigner.")


def warming(scn: str, horizon: int) -> float:
    return WARMING[(scn, int(horizon))]


def delta_warming(scn: str, horizon: int, baseline: float = 0.0) -> float:
    """Réchauffement additionnel par rapport à l'échantillon historique (jamais négatif)."""
    return max(0.0, warming(scn, horizon) - float(baseline))


def rain_multiplier(d_t: float) -> float:
    return 1.0 + RAIN_PER_DEG * float(d_t)


def scale_series(series_by_rp: dict, m: float) -> dict:
    return {t: np.asarray(v, dtype=float) * m for t, v in series_by_rp.items()}


def equivalent_rp(series_by_rp: dict, value: float, m: float = 1.0) -> float:
    """Période de retour future d'une intensité de référence ``value`` quand les intensités sont multipliées par ``m`` : on cherche T tel que m·I(T) = value
    (interpolation linéaire en ln T sur une série non décroissante ; NaN hors de l'intervalle)."""
    rps = sorted(series_by_rp)
    iv = np.array([float(np.asarray(series_by_rp[t]).ravel()[0]) for t in rps]) * m
    if not len(rps) or value < iv[0] or value > iv[-1]:
        return float("nan")
    return float(np.exp(np.interp(value, iv, np.log(rps))))


def interp_by_warming(hist, mid, high, d_t: float, d_mid: float, d_high: float):
    """Valeur au réchauffement ``d_t`` par interpolation linéaire par morceaux entre historique (0), scénario médian (``d_mid``) et fort (``d_high``)."""
    h, a, b = (np.asarray(x, dtype=float) for x in (hist, mid, high))
    if d_t <= 0:
        return h
    if d_mid > 0 and d_t <= d_mid:
        return h + (a - h) * (d_t / d_mid)
    if d_high <= d_mid:
        return a
    return a + (b - a) * min(1.0, (d_t - d_mid) / (d_high - d_mid))


def tc_multiplier(d_t: float, case: str = "central") -> float:
    """Facteur sur le vent des cyclones tropicaux : 1 + coefficient par °C × réchauffement additionnel (cas central, bas ou haut)."""
    return 1.0 + TC_WIND_PER_DEG[case] * float(d_t)


def pattern_scale(f, scn: str, horizon: int, baseline: float = 0.0, ref: tuple = ("fort", 2080)):
    """Mise à l'échelle par le réchauffement (« pattern scaling ») d'un facteur f calculé pour le scénario/horizon ``ref`` : 1 + (f − 1) · ΔT(cible) / ΔT(réf).
    Hypothèse : le changement est proportionnel au réchauffement global (à l'échelle de la valeur, f peut être un tableau)."""
    d_ref = delta_warming(ref[0], ref[1], baseline)
    if d_ref <= 0:
        return np.ones_like(np.asarray(f, float))
    return 1.0 + (np.asarray(f, float) - 1.0) * delta_warming(scn, horizon, baseline) / d_ref


def multiplier(key: str, scn: str, horizon: int, baseline: float = 0.0, user: Optional[dict] = None) -> tuple[Optional[float], str]:
    """(facteur multiplicatif sur l'intensité à période de retour fixe, note). ``None`` = aléa non modifié."""
    d_t = delta_warming(scn, horizon, baseline)
    if key == "seisme":
        return 1.0, "Séisme : facteur 1 (sismicité tectonique non affectée par le climat)."
    if user and key in user and user[key] is not None:
        return float(user[key]), f"{gr.HAZARDS[key].label} : facteur saisi par l'utilisateur (×{float(user[key]):g})."
    if key in ("vent", "tempete"):
        return None, f"{gr.HAZARDS[key].label} : non modifié (aucun facteur sourcé ; signe du changement non robuste en Europe)."
    if key == "grele":
        return None, "Grêle : non modifiée (pas de facteur mondial)."
    if key in ("rga", "ruissellement"):
        return None, f"{gr.HAZARDS[key].label} : non modifié (classe fixe)."
    if key == "stagnation":
        return None, "Stagnation d'eau : non modifiée (le bilan de volume n'est pas recalculé avec une pluie future ; utiliser l'aléa « pluie » pour l'effet climatique)."
    if key == "submersion":
        return None, "Submersion : non modifiée (profondeurs Aqueduct futures non lues : bouton « Lire la submersion future »)."
    if key == "debordement":
        return None, "Débordement : non modifié (écarts fluviaux Aqueduct futurs non lus : bouton « Lire les écarts futurs »)."
    return None, f"{key} : non modifié."


def future_frame(df: pd.DataFrame, scn: str, horizon: int, baseline: float = 0.0, user: Optional[dict] = None,
                 submersion: Optional[dict] = None, river: Optional[dict] = None, tc: Optional[dict] = None,
                 wind_fac: Optional[dict] = None, rain_fac: Optional[dict] = None,
                 dry_fac: Optional[dict] = None) -> tuple[pd.DataFrame, list]:
    """Copie de ``df`` dont les colonnes d'intensité par période de retour sont remplacées par leur valeur future. ``submersion`` : dictionnaire
    ``{"rcp4p5": {T: array}, "rcp8p5": {T: array}}`` (profondeurs Aqueduct au même horizon) ; sinon la submersion n'est pas modifiée. ``wind_fac`` : ``{"lat_col","lon_col","fac":array}`` facteur par point (CMIP6, Severino et al. 2024, SSP5-8.5 fin de siècle) mis à l'échelle par le réchauffement. ``river`` : écarts fluviaux
    Aqueduct (futur − historique, en m) ``{"rcp4p5": {T: array}, "rcp8p5": {T: array}}``, ajoutés à la hauteur de débordement et bornés à 0 ; sinon non modifié."""
    out = df.copy()
    notes: list = []
    det = gr.detect(df)
    d_t = delta_warming(scn, horizon, baseline)
    for k, d in det.items():
        if d["fixed"]:
            continue
        if k == "submersion" and submersion:
            d_mid = delta_warming("median", horizon, baseline)
            d_high = delta_warming("fort", horizon, baseline)
            for t, c in d["rps"].items():
                if t in submersion.get("rcp4p5", {}) and t in submersion.get("rcp8p5", {}):
                    hist = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
                    out[c] = interp_by_warming(hist, submersion["rcp4p5"][t], submersion["rcp8p5"][t], d_t, d_mid, d_high)
            notes.append("Submersion : profondeurs WRI Aqueduct" + (" (scénario faible interpolé par le réchauffement)." if scn == "faible" else "."))
            continue
        if k == "debordement" and river:
            d_mid = delta_warming("median", horizon, baseline)
            d_high = delta_warming("fort", horizon, baseline)
            for t, c in d["rps"].items():
                if t in river.get("rcp4p5", {}) and t in river.get("rcp8p5", {}):
                    cur = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
                    zero = np.zeros(len(df))
                    delta = interp_by_warming(zero, river["rcp4p5"][t], river["rcp8p5"][t], d_t, d_mid, d_high)
                    out[c] = np.maximum(0.0, cur + delta)
            notes.append("Débordement : hauteur + écart fluvial WRI Aqueduct (futur − historique, médiane de 4 modèles, 1 km)" + (" ; scénario faible interpolé par le réchauffement." if scn == "faible" else "."))
            continue
        if k in ("vent", "tempete") and wind_fac and not (user and user.get(k) is not None):
            if "by_sh" in wind_fac:                         # facteurs calculés directement pour ce scénario et cet horizon (CMIP6 ou EURO-CORDEX via le CDS)
                fs = wind_fac["by_sh"].get((scn, horizon))
                if fs is None:
                    notes.append(f"{gr.HAZARDS[k].label} : facteur {wind_fac.get('source', '')} absent pour ce scénario et cet horizon : non modifié.")
                    continue
                fs = np.asarray(fs, float)
                for c in d["rps"].values():
                    out[c] = pd.to_numeric(df[c], errors="coerce").to_numpy(float) * fs
                notes.append(f"{gr.HAZARDS[k].label} : facteur {wind_fac.get('source', '')} par point ({wind_fac.get('case', 'médiane')}), calculé sur la vitesse moyenne journalière maximale annuelle "
                             f"et appliqué aux rafales (hypothèse CatMap) ; médiane des facteurs appliqués ×{float(np.nanmedian(fs)):.3f}.")
                continue
            f = np.asarray(wind_fac["fac"], float)
            fs = pattern_scale(f, scn, horizon, baseline)
            for c in d["rps"].values():
                out[c] = pd.to_numeric(df[c], errors="coerce").to_numpy(float) * fs
            notes.append(f"{gr.HAZARDS[k].label} : facteur CMIP6 par point (Severino et al. 2024, SSP5-8.5 2070-2100, {wind_fac.get('case', 'médiane')}), mis à l'échelle par le "
                         f"réchauffement (hypothèse de proportionnalité) ; médiane des facteurs appliqués ×{float(np.nanmedian(fs)):.3f}.")
            continue
        if k in ("vent", "tempete") and tc and not (user and user.get(k) is not None):
            lat = pd.to_numeric(df[tc["lat_col"]], errors="coerce").to_numpy(float)
            lo, hi = tc.get("band", (5.0, 30.0))
            inside = np.isfinite(lat) & (np.abs(lat) >= lo) & (np.abs(lat) <= hi)
            m_tc = tc_multiplier(d_t, tc.get("case", "central"))
            for c in d["rps"].values():
                out[c] = pd.to_numeric(df[c], errors="coerce").to_numpy(float) * np.where(inside, m_tc, 1.0)
            notes.append(f"{gr.HAZARDS[k].label} : ×{m_tc:.3f} dans la bande de latitude {lo:g}°–{hi:g}° (cyclones tropicaux, Knutson et al. 2020, cas {tc.get('case', 'central')}), "
                         f"inchangé ailleurs ({int(inside.sum())} point(s) concerné(s)).")
            continue
        if k == "rga" and dry_fac and "by_sh" in dry_fac:
            fs = dry_fac["by_sh"].get((scn, horizon))
            if fs is None:
                notes.append(f"RGA : facteur de sécheresse {dry_fac.get('source', '')} absent pour ce scénario et cet horizon : non modifié.")
                continue
            shift = float(dry_fac.get("k", 1.0)) * np.log(np.clip(np.asarray(fs, float), 0.2, 5.0))
            for c in d["rps"].values():
                sc = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
                out[c] = np.where(sc > 0, np.clip(sc + shift, 0.0, RGA_MAX), sc)
            notes.append(f"RGA : score + k × ln(F), avec F le facteur de sécheresse {dry_fac.get('source', '')} par point ({dry_fac.get('case', 'médiane')}), k = {float(dry_fac.get('k', 1.0)):g} "
                         f"classe par unité de ln F, seulement là où le score actuel est positif, plafonné à {RGA_MAX:g} ; médiane de F ×{float(np.nanmedian(fs)):.3f}. "
                         "Le coefficient k n'est pas calé sur une étude publiée (hypothèse CatMap, à valider).")
            continue
        if k == "pluie" and not (user and user.get(k) is not None):
            if rain_fac and "by_sh" in rain_fac:             # facteurs par point calculés pour ce scénario et cet horizon (CMIP6 ou EURO-CORDEX via le CDS)
                fs = rain_fac["by_sh"].get((scn, horizon))
                if fs is None:
                    notes.append(f"Pluie : facteur {rain_fac.get('source', '')} absent pour ce scénario et cet horizon : non modifiée.")
                    continue
                fs = np.asarray(fs, float)
                for c in d["rps"].values():
                    out[c] = pd.to_numeric(df[c], errors="coerce").to_numpy(float) * fs
                notes.append(f"Pluie : facteur {rain_fac.get('source', '')} par point ({rain_fac.get('case', 'médiane')}), calculé sur le maximum annuel de pluie journalière, "
                             f"valable pour toutes les périodes de retour (hypothèse CatMap) ; médiane des facteurs appliqués ×{float(np.nanmedian(fs)):.3f}.")
            else:
                m_r = rain_multiplier(d_t)
                for c in d["rps"].values():
                    out[c] = pd.to_numeric(df[c], errors="coerce") * m_r
                notes.append(f"Pluie : ×{m_r:.3f} à période de retour fixe (+{RAIN_PER_DEG * 100:g} % par °C de réchauffement additionnel, GIEC AR6 WG1 B.2.4 ; "
                             "même facteur partout et pour toutes les durées, hypothèse CatMap).")
            continue
        m, note = multiplier(k, scn, horizon, baseline, user)
        notes.append(note)
        if m is not None and m != 1.0:
            for c in d["rps"].values():
                out[c] = pd.to_numeric(df[c], errors="coerce") * m
    return out, notes


def analyse_future(df: pd.DataFrame, cfg: "gr.Config", scn: str, horizons, baseline: float = 0.0, user: Optional[dict] = None,
                   submersion_by_h: Optional[dict] = None, river_by_h: Optional[dict] = None, tc: Optional[dict] = None,
                   wind_fac: Optional[dict] = None, rain_fac: Optional[dict] = None,
                   dry_fac: Optional[dict] = None) -> dict:
    """{horizon: (table d'analyse, notes)} pour un scénario."""
    res = {}
    for h in horizons:
        fut, notes = future_frame(df, scn, h, baseline, user, (submersion_by_h or {}).get(h), (river_by_h or {}).get(h), tc, wind_fac, rain_fac, dry_fac)
        out, _ = gr.analyse(fut, cfg)
        res[h] = (out, notes)
    return res
