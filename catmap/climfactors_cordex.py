"""Facteurs de changement EURO-CORDEX (Copernicus CDS, ``projections-cordex-domains-single-levels``, domaine Europe, 0,11°, journalier) : pluie extrême journalière et vitesse du vent.

Même principe que ``climfactors_cds`` (CMIP6) : moyenne des maxima annuels journaliers sur 20 ans, rapport futur / historique par couple modèle global – modèle régional, puis médiane et
quartiles entre couples, sur une grille commune de 1° (moyenne des mailles 0,11° contenues dans chaque cellule de 1°). Périodes : historique 1986-2005 (l'historique EURO-CORDEX s'arrête en 2005),
puis 2021-2040, 2041-2060, 2081-2100 pour RCP2.6 (faible), RCP4.5 (médian), RCP8.5 (fort). Hypothèse CatMap : le facteur est appliqué à toutes les périodes de retour.

Les couples disponibles (un seul membre par couple) viennent des contraintes réelles du CDS lues le 2026-12-10 (``PAIRS_RAW``). Les requêtes sont découpées en blocs de quelques années (taille du fichier) ;
la boîte demandée doit rester modeste (le domaine entier pèse plusieurs Go par bloc). La vitesse du vent est la vitesse moyenne journalière à 10 m (pas la rafale).
Cache durable : ``rain_cordex/`` et ``gust_cordex/``. NON testé en réel (réseau bloqué) : tests avec faux CDS.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import climfactors_cds as cc
from . import climfactors_severino as sv
from . import jobs
from . import wind

DATASET = "projections-cordex-domains-single-levels"
SCENARIO_EXP = {"faible": "rcp_2_6", "median": "rcp_4_5", "fort": "rcp_8_5"}
HIST_YEARS = (1986, 2005)
HORIZON_YEARS = cc.HORIZON_YEARS
MIN_YEARS = 15
VARIABLES = {
    "rain": {"folder": "rain_cordex", "cds": "mean_precipitation_flux", "scale": 86400.0, "unit": "mm/jour", "min_hist": 1.0,
             "label": "Pluie journalière maximale (flux moyen journalier converti en mm/jour)"},
    "wind": {"folder": "gust_cordex", "cds": "10m_wind_speed", "scale": 1.0, "unit": "m/s", "min_hist": 2.0,
             "label": "Vitesse moyenne journalière du vent à 10 m, maximale annuelle (pas la rafale)"},
}
DEFAULT_BOX = (42.0, -5.0, 51.5, 8.5)                  # France métropolitaine (sud, ouest, nord, est)
PAIRS_RAW = {
    "mean_precipitation_flux": (
        "cccma_canesm2|clmcom_clm_cclm4_8_17|r1i1p1|1950-2005|||2006-2100",
        "cccma_canesm2|gerics_remo2015|r1i1p1|1950-2005|||2006-2100",
        "cnrm_cerfacs_cm5|clmcom_clm_cclm4_8_17|r1i1p1|1950-2005||2006-2100|2006-2100",
        "cnrm_cerfacs_cm5|clmcom_eth_cosmo_crclim|r1i1p1|1951-2005|||2006-2100",
        "cnrm_cerfacs_cm5|cnrm_aladin53|r1i1p1|1950-2005|2006-2100|2006-2100|2006-2100",
        "cnrm_cerfacs_cm5|cnrm_aladin63|r1i1p1|1951-2005|2006-2100|2006-2100|2006-2100",
        "cnrm_cerfacs_cm5|dmi_hirham5|r1i1p1|1951-2005|||2006-2100",
        "cnrm_cerfacs_cm5|gerics_remo2015|r1i1p1|1950-2005|2006-2100||2006-2100",
        "cnrm_cerfacs_cm5|ictp_regcm4_6|r1i1p1|1970-2005|||2006-2100",
        "cnrm_cerfacs_cm5|ipsl_wrf381p|r1i1p1|1951-2005|||2006-2100",
        "cnrm_cerfacs_cm5|knmi_racmo22e|r1i1p1|1950-2005|2006-2100|2006-2100|2006-2100",
        "cnrm_cerfacs_cm5|mohc_hadrem3_ga7_05|r1i1p1|1951-2010|||2006-2100",
        "cnrm_cerfacs_cm5|smhi_rca4|r1i1p1|1970-2005||2006-2100|2006-2100",
        "ichec_ec_earth|clmcom_clm_cclm4_8_17|r12i1p1|1949-2005|2006-2100|2006-2100|2006-2100",
        "ichec_ec_earth|clmcom_eth_cosmo_crclim|r12i1p1|1950-2005|||2006-2100",
        "ichec_ec_earth|dmi_hirham5|r3i1p1|1951-2005|2006-2100|2006-2100|2006-2100",
        "ichec_ec_earth|gerics_remo2015|r12i1p1|1948-2005|2006-2100|2006-2100|2006-2100",
        "ichec_ec_earth|ictp_regcm4_6|r12i1p1|1970-2005|||2006-2100",
        "ichec_ec_earth|ipsl_wrf381p|r12i1p1|1951-2005|||2006-2100",
        "ichec_ec_earth|knmi_racmo22e|r12i1p1|1950-2005|2006-2100|2006-2100|2006-2100",
        "ichec_ec_earth|mohc_hadrem3_ga7_05|r12i1p1|1951-2005|2006-2100||2006-2100",
        "ichec_ec_earth|smhi_rca4|r12i1p1|1970-2005|2006-2100|2006-2100|2006-2100",
        "ichec_ec_earth|uhoh_wrf361h|r12i1p1|1970-2005|||2006-2100",
        "ipsl_cm5a_mr|dmi_hirham5|r1i1p1|1951-2005|||2006-2100",
        "ipsl_cm5a_mr|gerics_remo2015|r1i1p1|1950-2005|||2006-2100",
        "ipsl_cm5a_mr|ipsl_wrf381p|r1i1p1|1951-2005||2006-2100|2006-2100",
        "ipsl_cm5a_mr|knmi_racmo22e|r1i1p1|1951-2005|||2006-2100",
        "ipsl_cm5a_mr|smhi_rca4|r1i1p1|1970-2005||2006-2100|2006-2100",
        "miroc_miroc5|clmcom_clm_cclm4_8_17|r1i1p1|1950-2005|2006-2100||2006-2100",
        "miroc_miroc5|gerics_remo2015|r1i1p1|1948-2005|2006-2100||2006-2100",
        "miroc_miroc5|uhoh_wrf361h|r1i1p1|1970-2005|||2006-2100",
        "mohc_hadgem2_es|clmcom_clm_cclm4_8_17|r1i1p1|1949-2005||2006-2099|2006-2099",
        "mohc_hadgem2_es|clmcom_eth_cosmo_crclim|r1i1p1|1950-2005|||2006-2098",
        "mohc_hadgem2_es|cnrm_aladin63|r1i1p1|1951-2005|||2006-2099",
        "mohc_hadgem2_es|dmi_hirham5|r1i1p1|1951-2005|2006-2099|2006-2099|2006-2099",
        "mohc_hadgem2_es|gerics_remo2015|r1i1p1|1950-2005|2006-2099|2006-2099|2006-2099",
        "mohc_hadgem2_es|ictp_regcm4_6|r1i1p1|1970-2005|2005-2099||2005-2099",
        "mohc_hadgem2_es|ipsl_wrf381p|r1i1p1|1951-2005|||2006-2099",
        "mohc_hadgem2_es|knmi_racmo22e|r1i1p1|1950-2005|2006-2099|2006-2099|2006-2099",
        "mohc_hadgem2_es|mohc_hadrem3_ga7_05|r1i1p1|1951-2005|2005-2099||2005-2099",
        "mohc_hadgem2_es|smhi_rca4|r1i1p1|1970-2005|2006-2099|2006-2099|2006-2099",
        "mohc_hadgem2_es|uhoh_wrf361h|r1i1p1|1970-2005|||2006-2099",
        "mpi_m_mpi_esm_lr|clmcom_clm_cclm4_8_17|r1i1p1|1949-2005||2006-2100|2006-2100",
        "mpi_m_mpi_esm_lr|clmcom_eth_cosmo_crclim|r1i1p1|1949-2005|||2006-2100",
        "mpi_m_mpi_esm_lr|cnrm_aladin63|r1i1p1|1951-2005|||2006-2100",
        "mpi_m_mpi_esm_lr|dmi_hirham5|r1i1p1|1951-2005|||2006-2100",
        "mpi_m_mpi_esm_lr|gerics_remo2015|r3i1p1|1950-2005|||2006-2100",
        "mpi_m_mpi_esm_lr|ictp_regcm4_6|r1i1p1|1970-2005|2005-2100||2006-2100",
        "mpi_m_mpi_esm_lr|ipsl_wrf381p|r1i1p1|1951-2005|||2006-2100",
        "mpi_m_mpi_esm_lr|knmi_racmo22e|r1i1p1|1950-2005|2006-2100||2006-2100",
        "mpi_m_mpi_esm_lr|mohc_hadrem3_ga7_05|r1i1p1|1951-2005|||2006-2100",
        "mpi_m_mpi_esm_lr|mpi_csc_remo2009|r1i1p1|1950-2005|2006-2100|2006-2100|2006-2100",
        "mpi_m_mpi_esm_lr|smhi_rca4|r1i1p1|1970-2005|2006-2100|2006-2100|2006-2100",
        "mpi_m_mpi_esm_lr|uhoh_wrf361h|r1i1p1|1970-2005|2006-2100||2006-2100",
        "ncc_noresm1_m|clmcom_eth_cosmo_crclim|r1i1p1|1950-2005|||2006-2100",
        "ncc_noresm1_m|cnrm_aladin63|r1i1p1|1950-2005|||2006-2100",
        "ncc_noresm1_m|dmi_hirham5|r1i1p1|1951-2005||2006-2100|2006-2100",
        "ncc_noresm1_m|gerics_remo2015|r1i1p1|1950-2005|2006-2100|2006-2100|2006-2100",
        "ncc_noresm1_m|ictp_regcm4_6|r1i1p1|1970-2005|2006-2100||2006-2100",
        "ncc_noresm1_m|ipsl_wrf381p|r1i1p1|1951-2005|||2006-2100",
        "ncc_noresm1_m|knmi_racmo22e|r1i1p1|1950-2005|2006-2100||2006-2100",
        "ncc_noresm1_m|mohc_hadrem3_ga7_05|r1i1p1|1951-2005|||2006-2100",
        "ncc_noresm1_m|smhi_rca4|r1i1p1|1970-2005|2006-2100|2006-2100|2006-2100",
    ),
    "10m_wind_speed": (
        "cccma_canesm2|clmcom_clm_cclm4_8_17|r1i1p1|1950-2005|||2006-2100",
        "cccma_canesm2|gerics_remo2015|r1i1p1|1950-2005|||2006-2100",
        "cnrm_cerfacs_cm5|clmcom_clm_cclm4_8_17|r1i1p1|1950-2005||2006-2100|2006-2100",
        "cnrm_cerfacs_cm5|clmcom_eth_cosmo_crclim|r1i1p1|1951-2005|||2006-2100",
        "cnrm_cerfacs_cm5|cnrm_aladin63|r1i1p1|1951-2005|2006-2100|2006-2100|2006-2100",
        "cnrm_cerfacs_cm5|dmi_hirham5|r1i1p1|1951-2005|||2006-2100",
        "cnrm_cerfacs_cm5|gerics_remo2015|r1i1p1|1950-2005|2006-2100||2006-2100",
        "cnrm_cerfacs_cm5|ictp_regcm4_6|r1i1p1|1970-2005|||2006-2100",
        "cnrm_cerfacs_cm5|ipsl_wrf381p|r1i1p1|1951-2005|||2006-2100",
        "cnrm_cerfacs_cm5|knmi_racmo22e|r1i1p1|1950-2005|2006-2100|2006-2100|2006-2100",
        "cnrm_cerfacs_cm5|mohc_hadrem3_ga7_05|r1i1p1|1951-2010|||2006-2100",
        "cnrm_cerfacs_cm5|smhi_rca4|r1i1p1|1970-2005||2006-2100|2006-2100",
        "ichec_ec_earth|clmcom_clm_cclm4_8_17|r12i1p1|1949-2005|2006-2100|2006-2100|2006-2100",
        "ichec_ec_earth|clmcom_eth_cosmo_crclim|r12i1p1|1950-2005|||2006-2100",
        "ichec_ec_earth|dmi_hirham5|r3i1p1|1951-2005|2006-2100|2006-2100|2006-2100",
        "ichec_ec_earth|gerics_remo2015|r12i1p1|1948-2005|2006-2100|2006-2100|2006-2100",
        "ichec_ec_earth|ictp_regcm4_6|r12i1p1|1970-2005|||2006-2100",
        "ichec_ec_earth|ipsl_wrf381p|r12i1p1|1951-2005|||2006-2100",
        "ichec_ec_earth|knmi_racmo22e|r12i1p1|1950-2005|2006-2100|2006-2100|2006-2100",
        "ichec_ec_earth|mohc_hadrem3_ga7_05|r12i1p1|1951-2005|2006-2100||2006-2100",
        "ichec_ec_earth|smhi_rca4|r12i1p1|1970-2005|2006-2100|2006-2100|2006-2100",
        "ichec_ec_earth|uhoh_wrf361h|r12i1p1|1970-2005|||2006-2100",
        "ipsl_cm5a_mr|dmi_hirham5|r1i1p1|1951-2005|||2006-2100",
        "ipsl_cm5a_mr|gerics_remo2015|r1i1p1|1950-2005|||2006-2100",
        "ipsl_cm5a_mr|ipsl_wrf381p|r1i1p1|1951-2005||2006-2100|2006-2100",
        "ipsl_cm5a_mr|knmi_racmo22e|r1i1p1|1951-2005|||2006-2100",
        "ipsl_cm5a_mr|smhi_rca4|r1i1p1|1970-2005||2006-2100|2006-2100",
        "miroc_miroc5|clmcom_clm_cclm4_8_17|r1i1p1|1950-2005|2006-2100||2006-2100",
        "miroc_miroc5|gerics_remo2015|r1i1p1|1948-2005|2006-2100||2006-2100",
        "miroc_miroc5|uhoh_wrf361h|r1i1p1|1970-2005|||2006-2100",
        "mohc_hadgem2_es|clmcom_clm_cclm4_8_17|r1i1p1|1949-2005||2006-2099|2006-2099",
        "mohc_hadgem2_es|clmcom_eth_cosmo_crclim|r1i1p1|1950-2005|||2006-2098",
        "mohc_hadgem2_es|cnrm_aladin63|r1i1p1|1951-2005|||2006-2099",
        "mohc_hadgem2_es|dmi_hirham5|r1i1p1|1951-2005|2006-2099|2006-2099|2006-2099",
        "mohc_hadgem2_es|gerics_remo2015|r1i1p1|1950-2005|2006-2099|2006-2099|2006-2099",
        "mohc_hadgem2_es|ictp_regcm4_6|r1i1p1|1970-2005|2005-2099||2005-2099",
        "mohc_hadgem2_es|ipsl_wrf381p|r1i1p1|1951-2005|||2006-2099",
        "mohc_hadgem2_es|knmi_racmo22e|r1i1p1|1950-2005|2006-2099|2006-2099|2006-2099",
        "mohc_hadgem2_es|mohc_hadrem3_ga7_05|r1i1p1|1951-2005|2005-2099||2005-2099",
        "mohc_hadgem2_es|smhi_rca4|r1i1p1|1970-2005|2006-2099|2006-2099|2006-2099",
        "mohc_hadgem2_es|uhoh_wrf361h|r1i1p1|1970-2005|||2006-2099",
        "mpi_m_mpi_esm_lr|clmcom_clm_cclm4_8_17|r1i1p1|1949-2005||2006-2100|2006-2100",
        "mpi_m_mpi_esm_lr|clmcom_eth_cosmo_crclim|r1i1p1|1949-2005|||2006-2100",
        "mpi_m_mpi_esm_lr|cnrm_aladin63|r1i1p1|1951-2005|||2006-2100",
        "mpi_m_mpi_esm_lr|dmi_hirham5|r1i1p1|1951-2005|||2006-2100",
        "mpi_m_mpi_esm_lr|gerics_remo2015|r3i1p1|1950-2005|||2006-2100",
        "mpi_m_mpi_esm_lr|ictp_regcm4_6|r1i1p1|1970-2005|2005-2100||2006-2100",
        "mpi_m_mpi_esm_lr|ipsl_wrf381p|r1i1p1|1951-2005|||2006-2100",
        "mpi_m_mpi_esm_lr|knmi_racmo22e|r1i1p1|1950-2005|2006-2100||2006-2100",
        "mpi_m_mpi_esm_lr|mohc_hadrem3_ga7_05|r1i1p1|1951-2005|||2006-2100",
        "mpi_m_mpi_esm_lr|mpi_csc_remo2009|r1i1p1|1950-2005|2006-2100|2006-2100|2006-2100",
        "mpi_m_mpi_esm_lr|smhi_rca4|r1i1p1|1970-2005|2006-2100|2006-2100|2006-2100",
        "mpi_m_mpi_esm_lr|uhoh_wrf361h|r1i1p1|1970-2005|2006-2100||2006-2100",
        "ncc_noresm1_m|clmcom_eth_cosmo_crclim|r1i1p1|1950-2005|||2006-2100",
        "ncc_noresm1_m|cnrm_aladin63|r1i1p1|1950-2005|||2006-2100",
        "ncc_noresm1_m|dmi_hirham5|r1i1p1|1951-2005||2006-2100|2006-2100",
        "ncc_noresm1_m|gerics_remo2015|r1i1p1|1950-2005|2006-2100|2006-2100|2006-2100",
        "ncc_noresm1_m|ictp_regcm4_6|r1i1p1|1970-2005|2006-2100||2006-2100",
        "ncc_noresm1_m|ipsl_wrf381p|r1i1p1|1951-2005|||2006-2100",
        "ncc_noresm1_m|knmi_racmo22e|r1i1p1|1950-2005|2006-2100||2006-2100",
        "ncc_noresm1_m|mohc_hadrem3_ga7_05|r1i1p1|1951-2005|||2006-2100",
        "ncc_noresm1_m|smhi_rca4|r1i1p1|1970-2005|2006-2100|2006-2100|2006-2100",
    ),
}

def pairs(kind: str) -> list:
    """[(gcm, rcm, membre, {expérience: (an_début, an_fin)})] pour pluie ou vent."""
    out = []
    for line in PAIRS_RAW[VARIABLES[kind]["cds"]]:
        g, r, m, h, r26, r45, r85 = line.split("|")
        ex = {}
        for name, v in (("historical", h), ("rcp_2_6", r26), ("rcp_4_5", r45), ("rcp_8_5", r85)):
            if v:
                a, b = v.split("-")
                ex[name] = (int(a), int(b))
        out.append((g, r, m, ex))
    return out


def label(g: str, r: str) -> str:
    return f"{g}~{r}"


def blocks(y0: int, y1: int, size: int) -> list:
    return [(a, min(a + size - 1, y1)) for a in range(int(y0), int(y1) + 1, int(size))]


def clip(exp_range, y0: int, y1: int) -> Optional[tuple]:
    a, b = max(exp_range[0], y0), min(exp_range[1], y1)
    return (a, b) if b >= a else None


def build_request(variable: str, exp: str, gcm: str, rcm: str, member: str, y0: int, y1: int, area, variant: int = 0) -> dict:
    s, w, n, e = (float(v) for v in area)
    req = {"domain": "europe", "experiment": exp, "horizontal_resolution": "0_11_degree_x_0_11_degree", "temporal_resolution": "daily_mean", "variable": variable,
           "gcm_model": gcm, "rcm_model": rcm, "ensemble_member": member, "year": [str(y) for y in range(int(y0), int(y1) + 1)],
           "month": [f"{m:02d}" for m in range(1, 13)], "area": [n, w, s, e]}
    req.update(cc.REQUEST_VARIANTS[min(variant, len(cc.REQUEST_VARIANTS) - 1)])
    return req


def bin_regrid(lat2d, lon2d, fields, glat, glon, step: float = cc.STEP_DEG) -> np.ndarray:
    """Moyenne des mailles source (grille tournée, lat/lon 2D) contenues dans chaque cellule de la grille commune ; fields : (n, Y, X) → (n, nlat, nlon), NaN si aucune maille."""
    la = np.asarray(lat2d, float).ravel()
    lo = np.asarray(lon2d, float).ravel()
    lo = np.where(lo > 180, lo - 360, lo)
    i = np.rint((la - glat[0]) / step).astype(int)
    j = np.rint((lo - glon[0]) / step).astype(int)
    ok = (i >= 0) & (i < len(glat)) & (j >= 0) & (j < len(glon)) & np.isfinite(la) & np.isfinite(lo)
    flat = i[ok] * len(glon) + j[ok]
    ncell = len(glat) * len(glon)
    f = np.asarray(fields, float)
    out = np.full((f.shape[0], ncell), np.nan)
    cnt = np.bincount(flat, minlength=ncell)
    for k in range(f.shape[0]):
        v = f[k].ravel()[ok]
        good = np.isfinite(v)
        sm = np.bincount(flat[good], weights=v[good], minlength=ncell)
        c = np.bincount(flat[good], minlength=ncell)
        with np.errstate(all="ignore"):
            out[k] = np.where(c > 0, sm / c, np.nan)
    return out.reshape(f.shape[0], len(glat), len(glon))


# ----------------------------------------------------------------------------- cache et agrégation
def _key(*a) -> str:
    return "__".join(str(x) for x in a)


def file_name(kind: str, scn: str, horizon: int) -> str:
    return f"{VARIABLES[kind]['folder']}/cordex_{scn}_{horizon}.npz"


def parts_name(kind: str) -> str:
    return f"{VARIABLES[kind]['folder']}/parts.npz"


def pair_parts_name(kind: str, pair: str) -> str:
    """Un fichier de reprise PAR COUPLE modèle~RCM : un fichier unique dépassait la limite d'écriture de l'API GitHub (HTTP 422 « file too large »)."""
    return f"{VARIABLES[kind]['folder']}/parts_{pair.replace('~', '__')}.npz"


def pair_labels(kind: str) -> list:
    return sorted({label(g, r) for g, r, _m, _ex in pairs(kind)})


def load_parts(store, kind: str) -> dict:
    """Cache de reprise complet : ancien fichier unique ``parts.npz`` (s'il existe) puis un fichier par couple (prioritaire)."""
    parts = cc.decode_parts(store.get(parts_name(kind)))
    for pl in pair_labels(kind):
        parts.update(cc.decode_parts(store.get(pair_parts_name(kind, pl))))
    return parts


def pair_of_key(k: str) -> Optional[str]:
    return k.split("__")[1] if k.startswith("A__") and len(k.split("__")) > 2 else None


def manifest_name(kind: str) -> str:
    return f"{VARIABLES[kind]['folder']}/manifest.json"


def read_manifest(store, kind: str) -> dict:
    try:
        raw = store.get(manifest_name(kind))
        return json.loads(raw.decode("utf-8")) if raw else {}
    except Exception:                                                  # noqa: BLE001
        return {}


def encode_block(years, fields) -> np.ndarray:
    """(1 + n, ncell) : ligne 0 = années (complétées de NaN), puis un champ aplati par année."""
    n, nc = fields.shape
    head = np.full(nc, np.nan)
    head[:n] = np.asarray(years, float)
    return np.vstack([head[None, :], fields])


def decode_block(arr) -> tuple:
    a = np.asarray(arr, float)
    n = a.shape[0] - 1
    return a[0, :n].astype(int), a[1:]


def mean_over(parts: dict, pair: str, exp: str, y0: int, y1: int) -> Optional[np.ndarray]:
    stack = []
    for k, v in parts.items():
        if k.startswith(f"A__{pair}__{exp}__"):
            ys, f = decode_block(v)
            for yr, row in zip(ys, f):
                if y0 <= yr <= y1:
                    stack.append(row)
    if len(stack) < MIN_YEARS:
        return None
    with np.errstate(all="ignore"):
        return np.nanmean(np.stack(stack), axis=0)


def build_outputs(parts: dict, kind: str, glat, glon, min_models: int = cc.MIN_MODELS) -> tuple:
    cfg = VARIABLES[kind]
    gl, go = np.repeat(glat, len(glon)), np.tile(glon, len(glat))
    labels = sorted({k.split("__")[1] for k in parts if k.startswith("A__")})
    hist = {p: mean_over(parts, p, "historical", *HIST_YEARS) for p in labels}
    outs, man = {}, {}
    for scn, exp in SCENARIO_EXP.items():
        for h, (y0, y1) in HORIZON_YEARS.items():
            facs, used = [], []
            for p in labels:
                if hist[p] is None:
                    continue
                fut = mean_over(parts, p, exp, y0, y1)
                if fut is None:
                    continue
                with np.errstate(all="ignore"):
                    facs.append(np.where(hist[p] >= cfg["min_hist"], fut / hist[p], np.nan))
                used.append(p)
            if len(facs) >= min_models:
                agg = sv.aggregate(facs, gl, go)
                meta = {"source": "EURO-CORDEX, Copernicus CDS " + DATASET, "variable": kind, "scenario": exp, "horizon": h,
                        "periode": f"{y0}-{y1} contre {HIST_YEARS[0]}-{HIST_YEARS[1]}", "n_models": len(used), "models": ",".join(used),
                        "method": "moyenne des maxima annuels journaliers, rapport futur/historique par couple GCM-RCM, grille 1°, médiane et quartiles",
                        "built": time.strftime("%Y-%m-%d")}
                outs[file_name(kind, scn, h)] = sv.encode(agg, meta)
                man[f"{scn}_{h}"] = {"n_models": len(used), "built": meta["built"]}
    return outs, {"variable": kind, "unit": cfg["unit"], "files": man, "pairs_with_history": sum(1 for v in hist.values() if v is not None)}


# ----------------------------------------------------------------------------- calcul
def make_tasks(kind: str, selection: Optional[set], block_years: int) -> list:
    """Liste des (couple, expérience, an_début, an_fin) à demander, avec les années réellement disponibles."""
    tasks = []
    for g, r, m, ex in pairs(kind):
        pl = label(g, r)
        if selection is not None and pl not in selection:
            continue
        spans = []
        if "historical" in ex:
            spans.append(("historical", HIST_YEARS))
        for scn, exp in SCENARIO_EXP.items():
            if exp in ex:
                for h, yy in HORIZON_YEARS.items():
                    spans.append((exp, yy))
        for exp, (y0, y1) in spans:
            c = clip(ex[exp], y0, y1)
            if c is None or c[1] - c[0] + 1 < 10:
                continue
            for a, b in blocks(c[0], c[1], block_years):
                tasks.append((pl, g, r, m, exp, a, b))
    return tasks


def progress_report(store, kind: str, area, selection=None, block_years: int = 5) -> dict:
    """Comparaison du cache de reprise avec les requêtes prévues : ``{done, total, missing_by_model, box_ok}``."""
    parts = load_parts(store, kind)
    miss: dict = {}
    tasks = make_tasks(kind, set(selection) if selection else None, block_years)
    for t in tasks:
        if _key("A", t[0], t[4], t[5]) not in parts:
            miss.setdefault(t[0], []).append(f"{t[4]} {t[5]}-{t[6]}")
    box = parts.get("BOX")
    return {"done": len(tasks) - sum(len(v) for v in miss.values()), "total": len(tasks), "missing_by_model": miss,
            "box_ok": box is None or bool(np.allclose(box, np.asarray(area, float))), "has_parts": bool(parts)}


def run_job(job, store, client, kind: str, area=DEFAULT_BOX, selection=None, workers: int = 3, save_every_s: float = 600.0, block_years: int = 5,
            sleep: Optional[Callable] = None, tmp_dir: Optional[Path] = None, reader: Optional[Callable] = None) -> None:
    cfg = VARIABLES[kind]
    nap = sleep or (lambda s: job.stop_event.wait(s))
    tmp_dir = Path(tmp_dir or wind.CACHE_DIR)
    glat, glon = cc.common_grid(area)
    if len(glat) == 0 or len(glon) == 0:
        job.log(f"Boîte invalide {[float(x) for x in area]} (sud, ouest, nord, est) : la grille de {cc.STEP_DEG:g}° est vide. Calcul non lancé.")
        return
    legacy = bool(cc.decode_parts(store.get(parts_name(kind))))
    parts = load_parts(store, kind)
    box_prev = parts.get("BOX")
    if box_prev is not None and not np.allclose(box_prev, np.asarray(area, float)):
        job.log(f"Le cache de reprise existant a été construit pour la boîte {[float(x) for x in box_prev]} ; la boîte demandée est {[float(x) for x in area]}. "
                f"Reprenez avec la même boîte, ou supprimez les fichiers parts*.npz de {VARIABLES[kind]['folder']}/ dans le dépôt de cache. Calcul non lancé.")
        return
    parts["BOX"] = np.asarray(area, np.float32)
    all_tasks = make_tasks(kind, set(selection) if selection else None, block_years)
    todo = [t for t in all_tasks if _key("A", t[0], t[4], t[5]) not in parts]
    total_all = len(all_tasks)
    job.s["total"] = total_all
    job.progress(done=total_all - len(todo), skipped=total_all - len(todo))
    job.log(f"{len(todo)} requête(s) à faire ({total_all - len(todo)} déjà en cache), blocs de {block_years} an(s), {int(workers)} simultanée(s) demandée(s), grille {len(glat)}×{len(glon)} à {cc.STEP_DEG:g}°.")
    if not todo:
        job.log("Toutes les requêtes demandées sont déjà dans le cache de reprise : rien à télécharger.")
        mark = cc.progress_dict(total_all, total_all, area, block_years, 0.0)
        try:
            man = read_manifest(store, kind)
            if man:
                man["progress"] = mark
                store.put(manifest_name(kind), json.dumps(man, ensure_ascii=False, indent=1).encode("utf-8"), f"EURO-CORDEX {kind} : avancement")
        except Exception:                                            # noqa: BLE001
            pass
        return
    gate = None
    if int(workers) > 1:
        jobs.CDS_GATE.register(f"cordex_{kind}", int(workers))
        gate = jobs.CDS_GATE
    lock = threading.Lock()
    fails: dict = {}
    oks: dict = {}
    excluded: set = set()
    st = {"done": total_all - len(todo), "errors": 0, "last": time.time(), "dirty": False,
          "dirty_pairs": {pair_of_key(k) for k in parts if pair_of_key(k)} if legacy else set()}       # migration : l'ancien fichier unique est réparti par couple au premier enregistrement
    if legacy:
        job.log("Ancien fichier de reprise unique détecté : il est réparti en un fichier par couple au premier enregistrement (l'ancien parts.npz peut ensuite être supprimé du dépôt de cache).")
    import queue
    qq: "queue.Queue" = queue.Queue()
    for t in todo:
        qq.put(t)

    def flush(final: bool = False) -> None:
        with lock:
            snap = dict(parts)
            dp = set(st["dirty_pairs"])
            dirty = st["dirty"] or bool(dp)
            st["dirty"], st["last"] = False, time.time()
        if not dirty and not final:
            return
        saved = set()
        for pl in sorted(dp):                                        # un échec d'écriture sur un couple n'empêche ni les autres couples ni les fichiers de facteurs
            try:
                sub = {k: v for k, v in snap.items() if k == "BOX" or pair_of_key(k) == pl}
                store.put(pair_parts_name(kind, pl), cc.encode_parts(sub), f"EURO-CORDEX {kind} : reprise {pl} ({len(sub) - 1} tableaux)")
                saved.add(pl)
            except Exception as e:                                   # noqa: BLE001
                job.log(f"Enregistrement impossible ({pl}) : {type(e).__name__}: {str(e)[:200]}")
        with lock:
            st["dirty_pairs"] -= saved
        try:
            outs, man = build_outputs(snap, kind, glat, glon)
            for name, raw in outs.items():
                store.put(name, raw, f"EURO-CORDEX {kind} : {name}")
            man["progress"] = cc.progress_dict(st["done"], total_all - sum(1 for _t in all_tasks if _t[0] in excluded), area, block_years, 0.0)
            if excluded:
                man["excluded_pairs"] = sorted(excluded)
            store.put(manifest_name(kind), json.dumps(man, ensure_ascii=False, indent=1).encode("utf-8"), f"EURO-CORDEX {kind} : manifeste")
            job.log(f"Cache enregistré ({len(saved)} fichier(s) de reprise, {len(snap) - 1} tableaux, {len(outs)} fichier(s) de facteurs).")
        except Exception as e:                                       # noqa: BLE001
            job.log(f"Enregistrement impossible : {type(e).__name__}: {str(e)[:200]}")

    def do(task) -> None:
        pl, g, r, m, exp, a, b = task
        import shutil
        tmpf = tmp_dir / f"cordex_{kind}_{pl}_{exp}_{a}.nc"
        workdir = tmp_dir / f"x_cordex_{kind}_{pl}_{exp}_{a}"
        path = cc._retrieve_task(client, lambda v: build_request(cfg["cds"], exp, g, r, m, a, b, area, v), tmpf, job, gate, nap, dataset=DATASET)
        if path is None:
            return
        ys, rows = [], []
        try:
            for yr, mx, la, lo in (reader or cc.read_year_maxima)(path, cfg["scale"], workdir):
                if not (a <= yr <= b):
                    continue
                if np.ndim(la) == 1 and np.ndim(lo) == 1:
                    lo, la = np.meshgrid(lo, la)
                if np.shape(la) != np.shape(mx) or np.shape(lo) != np.shape(mx):
                    raise ValueError(f"formes incohérentes : champ {np.shape(mx)}, latitude {np.shape(la)}, longitude {np.shape(lo)} (fichier ignoré).")
                rows.append(bin_regrid(la, lo, np.asarray(mx)[None], glat, glon)[0].ravel())
                ys.append(yr)
        finally:
            Path(path).unlink(missing_ok=True)
            shutil.rmtree(workdir, ignore_errors=True)
        if not ys:
            raise ValueError("aucune année complète dans la réponse.")
        with lock:
            parts[_key("A", pl, exp, a)] = encode_block(ys, np.stack(rows)).astype(np.float32)
            oks[pl] = oks.get(pl, 0) + 1
            st["done"] += 1
            st["dirty"] = True
            st["dirty_pairs"].add(pl)
        job.progress(done=st["done"], completed=1)
        job.log(f"OK {pl} {exp} {a}-{b}")

    def worker() -> None:
        while not job.stopping:
            try:
                t = qq.get_nowait()
            except queue.Empty:
                return
            if t[0] in excluded:
                continue
            try:
                do(t)
            except cc.LicenceError:
                job.log("Licence CORDEX non acceptée sur votre compte Copernicus : ouvrez la page du jeu « CORDEX regional climate model data on single levels » sur cds.climate.copernicus.eu "
                        "(onglet Download), acceptez la licence en bas de page, puis relancez. Calcul arrêté.")
                job.stop()
                return
            except Exception as e:                                   # noqa: BLE001
                with lock:
                    st["errors"] += 1
                    fails[t[0]] = fails.get(t[0], 0) + 1
                    if fails[t[0]] >= 3 and not oks.get(t[0]) and t[0] not in excluded:
                        excluded.add(t[0])
                        job.log(f"Couple {t[0]} écarté pour cette session : {fails[t[0]]} échecs sans aucun succès (même cause à chaque fois). Ses requêtes restantes ne sont pas envoyées ; "
                                "retirez-le de la sélection ou relancez après correction.")
                job.progress(errors=st["errors"])
                job.log(f"Échec {t[0]} {t[4]} {t[5]}-{t[6]} : {type(e).__name__}: {str(e)[:250]}")
            if save_every_s and time.time() - st["last"] >= save_every_s:
                flush()

    ths = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, int(workers)))]
    try:
        for t in ths:
            t.start()
        for t in ths:
            t.join()
    finally:
        if gate is not None:
            jobs.CDS_GATE.unregister(f"cordex_{kind}")
    flush(final=True)
    job.log(("Arrêté" if job.stopping else "Terminé") + f" : {st['done']}/{total_all} requêtes en cache, {st['errors']} échec(s).")
