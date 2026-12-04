"""Sécheresse (retrait-gonflement des argiles, RGA) : aléa d'humidité du sol mondial + susceptibilité du terrain. PAS de taux de dommage.

Aléa : série mensuelle d'humidité du sol ERA5-Land (couches 0-7, 7-28, 28-100, 100-289 cm ; mailles de 0,1°, mondial, 1950 à aujourd'hui), moyennée sur les couches choisies
(pondérée par l'épaisseur), puis transformée en indice au choix :
* « SWI relatif » : (θ − θmin) / (θmax − θmin) par maille sur la période de référence, puis moyenne mobile sur k mois. Ce n'est PAS le SWI officiel de Météo-France :
  celui-ci utilise la capacité au champ et le point de flétrissement du modèle ISBA (Vidal et al., 2010), absents d'ERA5-Land, et n'existe que sur la France ;
* « SSWI » (indice d'humidité du sol standardisé, Vidal et al., 2010) : moyenne mobile sur k mois, puis standardisation par mois calendaire (positions de Weibull sur la
  période de référence, quantile de la loi normale). Vidal et al. utilisent une estimation de densité par noyau ; CatMap utilise les rangs (différence documentée).
Trois façons d'étudier l'aléa, chacune avec périodes de retour par ajustement GEV par moments L sur toute la série disponible (1951-2025, 75 ans) :
1. niveau (critère CatNat de Météo-France : indice moyen sur 3 mois, classé sur 50 ans) : minimum annuel de l'indice ; niveau de retour = −GEV des valeurs opposées ;
2. intensité cumulée (« magnitude » de la CCR ; Barthelemy et al., 2024) : somme annuelle des écarts de l'indice sous un seuil de percentile ;
3. variation (retrait après gonflement ; mouvement vertical de Corti et al., 2011) : chute maximale de l'indice dans une fenêtre glissante (plus haut valeur avant la valeur
   courante moins la valeur courante), maximum annuel.
Terrain : argile 0-100 cm (OpenLandMap ou SoilGrids, au choix) en 4 classes (repères de texture USDA à calibrer sur la carte d'exposition du BRGM) ; facteurs
aggravants, fournis en colonnes 1 / 0 (arbre, pente forte, et « aggravant » = leur somme, 0, 1 ou 2 ; ils ne modifient pas la classe d'argile, le croisement viendra avec le calcul du risque) : arbre à proximité (part de pixels WorldCover « arbres » dans un disque de rayon k × H, H hauteur d'arbre
adulte supposée ; DGALN, 2004 : 1 H pour un arbre isolé, 1,5 H pour une haie) et pente (Copernicus GLO-30, 30 m) au-dessus d'un seuil.

NON testé en réel (réseau bloqué). Limites : mailles de 11 km pour l'aléa, 250 m pour l'argile, 30 m pour la pente : pas d'échelle du bâtiment ; l'argile n'est pas la minéralogie
(smectite) ; pas de courbe dommage-indice publiée en accès libre ; seuils de pente et d'arbres sans référence chiffrée trouvée (hypothèses CatMap).
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from statistics import NormalDist
from typing import Callable, Optional

import numpy as np
import pandas as pd

from . import coastalhazard as ch
from . import rainfall as rf
from . import runoff as rs

RISK = "secheresse"
TileError = ch.TileError
STATUS = "secheresse_statut"
ERA5_MONTHLY = "ECMWF/ERA5_LAND/MONTHLY_AGGR"
LAYERS = {1: (0, 7), 2: (7, 28), 3: (28, 100), 4: (100, 289)}                 # cm
DEPTHS = {"deep": (3, 4), "root": (1, 2, 3), "all": (1, 2, 3, 4), "bottom": (4,)}
DEPTH_LABEL = {"deep": "28–289 cm (couches 3 et 4)", "root": "0–100 cm (couches 1 à 3)", "all": "0–289 cm (4 couches)", "bottom": "100–289 cm (couche 4)"}
INDEXES = {"swi": "SWI relatif (0 à 1, min-max par maille)", "sswi": "SSWI (standardisé par mois calendaire)"}
INDICATORS = {"niveau": "Niveau (minimum annuel, façon CatNat)", "intensite": "Intensité cumulée (façon CCR)", "variation": "Variation (chute maximale)"}
OL_ASSET = "OpenLandMap/SOL/SOL_CLAY-WFRACTION_USDA-3A1A1A_M/v02"             # bandes b0, b10, b30, b60, b100, b200 (% kg/kg)
OL_DEPTHS = {"b0": 0, "b10": 10, "b30": 30, "b60": 60, "b100": 100, "b200": 200}
SG_ASSET = "projects/soilgrids-isric/clay_mean"                               # g/kg ; noms de bandes non documentés : lus par expression régulière
DEM_ASSET = "COPERNICUS/DEM/GLO30"
GEM_ASSET = "projects/climate-and-sustainability/assets/gem-15_v1"          # Google GEM-15 (expérimental) : bande « dtm » (terrain nu, 15 m) ; 60°S–84°N, hors Russie, Chine, Mongolie, Groenland, Antarctique
META_ASSET = "projects/sat-io/open-datasets/facebook/meta-canopy-height"      # Meta et WRI, hauteur de canopée à 1 m (catalogue communautaire) ; nom de bande lu à l'exécution
SLOPE_SOURCES = {"glo30": "Copernicus GLO-30 (30 m, surface)", "gem15": "Google GEM-15 terrain (15 m), GLO-30 hors couverture"}
TREE_SOURCES = {"worldcover": "ESA WorldCover (10 m, part d'arbres)", "meta": "Meta et WRI : hauteur de canopée (1 m)"}
CANOPY_H = (3, 6, 10, 15, 20, 25, 30)          # classes de hauteur (m) : un arbre d'au moins h m est « à proximité » s'il est à moins de k × h m
CLAY_SOURCES = {"ol": "OpenLandMap (250 m, % kg/kg)", "sg": "SoilGrids 2.0 (250 m, g/kg)", "mean": "Moyenne des deux"}
CLAY_THRESHOLDS = (20.0, 27.0, 40.0)         # % : repères de texture USDA (sablo-argileux ≥ 20, argilo-limoneux ≥ 27, argileux ≥ 40) ; à calibrer
BRGM_LABELS = {0: "nulle", 1: "faible", 2: "moyenne", 3: "forte"}
START_YEAR, END_YEAR = 1951, 2025
REF_YEARS = END_YEAR - START_YEAR + 1                           # toute la série disponible (1951-2025)
TREE_CLASS = 10
TREE_H_DEFAULT = 15.0
TREE_MIN_SHARE = 0.10
SLOPE_DEG_DEFAULT = 5.0
CHUNK, WORKERS = 40, 4
STATIC_CHUNK = 200                                  # points par requête pour les couches du terrain (argile, pente, arbres)
CALIB_FILE = Path(__file__).resolve().parent.parent / "data" / "drought" / "clay_calibration.json"
CALIB_LEGACY = Path(__file__).resolve().parent.parent / "data" / "clay_calibration.json"      # ancien emplacement, lu s'il n'y a rien dans data/drought/
FRANCE_BBOX = (41.3, 51.1, -5.2, 9.6)          # sud, nord, ouest, est (métropole) : les points hors de France ou en mer n'ont pas de classe BRGM et sont écartés


def col(ind: str, idx: str, T: int) -> str:
    return f"{RISK}_{ind}_{idx}_RP{int(T)}"


COLS = {"clay_ol": "secheresse_argile_ol_pct", "clay_sg": "secheresse_argile_sg_pct", "clay": "secheresse_argile_pct", "clay_cls": "secheresse_argile_classe",
        "tree": "secheresse_arbre_part", "tree_f": "secheresse_arbre", "slope": "secheresse_pente_deg", "slope_f": "secheresse_pente_forte",
        "aggr": "secheresse_aggravant", "years": "secheresse_nb_annees"}


# ───────────────────────────── indices (fonctions pures) ─────────────────────────────
def trailing_mean(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    for i in range(k - 1, len(x)):
        w = x[i - k + 1:i + 1]
        if np.all(np.isfinite(w)):
            out[i] = w.mean()
    return out


def swi_relative(theta: np.ndarray, ref: np.ndarray, k: int = 3) -> np.ndarray:
    lo, hi = np.nanmin(theta[ref]), np.nanmax(theta[ref])
    if not np.isfinite(lo) or hi - lo < 1e-9:
        return np.full(len(theta), np.nan)
    return trailing_mean((theta - lo) / (hi - lo), k)


def sswi(theta: np.ndarray, months: np.ndarray, ref: np.ndarray, k: int = 3) -> np.ndarray:
    """Moyenne mobile sur k mois, puis par mois calendaire : p = rang de Weibull (i / (n + 1), égalités au rang moyen) dans l'échantillon de référence, SSWI = Φ⁻¹(p)."""
    s = trailing_mean(theta, k)
    out = np.full(len(s), np.nan)
    nd = NormalDist()
    for m in range(1, 13):
        sel = months == m
        sample = np.sort(s[sel & ref & np.isfinite(s)])
        n = len(sample)
        if n < 10:
            continue
        for i in np.nonzero(sel & np.isfinite(s))[0]:
            lo, hi = np.searchsorted(sample, s[i], "left"), np.searchsorted(sample, s[i], "right")
            p = ((lo + hi + 1) / 2.0) / (n + 1)
            out[i] = nd.inv_cdf(min(max(p, 1.0 / (n + 1)), n / (n + 1.0)))
    return out


def annual_level(s: np.ndarray, years: np.ndarray, y_list) -> np.ndarray:
    return np.array([np.nanmin(s[years == y]) if np.any(np.isfinite(s[years == y])) else np.nan for y in y_list])


def annual_intensity(s: np.ndarray, years: np.ndarray, ref: np.ndarray, y_list, pct: float) -> np.ndarray:
    thr = np.nanpercentile(s[ref], pct)
    return np.array([np.nansum(np.maximum(0.0, thr - s[years == y])) if np.any(np.isfinite(s[years == y])) else np.nan for y in y_list])


def annual_variation(s: np.ndarray, years: np.ndarray, y_list, window: int) -> np.ndarray:
    """Chute maximale : max sur la fenêtre de ``window`` mois se terminant au mois courant moins la valeur du mois courant ; maximum sur les mois de l'année."""
    drop = np.full(len(s), np.nan)
    for j in range(len(s)):
        w = s[max(0, j - window + 1):j + 1]
        if np.isfinite(s[j]) and np.any(np.isfinite(w)):
            drop[j] = np.nanmax(w) - s[j]
    return np.array([np.nanmax(drop[years == y]) if np.any(np.isfinite(drop[years == y])) else np.nan for y in y_list])


def return_levels(annual: np.ndarray, kind: str, periods) -> dict:
    """Niveaux de retour par GEV (moments L). Niveau : séries de minimums → on ajuste −x puis on change le signe. Vide si moins de MIN_YEARS valeurs."""
    x = np.asarray(annual, float)
    x = x[np.isfinite(x)]
    if len(x) < rf.MIN_YEARS:
        return {T: None for T in periods}
    y = -x if kind == "niveau" else x
    loc, sc, k = rf.gev_fit(y[None, :])
    out = {}
    for T in periods:
        v = float(rf.return_level(loc, sc, k, T)[0])
        out[T] = round(-v if kind == "niveau" else v, 4)
    return out


def indicators(theta: np.ndarray, years: np.ndarray, months: np.ndarray, idx: str, ind: str, ref_years: tuple, k: int, pct: float, window: int, periods) -> dict:
    ref = (years >= ref_years[0]) & (years <= ref_years[1])
    if not np.any(np.isfinite(theta[ref])) or np.nanmax(theta[ref]) - np.nanmin(theta[ref]) < 1e-9:
        return {T: None for T in periods}                      # série constante (désert, glace) : aucun indice
    s = swi_relative(theta, ref, k) if idx == "swi" else sswi(theta, months, ref, k)
    ylist = list(range(ref_years[0], ref_years[1] + 1))
    if not np.any(np.isfinite(s)):
        return {T: None for T in periods}
    ann = {"niveau": lambda: annual_level(s, years, ylist), "intensite": lambda: annual_intensity(s, years, ref, ylist, pct),
           "variation": lambda: annual_variation(s, years, ylist, window)}[ind]()
    return return_levels(ann, ind, periods)


# ───────────────────────────── susceptibilité (fonctions pures) ─────────────────────────────
def clay_class(c, thr: tuple = CLAY_THRESHOLDS) -> Optional[int]:
    v = rs._num(c)
    return None if v is None else int(sum(v >= t for t in thr))


def depth_weights(depths: dict, top: float = 0.0, bottom: float = 100.0) -> dict:
    """Poids par intégration trapézoïdale des profondeurs standard (cm) sur [top, bottom]."""
    names = sorted(depths, key=depths.get)
    ds = [depths[n] for n in names]
    w = {n: 0.0 for n in names}
    for i in range(len(ds) - 1):
        a, b = max(ds[i], top), min(ds[i + 1], bottom)
        if b > a:
            f = (b - a) / 2.0
            w[names[i]] += f
            w[names[i + 1]] += f
    s = sum(w.values())
    return {n: v / s for n, v in w.items() if v > 0}


def sg_weights(names: list, top: float = 0.0, bottom: float = 100.0) -> dict:
    """Poids par épaisseur de recouvrement des intervalles ``a-bcm`` des noms de bandes SoilGrids."""
    w = {}
    for n in names:
        m = re.search(r"(\d+)-(\d+)cm", str(n))
        if m:
            a, b = max(float(m.group(1)), top), min(float(m.group(2)), bottom)
            if b > a:
                w[n] = b - a
    s = sum(w.values())
    return {n: v / s for n, v in w.items()} if s else {}


def brgm_class(text) -> Optional[int]:
    t = str(text or "").lower().strip()
    if not t:
        return None
    if t in ("0", "1", "2", "3"):                               # code d'exposition seul
        return int(t)
    for lab, v in (("fort", 3), ("moyen", 2), ("faible", 1), ("nul", 0), ("non concern", 0)):
        if lab in t:
            return v
    return None


def _ranks(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank(method="average").to_numpy()


def calibrate(clay: np.ndarray, brgm: np.ndarray) -> dict:
    """Compare une teneur en argile aux classes BRGM (0 à 3) : corrélation de Spearman, AUC (classe ≥ 2 contre < 2), médianes par classe, et seuils
    « quantiles appariés » (les parts de points par classe de l'argile reproduisent celles du BRGM)."""
    ok = np.isfinite(clay) & np.isfinite(brgm)
    c, b = clay[ok], brgm[ok].astype(int)
    out = {"n": int(ok.sum())}
    if out["n"] < 10 or len(set(b)) < 2:
        return {**out, "erreur": "au moins 10 points avec au moins 2 classes BRGM différentes sont nécessaires"}
    rc, rb = _ranks(c), _ranks(b.astype(float))
    out["spearman"] = round(float(np.corrcoef(rc, rb)[0, 1]), 3)
    pos, neg = c[b >= 2], c[b < 2]
    if len(pos) and len(neg):
        r = _ranks(np.concatenate([pos, neg]))
        out["auc"] = round(float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))), 3)
    out["mediane_par_classe"] = {BRGM_LABELS[k]: round(float(np.median(c[b == k])), 1) for k in sorted(set(b))}
    cum = np.cumsum([np.mean(b == k) for k in (0, 1, 2)])
    out["seuils_apparies"] = [round(float(np.quantile(c, q)), 1) for q in cum]
    pred = np.array([clay_class(v) for v in c])
    out["accord_seuils_par_defaut"] = round(float(np.mean(pred == b)), 3)
    return out


# ───────────────────────────── lecture dans Earth Engine ─────────────────────────────
def _theta_image(ee, layers: tuple):
    th = {i: LAYERS[i][1] - LAYERS[i][0] for i in layers}
    tot = float(sum(th.values()))

    def f(img):
        s = None
        for i in layers:
            b = img.select(f"volumetric_soil_water_layer_{i}").multiply(th[i] / tot)
            s = b if s is None else s.add(b)
        return s.rename("s").copyProperties(img, ["system:time_start"])
    return f


def _fetch_series(ee, pts: list, layers: tuple, y0: int, y1: int):
    coll = ee.ImageCollection(ERA5_MONTHLY).filterDate(f"{y0}-01-01", f"{y1 + 1}-01-01").sort("system:time_start").map(_theta_image(ee, layers))
    times = coll.aggregate_array("system:time_start").getInfo()
    stack = coll.toBands()
    names = stack.bandNames().getInfo()
    feats = [ee.Feature(ee.Geometry.Point([lo, la]), {"k": int(k)}) for k, lo, la in pts]
    res = stack.reduceRegions(collection=ee.FeatureCollection(feats), reducer=ee.Reducer.first().forEach(names), scale=rf.SCALE_M).getInfo()
    out = {}
    for f in res.get("features", []):
        pr = f.get("properties", {})
        out[int(pr["k"])] = np.array([np.nan if pr.get(n) is None else float(pr[n]) for n in names], float)
    return times, out


def _ol_image(ee):
    img = ee.Image(OL_ASSET)
    w = depth_weights(OL_DEPTHS)
    return ee.Image.cat([img.select(n).multiply(v) for n, v in w.items()]).reduce(ee.Reducer.sum()).rename("clay_ol")


def _sg_image(ee):
    img = ee.Image(SG_ASSET)
    w = sg_weights(img.bandNames().getInfo())
    if not w:
        raise ValueError("bandes d'argile SoilGrids non reconnues")
    return ee.Image.cat([img.select(n).multiply(v / 10.0) for n, v in w.items()]).reduce(ee.Reducer.sum()).rename("clay_sg")


def _optional(ee, build):
    try:
        img = build()
        img.bandNames().getInfo()
        return img
    except Exception:                                           # noqa: BLE001
        return None


def _slope_image(ee, source: str = "glo30"):
    glo = ee.Terrain.slope(ee.ImageCollection(DEM_ASSET).select("DEM").mosaic().setDefaultProjection(ee.Projection("EPSG:4326").atScale(30))).rename("slope")
    if source != "gem15":
        return glo
    gem = ee.ImageCollection(GEM_ASSET).select("dtm").mosaic().setDefaultProjection(ee.Projection("EPSG:4326").atScale(15))
    return ee.Terrain.slope(gem).rename("slope").unmask(glo).rename("slope")        # trous et zones non couvertes : repli sur GLO-30


def _static_layers(ee, slope_src: str = "glo30"):
    """(image, jeux lus) : argile OpenLandMap, argile SoilGrids, pente (GLO-30 ou GEM-15) ; chaque jeu illisible est écarté."""
    got, ok = [], {}
    dem = lambda: _slope_image(ee, slope_src)  # noqa: E731
    for k, b in (("clay_ol", lambda: _ol_image(ee)), ("clay_sg", lambda: _sg_image(ee)), ("slope", dem)):
        img = _optional(ee, b)
        ok[k] = img is not None
        if img is not None:
            got.append(img)
    return (ee.Image.cat(got) if got else None), ok


def _meta_trees(ee, pts: list, k: float) -> dict:
    """Arbre à proximité d'après la hauteur de canopée à 1 m : 1 si un arbre d'au moins h m (h dans CANOPY_H) se trouve à moins de k × h m, sinon 0."""
    canopy = ee.ImageCollection(META_ASSET).mosaic().select([0])
    canopy = canopy.updateMask(canopy.lte(120))                  # valeurs hors plage (sans donnée : 255 en entier non signé) écartées ; unité supposée : mètres, à vérifier au diagnostic
    feats = [ee.Feature(ee.Geometry.Point([lo, la]).buffer(float(k) * h), {"k": int(i), "h": h}) for i, lo, la in pts for h in CANOPY_H]

    def per(f):
        m = canopy.gte(ee.Number(f.get("h")))
        v = m.reduceRegion(ee.Reducer.max(), f.geometry(), scale=1, maxPixels=int(1e8), tileScale=4).values().get(0)
        return ee.Feature(None, {"k": f.get("k"), "flag": v})
    res = ee.FeatureCollection(feats).map(per).getInfo()
    out = {int(i): 0.0 for i, _, _ in pts}
    for f in res.get("features", []):
        pr = f.get("properties", {})
        if pr.get("flag"):
            out[int(pr["k"])] = 1.0
    return out


def _fetch_static(ee, pts: list, layers, ok: dict, tree_r: float, tree_src: str = "worldcover", tree_k: float = 1.0, scale: float = 30) -> dict:
    out = {int(k): {} for k, _, _ in pts}
    if layers is not None:
        names = [k for k in ("clay_ol", "clay_sg", "slope") if ok.get(k)]
        feats = [ee.Feature(ee.Geometry.Point([lo, la]), {"k": int(k)}) for k, lo, la in pts]
        res = layers.select(names).reduceRegions(collection=ee.FeatureCollection(feats), reducer=ee.Reducer.first().forEach(names), scale=scale).getInfo()
        for f in res.get("features", []):
            pr = f.get("properties", {})
            out[int(pr["k"])].update({n: pr.get(n) for n in names})
    if tree_src == "meta":
        for i, v in _meta_trees(ee, pts, tree_k).items():
            out[i]["tree"] = v
        return out
    tree = ee.ImageCollection(rs.WORLDCOVER_ASSET).first().select("Map").eq(TREE_CLASS).rename("tree")
    feats = [ee.Feature(ee.Geometry.Point([lo, la]).buffer(tree_r), {"k": int(k)}) for k, lo, la in pts]
    res = tree.reduceRegions(collection=ee.FeatureCollection(feats), reducer=ee.Reducer.mean(), scale=10).getInfo()
    for f in res.get("features", []):
        pr = f.get("properties", {})
        out[int(pr["k"])]["tree"] = pr.get("mean")
    return out


def _robust(one, b: list):
    """Exécute ``one(lot)`` (renvoie un dict clé -> valeur) ; en cas d'échec, repli par morceaux de 10 puis un par un. Renvoie (résultats, {clé: erreur})."""
    try:
        return one(b), {}
    except Exception as e0:                                     # noqa: BLE001
        last = f"{type(e0).__name__}: {str(e0)[:160]}"
        if len(b) == 1:
            return {}, {b[0][0]: last}
        got: dict = {}
        for size in (10, 1):
            bad = []
            for a in range(0, len(b), size):
                sub = b[a:a + size]
                try:
                    got.update(one(sub))
                except Exception as e1:                         # noqa: BLE001
                    last = f"{type(e1).__name__}: {str(e1)[:160]}"
                    bad += sub
            b = bad
            if not b:
                break
        return got, {x[0]: last for x in b}


def estimate(df: pd.DataFrame, lat_col: str, lon_col: str, ee_project: Optional[str], ee_account, indexes: list, inds: list, periods: Optional[list] = None,
             depth: str = "deep", k: int = 3, pct: float = 20.0, window: int = 12, clay_source: str = "ol",
             clay_thr: tuple = CLAY_THRESHOLDS, tree_h: float = TREE_H_DEFAULT, tree_factor: float = 1.0, tree_share: float = TREE_MIN_SHARE,
             slope_thr: float = SLOPE_DEG_DEFAULT, on_progress: Optional[Callable[[int, int], None]] = None, chunk: int = CHUNK,
             workers: int = WORKERS, tree_src: str = "worldcover", slope_src: str = "glo30") -> tuple[pd.DataFrame, dict]:
    periods = list(periods or rf.RETURN_PERIODS)
    if tree_src not in TREE_SOURCES or slope_src not in SLOPE_SOURCES:
        raise ValueError("source d'arbres ou de pente inconnue.")
    if depth not in DEPTHS or clay_source not in CLAY_SOURCES or not indexes or not inds:
        raise ValueError("paramètre inconnu (profondeur, source d'argile, indice ou indicateur).")
    if any(i not in INDEXES for i in indexes) or any(i not in INDICATORS for i in inds):
        raise ValueError("indice ou indicateur inconnu.")
    ref = (START_YEAR, END_YEAR)                                  # période de référence = toute la série ERA5-Land utilisée
    if k not in (1, 2, 3, 4, 6, 12) or not 1 <= pct <= 50 or not 2 <= window <= 24:
        raise ValueError("échelle (mois), percentile (1 à 50) ou fenêtre (2 à 24 mois) invalide.")
    out = df.copy().reset_index(drop=True)
    lat = pd.to_numeric(out[lat_col], errors="coerce").to_numpy(float)
    lon = pd.to_numeric(out[lon_col], errors="coerce").to_numpy(float)
    valid = np.isfinite(lat) & np.isfinite(lon) & (abs(lat) <= 90) & (abs(lon) <= 180)
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    static, ok = _static_layers(ee, slope_src)
    if slope_src == "gem15" and _optional(ee, lambda: ee.ImageCollection(GEM_ASSET).select("dtm").mosaic()) is None:
        raise ValueError("GEM-15 illisible dans Earth Engine (accès au jeu projects/climate-and-sustainability/assets/gem-15_v1 ?) : choisissez GLO-30.")
    if tree_src == "meta" and _optional(ee, lambda: ee.ImageCollection(META_ASSET).mosaic().select([0])) is None:
        raise ValueError("Hauteur de canopée Meta illisible dans Earth Engine (jeu projects/sat-io/open-datasets/facebook/meta-canopy-height) : choisissez WorldCover.")
    vi = np.nonzero(valid)[0]
    cell_id, _orig = era5_cells(ee_project, ee_account, lat[vi], lon[vi])
    keys: dict = {}                                            # maille ERA5-Land -> points : la série (900 mois) est lue UNE fois par maille
    for i, c_id in zip(vi, cell_id):
        keys.setdefault(c_id, []).append(int(i))
    uniq = list(keys)
    rep_pt = {j: (float(lon[keys[c_id][0]]), float(lat[keys[c_id][0]])) for j, c_id in enumerate(uniq)}
    batches = [[(j, rep_pt[j][0], rep_pt[j][1]) for j in range(a, min(len(uniq), a + chunk))] for a in range(0, len(uniq), chunk)]
    pkeys: dict = {}                                           # coordonnées uniques -> points : couches du terrain (argile 250 m, pente, arbres) lues pour chaque point
    for i in vi:
        pkeys.setdefault((round(float(lat[i]), 5), round(float(lon[i]), 5)), []).append(int(i))
    pu = list(pkeys)
    sch = 40 if tree_src == "meta" else STATIC_CHUNK
    sbatches = [[(j, pu[j][1], pu[j][0]) for j in range(a, min(len(pu), a + sch))] for a in range(0, len(pu), sch)]
    tree_r = float(tree_h) * float(tree_factor)
    series: dict = {}
    stat: dict = {}
    failed: dict = {}
    sfailed: dict = {}
    times_ref: list = []
    done, total = 0, len(batches) + len(sbatches)

    def one_series(sub):
        t, s_ = _fetch_series(ee, sub, DEPTHS[depth], START_YEAR, END_YEAR)
        times_ref[:] = times_ref or t
        return s_

    def one_static(sub):
        return _fetch_static(ee, sub, static, ok, tree_r, tree_src, float(tree_factor), 15 if slope_src == "gem15" else 30)
    jobs = [(one_series, b, "s") for b in batches] + [(one_static, b, "t") for b in sbatches]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_robust, fn, b): (b, kind) for fn, b, kind in jobs}
        for fu in as_completed(futs):
            b, kind = futs[fu]
            try:
                got, bad_ = fu.result()
            except Exception as e:                              # noqa: BLE001
                got, bad_ = {}, {kk: f"{type(e).__name__}: {str(e)[:160]}" for kk, _, _ in b}
            (series if kind == "s" else stat).update(got)
            (failed if kind == "s" else sfailed).update(bad_)
            done += 1
            if on_progress:
                on_progress(done, total)
    dts = [datetime.fromtimestamp(t / 1000.0, tz=timezone.utc) for t in times_ref]
    years = np.array([d.year for d in dts])
    months = np.array([d.month for d in dts])
    new = {c: [None] * len(out) for c in COLS.values()}
    for ind in inds:
        for idx in indexes:
            for T in periods:
                new[col(ind, idx, T)] = [None] * len(out)
    status = ["ok"] * len(out)
    n_sea = n_const = 0
    for j, idxs in enumerate(keys.values()):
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
        res = {}
        for idx in indexes:
            for ind in inds:
                res[(ind, idx)] = indicators(theta, years, months, idx, ind, ref, k, pct, window, periods)
        if all(v is None for r in res.values() for v in r.values()):
            n_const += len(idxs)
            for i in idxs:
                status[i] = "série constante ou trop courte (désert, glace ?)"
            continue
        for (ind, idx), r in res.items():
            for T, v in r.items():
                for i in idxs:
                    new[col(ind, idx, T)][i] = v
        for i in idxs:
            new[COLS["years"]][i] = ref[1] - ref[0] + 1
    n_static_ok = 0
    for jp, idxs in enumerate(pkeys.values()):
        s_ = stat.get(jp)
        if s_ is None:
            continue
        ol, sg_ = rs._num(s_.get("clay_ol")), rs._num(s_.get("clay_sg"))
        c = {"ol": ol, "sg": sg_, "mean": None if ol is None or sg_ is None else (ol + sg_) / 2.0}[clay_source]
        cc = clay_class(c, clay_thr)
        tr, sl = rs._num(s_.get("tree")), rs._num(s_.get("slope"))
        tf = None if tr is None else tr >= tree_share
        sf = None if sl is None else sl >= slope_thr
        fill = {COLS["clay_ol"]: ol, COLS["clay_sg"]: sg_, COLS["clay"]: c, COLS["clay_cls"]: cc, COLS["tree"]: tr, COLS["tree_f"]: None if tf is None else int(tf), COLS["slope"]: sl,
                COLS["slope_f"]: None if sf is None else int(sf), COLS["aggr"]: None if tf is None and sf is None else int(bool(tf)) + int(bool(sf))}
        n_static_ok += len(idxs)
        for c_, v in fill.items():
            for i in idxs:
                new[c_][i] = v
    for i in range(len(out)):
        if not valid[i]:
            status[i] = "coordonnées invalides"
    for c_, v in new.items():
        out[c_] = v
    out[STATUS] = status
    return out, {"points": len(out), "invalides": int((~valid).sum()), "pixels_uniques": len(uniq), "points_uniques": len(pu), "terrain_echecs": len(sfailed), "echecs": len(failed), "erreur": (next(iter(failed.values())) if failed else ""), "hors_terre": n_sea, "constantes": n_const,
                 "jeux": ok, "periode_reference": ref, "indices": indexes, "indicateurs": inds, "profondeur": depth, "echelle_mois": k}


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
        n = ee.ImageCollection(ERA5_MONTHLY).filterDate("1951-01-01", "2026-01-01").size().getInfo()
        add("humidité du sol ERA5-Land mensuelle", n == 900, f"{n} mois lus de 1951 à 2025 (900 attendus)")
    except Exception as e:                                      # noqa: BLE001
        add("humidité du sol ERA5-Land mensuelle", False, f"{type(e).__name__}: {str(e)[:160]}")
    try:
        layers, ok = _static_layers(ee)
        for k_, lab in (("clay_ol", "argile OpenLandMap"), ("clay_sg", "argile SoilGrids"), ("slope", "pente Copernicus GLO-30")):
            add(f"jeu {lab}", ok.get(k_, False), "" if ok.get(k_) else "illisible : facteur écarté")
        try:
            add("bandes SoilGrids", True, ", ".join(map(str, ee.Image(SG_ASSET).bandNames().getInfo())))
        except Exception as e:                                  # noqa: BLE001
            add("bandes SoilGrids", False, f"{type(e).__name__}: {str(e)[:120]}")
        for lab, asset, mk in (("pente GEM-15 (expérimental)", GEM_ASSET, lambda: ee.ImageCollection(GEM_ASSET).select("dtm").mosaic()),
                               ("hauteur de canopée Meta (1 m)", META_ASSET, lambda: ee.ImageCollection(META_ASSET).mosaic().select([0]))):
            img = _optional(ee, mk)
            det = asset
            if img is not None and "Meta" in lab:
                try:
                    det += " ; bande : " + str(ee.ImageCollection(META_ASSET).first().bandNames().getInfo())
                except Exception:                               # noqa: BLE001
                    pass
            add(f"jeu {lab}", img is not None, det if img is not None else f"illisible ({asset}) : option indisponible")
        try:
            mp = {"Beauce": (48.2, 1.8), "Sud de Toulouse (forêt)": (43.45, 1.35), "Sahara": (25.0, 10.0)}
            fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([lo, la]), {"n": n}) for n, (la, lo) in mp.items()])
            band = ee.ImageCollection(META_ASSET).mosaic().select([0])
            vals = band.reduceRegions(fc, ee.Reducer.max(), scale=1).getInfo()
            add("valeurs de la bande Meta (hauteur attendue en m : ~0 en Beauce, 5 à 40 en forêt)", True,
                " ; ".join(f"{f['properties']['n']} : {f['properties'].get('max')}" for f in vals.get("features", [])))
        except Exception as e:                                  # noqa: BLE001
            add("valeurs de la bande Meta", False, f"{type(e).__name__}: {str(e)[:120]}")
        places = {"Beauce": (48.2, 1.8), "Sud de Toulouse (point en zone boisée)": (43.45, 1.35), "Sahara": (25.0, 10.0)}
        pts = [(i, lo, la) for i, (la, lo) in enumerate(places.values())]
        st_ = _fetch_static(ee, pts, layers, ok, 15.0)
        for i, nm in enumerate(places):
            v = st_.get(i, {})
            add(f"valeurs : {nm}", any(v.get(x) is not None for x in ("clay_ol", "clay_sg")),
                ", ".join(f"{x} {None if v.get(x) is None else round(float(v[x]), 2)}" for x in ("clay_ol", "clay_sg", "slope", "tree")))
    except Exception as e:                                      # noqa: BLE001
        add("lecture des jeux statiques", False, f"{type(e).__name__}: {str(e)[:160]}")
    return rows


# ───────────────────────────── calibrage national (une seule fois) ─────────────────────────────
def load_calibration(path: Optional[Path] = None) -> dict:
    """Table de calibrage enregistrée (``data/drought/clay_calibration.json``, sinon l'ancien ``data/clay_calibration.json``) ; dictionnaire vide si absente ou illisible."""
    for p in ([Path(path)] if path else [CALIB_FILE, CALIB_LEGACY]):
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:                                       # noqa: BLE001
            continue
    return {}


def thresholds_for(source: str, calib: Optional[dict] = None) -> tuple:
    """(seuils d'argile, origine) pour une source : table BRGM si valide (3 seuils strictement croissants), sinon repères USDA."""
    calib = load_calibration() if calib is None else calib
    try:
        thr = tuple(float(x) for x in calib["sources"][source]["seuils"])
        if len(thr) == 3 and thr[0] < thr[1] < thr[2]:
            return thr, f"calibré sur la carte BRGM ({calib.get('n', '?')} points, {calib.get('date', '?')})"
    except (KeyError, TypeError, ValueError):
        pass
    return CLAY_THRESHOLDS, "repères de texture USDA (non calibré)"


def france_sample(n: int, seed: int = 1) -> pd.DataFrame:
    """Échantillon aléatoire uniforme dans le rectangle de la France métropolitaine (environ 43 % tombent sur le territoire)."""
    rng = np.random.default_rng(seed)
    s, nth, w, e = FRANCE_BBOX
    return pd.DataFrame({"lat": rng.uniform(s, nth, n).round(5), "lon": rng.uniform(w, e, n).round(5)})


def france_random(ee_project: Optional[str], ee_account, n: int, seed: int = 1) -> tuple[pd.DataFrame, str]:
    """``n`` points aléatoires dans la France métropolitaine (polygone LSIB ∩ rectangle, tirage Earth Engine) ; si le polygone est illisible, repli sur le rectangle
    seul (environ 43 % des points tombent alors sur la France). Renvoie (points, origine du tirage)."""
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    s_, n_, w_, e_ = FRANCE_BBOX
    try:
        fr = ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017").filter(ee.Filter.eq("country_na", "France")).geometry().intersection(ee.Geometry.Rectangle([w_, s_, e_, n_]))
        feats = ee.FeatureCollection.randomPoints(fr, int(n), int(seed)).getInfo()["features"]
        if len(feats) >= 0.9 * n:
            return pd.DataFrame({"lat": [f["geometry"]["coordinates"][1] for f in feats], "lon": [f["geometry"]["coordinates"][0] for f in feats]}), "polygone France (LSIB)"
    except Exception:                                           # noqa: BLE001
        pass
    return france_sample(int(n * 2.5), seed), "rectangle (repli)"


def clay_at_points(ee_project: Optional[str], ee_account, df: pd.DataFrame, lat_col: str, lon_col: str, chunk: int = 100,
                   on_progress: Optional[Callable[[int, int], None]] = None) -> pd.DataFrame:
    """Teneurs en argile OpenLandMap et SoilGrids (0-100 cm), part d'arbres (disque de 15 m) et pente aux points, sans le calcul d'aléa."""
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    layers, ok = _static_layers(ee)
    out = df.copy().reset_index(drop=True)
    out["clay_ol"], out["clay_sg"], out["tree"], out["slope"] = np.nan, np.nan, np.nan, np.nan
    n = len(out)
    for a in range(0, n, chunk):
        pts = [(i, float(out.at[i, lon_col]), float(out.at[i, lat_col])) for i in range(a, min(n, a + chunk))]
        got = _fetch_static(ee, pts, layers, ok, 15.0)
        for i, _, _ in pts:
            v = got.get(i, {})
            for k in ("clay_ol", "clay_sg", "tree", "slope"):
                x = rs._num(v.get(k))
                if x is not None:
                    out.at[i, k] = x
        if on_progress:
            on_progress(min(n, a + chunk), n)
    return out


def build_calibration(clay_ol: np.ndarray, clay_sg: np.ndarray, brgm: np.ndarray, date: str = "") -> dict:
    """Table de calibrage par source (OpenLandMap, SoilGrids, moyenne) : statistiques de ``calibrate`` + seuils retenus (quantiles appariés si valides)."""
    ol, sg_, b = (np.asarray(x, float) for x in (clay_ol, clay_sg, brgm))
    out = {"methode": "quantiles appariés : les parts de points par classe d'argile reproduisent celles des classes BRGM (0 nulle, 1 faible, 2 moyenne, 3 forte)",
           "date": date, "n": int(np.sum(np.isfinite(b))), "sources": {}}
    for key, c in (("ol", ol), ("sg", sg_), ("mean", (ol + sg_) / 2.0)):
        st_ = calibrate(c, b)
        if "erreur" in st_:
            out["sources"][key] = {"erreur": st_["erreur"]}
            continue
        thr = st_["seuils_apparies"]
        if not (thr[0] < thr[1] < thr[2]):
            thr = list(CLAY_THRESHOLDS)
            st_["seuils_remplaces"] = "quantiles non strictement croissants : repères USDA conservés"
        out["sources"][key] = {**st_, "seuils": thr}
    return out


def era5_cells(ee_project: Optional[str], ee_account, lat, lon) -> tuple[list, str]:
    """Identifiant de maille ERA5-Land de chaque point (grille lue sur l'image ; repli sur une grille de 0,1° alignée sur 0, signalé). Renvoie (identifiants, origine)."""
    la, lo = np.asarray(lat, float), np.asarray(lon, float)
    x0, y0, origin = 0.0, 0.0, "grille 0,1° supposée alignée sur 0 (repli)"
    try:
        ch.init_ee(ee_project, ee_account)
        ee = ch._ee()
        tr = ee.ImageCollection(ERA5_MONTHLY).first().select(0).projection().getInfo()
        a, _, c, _, e, f = tr["transform"]
        if abs(abs(a) - 0.1) < 1e-6 and abs(abs(e) - 0.1) < 1e-6:
            x0, y0, origin = float(c), float(f), "grille ERA5-Land lue sur l'image"
    except Exception:                                           # noqa: BLE001
        pass
    i = np.floor((lo - x0) / 0.1 + 1e-9).astype(int)
    j = np.floor((y0 - la) / 0.1 + 1e-9).astype(int)
    return [f"{a}_{b}" for a, b in zip(i, j)], origin


def drought_by_cell(pts: pd.DataFrame, ee_project: Optional[str], ee_account, on_progress: Optional[Callable[[int, int], None]] = None,
                    cfg: Optional[dict] = None) -> tuple[pd.DataFrame, dict]:
    """Sécheresse (2 indices × 3 indicateurs × périodes de retour) calculée une seule fois par maille ERA5-Land (≈ 11 km) pour les points qui n'ont pas encore de valeurs,
    puis recopiée sur tous les points de la maille. ``pts`` : colonnes lat, lon (et cell si déjà connue). Renvoie (table complète, résumé)."""
    cfg = cfg or {"depth": "deep", "k": 3, "pct": 20.0, "window": 12}
    out = pts.copy().reset_index(drop=True)
    origin = "maille déjà connue"
    if "cell" not in out or out["cell"].isna().any():
        out["cell"], origin = era5_cells(ee_project, ee_account, out["lat"], out["lon"])
    cols = [col(ind, idx, T) for ind in INDICATORS for idx in INDEXES for T in rf.RETURN_PERIODS]
    for c in cols:
        if c not in out:
            out[c] = np.nan
    todo = out[out[cols].isna().all(axis=1)]
    reps = todo.drop_duplicates("cell")[["cell", "lat", "lon"]].reset_index(drop=True)
    if len(reps):
        res, summ = estimate(reps, "lat", "lon", ee_project, ee_account, list(INDEXES), list(INDICATORS), list(rf.RETURN_PERIODS), cfg["depth"], int(cfg["k"]),
                             float(cfg["pct"]), int(cfg["window"]), on_progress=on_progress)
        vals = res.set_index("cell")[cols]
        m = out["cell"].map(lambda c_: c_ in vals.index) & out[cols].isna().all(axis=1)
        for c in cols:
            out.loc[m, c] = out.loc[m, "cell"].map(vals[c]).astype(float)
    else:
        summ = {"echecs": 0}
    return out, {"cellules_calculees": int(len(reps)), "origine_grille": origin, "echecs": int(summ.get("echecs", 0)),
                 "points_avec_secheresse": int(out[cols].notna().any(axis=1).sum()), "points": int(len(out))}


def georisques_summary(enr: pd.DataFrame, summary: dict, col: str = "gr_argiles") -> list:
    """Lignes de diagnostic de la lecture de Géorisques : points interrogés, statuts, erreurs les plus fréquentes, valeurs lues (et leur classe), chemins retenus."""
    rows = [{"mesure": "points interrogés", "valeur": str(summary.get("interroges"))}]
    if "gr_statut" in enr.columns:
        rows.append({"mesure": "statuts", "valeur": str(enr["gr_statut"].value_counts(dropna=False).to_dict())})
    errs = sorted((summary.get("erreurs") or {}).items(), key=lambda kv: -kv[1])[:4]
    rows.append({"mesure": "erreurs les plus fréquentes", "valeur": " | ".join(f"{k} (×{v})" for k, v in errs) or "aucune"})
    vals = enr[col].value_counts(dropna=False).head(8).to_dict() if col in enr.columns else {}
    rows.append({"mesure": f"valeurs lues dans {col}", "valeur": "; ".join(f"{k!r} → classe {brgm_class(k)} (×{v})" for k, v in vals.items()) or "colonne absente"})
    rows.append({"mesure": "chemins retenus", "valeur": str(summary.get("chemins"))})
    try:
        from catmap import georisques as _gr
        rows.append({"mesure": "millésime RGA lu (couche → nb de points)", "valeur": str(_gr.RGA_STATE.get("stats") or "aucun")})
    except Exception:
        pass
    return rows
