"""Pluies extrêmes par maille : maxima annuels ERA5-Land (étape 1 de la phase 2 du ruissellement).

Pour chaque année et chaque durée (1 h, 3 h, 6 h, 1 j, 7 j), maximum annuel de la pluie cumulée sur une fenêtre glissante d'un pas horaire, calculé dans
Earth Engine à partir d'ERA5-Land horaire (``ECMWF/ERA5_LAND/HOURLY``, bande ``total_precipitation_hourly``, en m, maille d'environ 11 km, terres émergées) et
exporté dans un asset par année (``projects/<projet>/assets/catmap/era5land_pmax_<année>``), en dixièmes de mm (entier 16 bits).

Calcul exact par blocs de ``BLOCK_H`` heures, sans tableau par pixel (qui dépassait la mémoire d'Earth Engine) : sommes glissantes mises à jour heure par heure
(``iterate``) avec une file des ``MAX_H`` dernières heures ; la fenêtre compte pour l'année où elle SE TERMINE (les 168 h précédentes, éventuellement de
l'année d'avant, amorcent le calcul).

Étapes suivantes (non incluses ici) : moyenne pondérée des maxima sur la zone (bassin ou fenêtre), ajustement GEV par moments L en Python, périodes de retour.
NON testé en réel depuis l'environnement de développement (réseau bloqué) : ``diagnose`` valide les bandes, les unités, le masque océan et la cohérence du calcul par blocs
sur quelques lieux avant tout export global.
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timedelta
from typing import Optional

from . import coastalhazard as ch

TileError = ch.TileError
ERA5L = "ECMWF/ERA5_LAND/HOURLY"
BAND = "total_precipitation_hourly"          # mètres d'eau par heure
DURATIONS_H = (1, 3, 6, 24, 168)
BANDS = [f"d{n}h" for n in DURATIONS_H]
MAX_H = max(DURATIONS_H)
BLOCK_H = 480                                  # heures parcourues par bloc (réglable : plus petit = tâches plus courtes, plus de blocs)
BLOCK_CHOICES = (24, 48, 120, 240, 480, 744)
TILE_SCALE = 16                                # diagnostic : tuiles d'agrégation réduites (mémoire)
START_YEAR = 1951                              # la série ERA5-Land débute le 1950-01-01 à 01 h : 1950 est incomplète
END_YEAR = 2025
SCALE_M = 11132
STORE_FACTOR = 10                              # dixièmes de mm, entier 16 bits (max 6553 mm)
FOLDER = "catmap"
DESC = "catmap_pmax_{year}"                    # description de base ; la tâche porte « _b<taille de bloc> » en suffixe
ACTIVE = ("READY", "RUNNING", "UNSUBMITTED")


def asset_folder(project: str) -> str:
    return f"projects/{project}/assets/{FOLDER}"


def asset_path(project: str, year: int) -> str:
    return f"{asset_folder(project)}/era5land_pmax_{int(year)}"


def hours_in_year(year: int) -> int:
    return (datetime(year + 1, 1, 1) - datetime(year, 1, 1)).days * 24


def block_plan(year: int, block_h: int = BLOCK_H) -> list:
    """[(début du bloc, nombre d'heures de départ de fenêtre)] : chaque heure de l'année est un départ de fenêtre une seule fois."""
    n = hours_in_year(year)
    t0 = datetime(year, 1, 1)
    return [(t0 + timedelta(hours=off), min(block_h, n - off)) for off in range(0, n, block_h)]


def _block_max(ee, t0: datetime, steps: int) -> dict:
    """Maximum, sur les ``steps`` heures du bloc, de la pluie cumulée (m) sur chaque durée, fenêtre identifiée par son heure de FIN : {durée: image}.

    Sans tableau par pixel (mémoire) : on parcourt les heures du bloc en tenant à jour une file des ``MAX_H`` dernières heures et une somme glissante par durée
    (somme += heure entrante − heure sortante) ; les ``MAX_H`` heures précédant le bloc amorcent la file, donc toutes les fenêtres sont complètes."""
    fmt = "%Y-%m-%dT%H:%M:%S"
    base = ee.ImageCollection(ERA5L).select(BAND).sort("system:time_start")
    prev = base.filterDate((t0 - timedelta(hours=MAX_H)).strftime(fmt), t0.strftime(fmt)).toList(MAX_H)
    main = base.filterDate(t0.strftime(fmt), (t0 + timedelta(hours=steps)).strftime(fmt))
    init = {"dq": prev}
    for n in DURATIONS_H:
        s0 = ee.ImageCollection.fromImages(prev.slice(MAX_H - n)).sum()
        init[f"s{n}"] = s0
        init[f"m{n}"] = s0.multiply(0.0)

    def step(img, state):
        state = ee.Dictionary(state)
        x = ee.Image(img)
        dq = ee.List(state.get("dq"))
        new = {"dq": dq.slice(1).add(x)}
        for n in DURATIONS_H:
            s = ee.Image(state.get(f"s{n}")).add(x).subtract(ee.Image(dq.get(MAX_H - n)))
            new[f"s{n}"] = s
            new[f"m{n}"] = ee.Image(state.get(f"m{n}")).max(s)
        return ee.Dictionary(new)
    final = ee.Dictionary(main.iterate(step, ee.Dictionary(init)))
    return {n: ee.Image(final.get(f"m{n}")) for n in DURATIONS_H}


def annual_max_mm(ee, year: int, block_h: int = BLOCK_H):
    """Image à 5 bandes (``d1h`` … ``d168h``) : maximum annuel de pluie cumulée, en mm."""
    per = {n: [] for n in DURATIONS_H}
    for t0, starts in block_plan(year, block_h):
        for n, im in _block_max(ee, t0, starts).items():
            per[n].append(im)
    bands = [ee.ImageCollection.fromImages(per[n]).max().multiply(1000.0).rename(f"d{n}h") for n in DURATIONS_H]
    return ee.Image.cat(bands)


def to_store(img):
    """Image stockée : dixièmes de mm, entier 16 bits (les pixels masqués le restent)."""
    return img.multiply(STORE_FACTOR).round().toUint16()


def from_store(x: Optional[float]) -> Optional[float]:
    return None if x is None else float(x) / STORE_FACTOR


# ───────────────────────────── export et suivi des tâches ─────────────────────────────
def prepare_folder(ee_project: Optional[str], ee_account) -> str:
    """Crée le dossier d'assets s'il n'existe pas ; renvoie son chemin."""
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    project = ee_project or ch.parse_account(ee_account).get("project_id")
    path = asset_folder(project)
    try:
        ee.data.getAsset(path)
        return path
    except Exception:                                           # noqa: BLE001
        pass
    try:
        if hasattr(ee.data, "createFolder"):
            ee.data.createFolder(path)
        else:
            ee.data.createAsset({"type": "FOLDER"}, path)
    except Exception as e:                                      # noqa: BLE001
        raise TileError(f"création du dossier {path} impossible ({type(e).__name__}: {str(e)[:200]}). Soit la racine des assets du projet n'existe pas encore, soit le compte "
                        "de service n'a pas le droit d'y créer un dossier : créez le dossier « " + FOLDER + " » depuis l'éditeur de code Earth Engine (onglet Assets), "
                        "puis relancez.") from e
    return path


def _asset_exists(ee, path: str) -> bool:
    try:
        ee.data.getAsset(path)
        return True
    except Exception:                                           # noqa: BLE001
        return False


_DESC_RE = re.compile(r"^catmap_pmax_(\d{4})(?:_b(\d+))?$")


def _tasks_by_desc(ee) -> dict:
    """{description de base (année) : (état, date de création, message d'erreur, taille de bloc ou None, identifiant)} de la tâche la plus récente de l'année."""
    out = {}
    for t in ee.batch.Task.list():
        st = t.status() if callable(getattr(t, "status", None)) else {}
        mt = _DESC_RE.match(st.get("description") or "")
        if not mt:
            continue
        key = DESC.format(year=int(mt.group(1)))
        ts = st.get("creation_timestamp_ms", 0)
        if key not in out or ts >= out[key][1]:
            out[key] = (st.get("state", "?"), ts, st.get("error_message", ""), int(mt.group(2)) if mt.group(2) else None, st.get("id") or getattr(t, "id", None))
    return out


def _cancel(ee, task_id) -> bool:
    try:
        ee.data.cancelTask(task_id)
        return True
    except Exception:                                           # noqa: BLE001
        return False


def cancel_active(ee_project: Optional[str], ee_account) -> int:
    """Annule toutes les tâches CatMap en attente ou en cours ; renvoie leur nombre."""
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    return sum(1 for v in _tasks_by_desc(ee).values() if v[0] in ACTIVE and v[4] and _cancel(ee, v[4]))


def submit_years(ee_project: Optional[str], ee_account, years: list, block_h: int = BLOCK_H) -> list:
    """Soumet une tâche d'export par année (sauf asset déjà présent ou tâche déjà active avec la même taille de bloc). Une tâche active d'une autre taille de bloc
    (ou d'une ancienne version) est annulée puis remplacée. Les tâches tournent sur les serveurs Earth Engine, application fermée."""
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    project = ee_project or ch.parse_account(ee_account).get("project_id")
    prepare_folder(ee_project, ee_account)
    proj = ee.ImageCollection(ERA5L).first().select(BAND).projection().getInfo()
    region = ee.Geometry.Rectangle([-180, -90, 180, 90], None, False)
    known = _tasks_by_desc(ee)
    rows = []
    for y in years:
        path, base = asset_path(project, y), DESC.format(year=y)
        desc = f"{base}_b{int(block_h)}"
        if _asset_exists(ee, path):
            rows.append({"année": y, "résultat": "déjà exporté", "détail": path})
            continue
        prev = known.get(base)
        replaced = ""
        if prev and prev[0] in ACTIVE:
            if prev[3] == int(block_h):
                rows.append({"année": y, "résultat": "déjà en cours", "détail": f"{prev[0]}, bloc {prev[3]} h"})
                continue
            if prev[4] and _cancel(ee, prev[4]):
                replaced = f" (remplace une tâche de bloc {prev[3] if prev[3] else 'inconnu'})"
            else:
                rows.append({"année": y, "résultat": "ÉCHEC", "détail": "tâche active d'un autre bloc non annulable ; annulez-la dans l'onglet Tasks"})
                continue
        try:
            img = to_store(annual_max_mm(ee, y, block_h))
            task = ee.batch.Export.image.toAsset(image=img, description=desc, assetId=path, region=region, crs=proj["crs"], crsTransform=proj["transform"],
                                                 maxPixels=int(1e13), pyramidingPolicy={".default": "mean"})
            task.start()
            rows.append({"année": y, "résultat": "soumis", "détail": desc + replaced})
        except Exception as e:                                  # noqa: BLE001
            rows.append({"année": y, "résultat": "ÉCHEC", "détail": f"{type(e).__name__}: {str(e)[:200]}"})
    return rows


def status_table(ee_project: Optional[str], ee_account, years: Optional[list] = None) -> tuple[list, dict]:
    """Une ligne par année (asset présent, état de la dernière tâche, taille de bloc de cette tâche) et le décompte par état."""
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    project = ee_project or ch.parse_account(ee_account).get("project_id")
    years = years or list(range(START_YEAR, END_YEAR + 1))
    tasks = _tasks_by_desc(ee)
    rows, count = [], {}
    for y in years:
        st = tasks.get(DESC.format(year=y))
        ok = _asset_exists(ee, asset_path(project, y))
        state = "terminé" if ok else {"COMPLETED": "terminé (asset introuvable)", "FAILED": "ÉCHEC", "READY": "en attente", "RUNNING": "en cours",
                                      "CANCELLED": "annulé", "CANCEL_REQUESTED": "annulation"}.get(st[0] if st else "", "non lancé")
        block = ""
        if st and not ok:
            block = f"bloc {st[3]} h" if st[3] else "bloc inconnu (ancienne version)"
        err = (st[2] if st and st[2] else "")
        rows.append({"année": y, "état": state, "bloc": block, "détail": err[:160]})
        count[state] = count.get(state, 0) + 1
    return rows, count


def failed_years(rows: list) -> list:
    return [r["année"] for r in rows if r["état"] in ("ÉCHEC", "annulé", "terminé (asset introuvable)")]


# ───────────────────────────── diagnostic ─────────────────────────────
PLACES = {"Biot (Alpes-Maritimes)": (7.10, 43.62), "Chamonix": (6.87, 45.92), "Paris": (2.35, 48.85), "Delta du Gange": (90.4, 22.3),
          "La Réunion": (55.5, -21.1), "Atlantique (mer)": (-30.0, 40.0)}


def diagnose(ee_project: Optional[str], ee_account, year: int = 2020, block_h: int = BLOCK_H) -> list[dict]:
    """Contrôle sur une année et quelques lieux : jeu de données, unités, masque océan, cohérence blocs / maximum horaire direct, monotonie des durées, temps."""
    rows = []
    try:
        ch.init_ee(ee_project, ee_account)
        rows.append({"étape": "authentification", "résultat": "OK", "détail": "Earth Engine initialisé"})
    except TileError as e:
        return [{"étape": "authentification", "résultat": "ÉCHEC", "détail": str(e)}]
    ee = ch._ee()
    try:
        first = ee.ImageCollection(ERA5L).first()
        bands = first.bandNames().getInfo()
        rows.append({"étape": "ERA5-Land horaire", "résultat": "OK" if BAND in bands else "ÉCHEC",
                     "détail": f"{ERA5L} : bande {BAND} {'présente' if BAND in bands else 'ABSENTE'} ({len(bands)} bandes)"})
        n_img = ee.ImageCollection(ERA5L).filterDate(f"{year}-01-01", f"{year + 1}-01-01").size().getInfo()
        rows.append({"étape": f"Images horaires {year}", "résultat": "OK" if n_img == hours_in_year(year) else "À CONTRÔLER",
                     "détail": f"{n_img} images pour {hours_in_year(year)} heures attendues"})
        plan = block_plan(year, block_h)
        rows.append({"étape": "Plan de blocs", "résultat": "OK" if sum(s for _, s in plan) == hours_in_year(year) else "ÉCHEC",
                     "détail": f"{len(plan)} blocs de {block_h} h, amorçage {MAX_H} h"})
        t_start = time.time()
        img = annual_max_mm(ee, year, block_h)
        ref = ee.ImageCollection(ERA5L).filterDate(f"{year}-01-01", f"{year + 1}-01-01").select(BAND).max().multiply(1000.0).rename("ref1h")
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point(list(c)), {"nom": n}) for n, c in PLACES.items()])
        res = img.addBands(ref).reduceRegions(collection=fc, reducer=ee.Reducer.first(), scale=SCALE_M, tileScale=TILE_SCALE).getInfo()
        dt = time.time() - t_start
        rows.append({"étape": "Calcul par blocs (6 lieux)", "résultat": "OK", "détail": f"{dt:.0f} s pour une année et 6 points (le calcul global est une tâche d'export)"})
        for f in res.get("features", []):
            p = f["properties"]
            name = p["nom"]
            vals = [p.get(b) for b in BANDS]
            if any(v is None for v in vals):
                sea = "mer" in name
                rows.append({"étape": name, "résultat": "OK" if sea else "À CONTRÔLER",
                             "détail": "masqué (aucune valeur)" + (" : attendu en mer" if sea else " : inattendu sur terre")})
                continue
            mono = all(vals[i] <= vals[i + 1] + 1e-6 for i in range(len(vals) - 1))
            same = abs(vals[0] - (p.get("ref1h") or 0.0)) < 1e-3 * max(1.0, vals[0])
            ok = mono and same
            rows.append({"étape": name, "résultat": "OK" if ok else "À CONTRÔLER",
                         "détail": " ; ".join(f"{b} {v:.1f} mm" for b, v in zip(BANDS, vals)) + f" ; maximum horaire direct {p.get('ref1h'):.1f} mm"
                         + ("" if mono else " ; durées NON croissantes") + ("" if same else " ; 1 h ≠ maximum horaire direct")})
    except TileError as e:
        rows.append({"étape": "lecture", "résultat": "ÉCHEC", "détail": str(e)})
    except Exception as e:                                      # noqa: BLE001
        hint = " Réduisez la taille de bloc et relancez." if "memory" in str(e).lower() else ""
        rows.append({"étape": "lecture", "résultat": "ÉCHEC", "détail": f"{type(e).__name__}: {str(e)[:260]}.{hint}"})
    return rows


# ───────────────────────────── étape 2 : loi GEV et périodes de retour (Python pur, testable sans Earth Engine) ─────────────────────────────
import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

import numpy as np
import pandas as pd

RETURN_PERIODS = (2, 5, 10, 20, 50, 100)
K_BOUNDS = (-0.5, 0.5)                         # bornes larges du paramètre de forme (convention de Hosking : k < 0 = queue lourde) ; valeur CatMap à valider
MIN_YEARS = 30
RISK = "pluie"
_GAMMA = np.frompyfunc(math.gamma, 1, 1)
EULER = 0.5772156649015329
CHUNK_BASIN = 100
CHUNK_WINDOW = 40
WORKERS = 4


def col_rp(n: int, T: int) -> str:
    return f"{RISK}_d{n}h_RP{T}_mm"


def col_param(n: int, p: str) -> str:
    return f"{RISK}_d{n}h_gev_{p}"


COL_YEARS, COL_ZONE, COL_ZONE_KM2, COL_STATUS = f"{RISK}_nb_annees", f"{RISK}_zone_id", f"{RISK}_zone_km2", f"{RISK}_statut"


def lmoments(x: np.ndarray) -> tuple:
    """Moments L l1, l2 et rapport t3 de chaque ligne de ``x`` (m lignes × n maxima annuels), par moments pondérés non biaisés (Hosking, 1990)."""
    x = np.sort(np.asarray(x, float), axis=1)
    n = x.shape[1]
    j = np.arange(1, n + 1, dtype=float)
    b0 = x.mean(axis=1)
    b1 = (x * ((j - 1) / (n - 1))).sum(axis=1) / n
    b2 = (x * ((j - 1) * (j - 2) / ((n - 1) * (n - 2)))).sum(axis=1) / n
    l1, l2 = b0, 2 * b1 - b0
    l3 = 6 * b2 - 6 * b1 + b0
    with np.errstate(divide="ignore", invalid="ignore"):
        t3 = np.where(l2 > 1e-12, l3 / l2, 0.0)
    return l1, l2, t3


def gev_fit(x: np.ndarray, k_bounds: tuple = K_BOUNDS) -> tuple:
    """Paramètres GEV (position, échelle, forme k) par moments L (Hosking, Wallis et Wood, 1985), convention x(F) = ξ + α/k · (1 − (−ln F)^k). Série constante
    (ex. zone sans pluie) : échelle nulle, position = valeur. Le paramètre de forme est borné à ``k_bounds`` (échelle et position recalculées)."""
    l1, l2, t3 = lmoments(x)
    t3 = np.clip(t3, -0.99, 0.99)
    c = 2.0 / (3.0 + t3) - math.log(2) / math.log(3)
    k = np.clip(7.8590 * c + 2.9554 * c ** 2, *k_bounds)
    small = np.abs(k) < 1e-6
    ks = np.where(small, 1.0, k)
    g = _GAMMA(1.0 + ks).astype(float)
    alpha = np.where(small, l2 / math.log(2), l2 * ks / ((1 - 2.0 ** (-ks)) * g))
    loc = np.where(small, l1 - EULER * alpha, l1 + alpha * (g - 1.0) / ks)
    flat = l2 <= 1e-12
    alpha = np.where(flat, 0.0, alpha)
    loc = np.where(flat, l1, loc)
    return loc, alpha, np.where(flat, 0.0, k)


def return_level(loc, scale, k, T: float):
    """Niveau de retour de période T (années) : x = ξ + α/k · (1 − (−ln(1 − 1/T))^k) ; Gumbel si k ≈ 0."""
    y = -math.log(1.0 - 1.0 / float(T))
    loc, scale, k = np.asarray(loc, float), np.asarray(scale, float), np.asarray(k, float)
    small = np.abs(k) < 1e-6
    ks = np.where(small, 1.0, k)
    return np.where(small, loc - scale * math.log(y), loc + scale / ks * (1.0 - y ** ks))


def fit_table(maxima: np.ndarray, periods=RETURN_PERIODS) -> dict:
    """``maxima`` : (m zones, 5 durées, n années) en mm. Renvoie {nom de colonne: vecteur de m valeurs}. Les niveaux de retour sont rendus non décroissants avec la
    durée (une pluie sur 3 h ne peut être inférieure à la pluie sur 1 h)."""
    m = maxima.shape[0]
    out, levels = {}, {T: [] for T in periods}
    for d, n in enumerate(DURATIONS_H):
        loc, sc, k = gev_fit(maxima[:, d, :])
        for p, v in (("position", loc), ("echelle", sc), ("forme", k)):
            out[col_param(n, p)] = v
        for T in periods:
            levels[T].append(np.maximum(return_level(loc, sc, k, T), 0.0))
    for T in periods:
        acc = np.maximum.accumulate(np.vstack(levels[T]), axis=0)
        for d, n in enumerate(DURATIONS_H):
            out[col_rp(n, T)] = acc[d]
    return out


# ───────────────────────────── lecture dans Earth Engine ─────────────────────────────
_ZONE_CACHE: dict = {}


def available_years(ee, project: str) -> list:
    """Années dont l'asset d'export existe dans le dossier du projet."""
    years, token = [], None
    while True:
        params = {"parent": asset_folder(project), "pageSize": 1000}
        if token:
            params["pageToken"] = token
        res = ee.data.listAssets(params)
        for a in res.get("assets", []):
            mt = re.search(r"era5land_pmax_(\d{4})$", a.get("id") or a.get("name") or "")
            if mt:
                years.append(int(mt.group(1)))
        token = res.get("nextPageToken")
        if not token:
            return sorted(set(years))


def maxima_image(ee, project: str, years: list):
    """Image à ``5 × len(years)`` bandes ``d<durée>h_<année>`` (dixièmes de mm)."""
    return ee.Image.cat([ee.Image(asset_path(project, y)).select(BANDS, [f"{b}_{y}" for b in BANDS]) for y in years])


def _to_matrix(props: dict, years: list) -> Optional[np.ndarray]:
    """(5, n années) en mm à partir des propriétés d'une zone ; ``None`` si la zone n'a aucune valeur (mer)."""
    mat = np.full((len(BANDS), len(years)), np.nan)
    for d, b in enumerate(BANDS):
        for i, y in enumerate(years):
            v = props.get(f"{b}_{y}")
            if v is not None:
                mat[d, i] = float(v) / STORE_FACTOR
    return None if np.isnan(mat).any() else mat


def _process_batch(ee, img, basins, zone: dict, pts: list, years: list) -> dict:
    """{clé du point: (matrice 5 × années ou None, identifiant de zone, surface km²)}. Zone = disque (moyenne pondérée des mailles) ou bassin HydroBASINS."""
    from . import runoff as rs
    mean = ee.Reducer.mean()
    out: dict = {}
    if zone["kind"] == "window":
        feats = [ee.Feature(ee.Geometry.Point([lo, la]).buffer(zone["radius_km"] * 1000.0), {"k": int(k)}) for k, lo, la in pts]
        res = img.reduceRegions(collection=ee.FeatureCollection(feats), reducer=mean, scale=SCALE_M, tileScale=4).getInfo()
        area = math.pi * zone["radius_km"] ** 2
        got = {int(f["properties"]["k"]): f["properties"] for f in res.get("features", [])}
        for k, _, _ in pts:
            out[int(k)] = (_to_matrix(got.get(int(k), {}), years), int(k), area)
        return out
    ids = rs._basin_ids(ee, basins, pts)
    ckey = (zone["level"], tuple(years))
    todo = sorted({h for h, _ in ids.values() if h >= 0 and (ckey, h) not in _ZONE_CACHE})
    if todo:
        fc = basins.filter(ee.Filter.inList("HYBAS_ID", todo))
        res = img.reduceRegions(collection=fc, reducer=mean, scale=SCALE_M, tileScale=8).getInfo()
        for f in res.get("features", []):
            pr = f["properties"]
            _ZONE_CACHE[(ckey, int(pr["HYBAS_ID"]))] = _to_matrix(pr, years)
        for h in todo:
            _ZONE_CACHE.setdefault((ckey, h), None)
    for k, _, _ in pts:
        h, km2 = ids.get(int(k), (-1, 0.0))
        out[int(k)] = (_ZONE_CACHE.get((ckey, h)) if h >= 0 else None, h, km2)
    return out


def estimate(df: pd.DataFrame, lat_col: str, lon_col: str, zone: Optional[dict] = None, ee_project: Optional[str] = None, ee_account=None,
             periods=RETURN_PERIODS, on_progress: Optional[Callable[[int, int], None]] = None, chunk: Optional[int] = None,
             workers: int = WORKERS) -> tuple[pd.DataFrame, dict]:
    """Pluies de période de retour par point : maxima annuels moyennés sur la zone (disque ou bassin HydroBASINS), puis GEV par moments L pour chaque durée."""
    zone = zone or {"kind": "basin", "level": 11}
    if zone.get("kind") == "basin":
        if int(zone.get("level", 0)) not in range(1, 13):
            raise ValueError("niveau de bassin invalide (1 à 12).")
    elif zone.get("kind") == "window":
        if not 0 < float(zone.get("radius_km", 0)) <= 20:
            raise ValueError("rayon de fenêtre locale invalide (0 à 20 km).")
    else:
        raise ValueError("zone inconnue : 'basin' ou 'window' attendu.")
    periods = tuple(int(t) for t in periods)
    if not periods or min(periods) <= 1:
        raise ValueError("périodes de retour invalides (supérieures à 1 an).")
    from . import runoff as rs
    out = df.copy().reset_index(drop=True)
    lat = pd.to_numeric(out[lat_col], errors="coerce").to_numpy(float)
    lon = pd.to_numeric(out[lon_col], errors="coerce").to_numpy(float)
    valid = np.isfinite(lat) & np.isfinite(lon) & (abs(lat) <= 90) & (abs(lon) <= 180)
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    project = ee_project or ch.parse_account(ee_account).get("project_id")
    years = available_years(ee, project)
    if len(years) < MIN_YEARS:
        raise TileError(f"seulement {len(years)} année(s) exportée(s) dans {asset_folder(project)} (minimum {MIN_YEARS}) : terminez l'export (« Suivre l'avancement »).")
    img = maxima_image(ee, project, years)
    basins = ee.FeatureCollection(rs.BASINS_ASSET.format(level=int(zone["level"]))) if zone["kind"] == "basin" else None
    size = chunk or (CHUNK_BASIN if zone["kind"] == "basin" else CHUNK_WINDOW)
    keys: dict = {}
    for i in np.nonzero(valid)[0]:
        keys.setdefault((round(float(lat[i]), 4), round(float(lon[i]), 4)), []).append(int(i))
    uniq = list(keys)
    batches = [[(j, uniq[j][1], uniq[j][0]) for j in range(a, min(len(uniq), a + size))] for a in range(0, len(uniq), size)]
    results: dict = {}
    failed: dict = {}
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_process_batch, ee, img, basins, zone, b, years): b for b in batches}
        for fu in as_completed(futs):
            b = futs[fu]
            try:
                results.update(fu.result())
            except Exception as e:                              # noqa: BLE001
                for k, _, _ in b:
                    failed[k] = f"{type(e).__name__}: {str(e)[:160]}"
            done += 1
            if on_progress:
                on_progress(done, len(batches))
    n = len(out)
    status = ["ok"] * n
    rows, mats = [], []
    n_sea = 0
    for j, (key, idxs) in enumerate(keys.items()):
        if j in failed:
            for i in idxs:
                status[i] = "échec Earth Engine : " + failed[j]
            continue
        mat, zid, zkm2 = results.get(j, (None, -1, 0.0))
        if mat is None:
            n_sea += len(idxs)
            for i in idxs:
                status[i] = "hors terre ou hors couverture ERA5-Land (mer)"
            continue
        rows.append((idxs, zid, zkm2))
        mats.append(mat)
    cols: dict = {}
    if mats:
        fit = fit_table(np.stack(mats), periods)
        names = list(fit)
        for name in names:
            cols[name] = [None] * n
        cols[COL_ZONE], cols[COL_ZONE_KM2], cols[COL_YEARS] = [None] * n, [None] * n, [None] * n
        for r, (idxs, zid, zkm2) in enumerate(rows):
            for i in idxs:
                for name in names:
                    cols[name][i] = float(fit[name][r])
                cols[COL_ZONE][i], cols[COL_ZONE_KM2][i], cols[COL_YEARS][i] = zid, round(float(zkm2), 2), len(years)
    else:
        for name in [col_rp(d, T) for T in periods for d in DURATIONS_H] + [COL_ZONE, COL_ZONE_KM2, COL_YEARS]:
            cols[name] = [None] * n
    for i in range(n):
        if not valid[i]:
            status[i] = "coordonnées invalides"
    for c, v in cols.items():
        out[c] = v
    out[COL_STATUS] = status
    summary = {"points": n, "invalides": int((~valid).sum()), "pixels_uniques": len(uniq), "lots": len(batches), "echecs": len(failed), "hors_terre": n_sea,
               "annees": len(years), "periodes": list(periods), "zone": dict(zone), "zones": len({(r[1]) for r in rows})}
    return out, summary
