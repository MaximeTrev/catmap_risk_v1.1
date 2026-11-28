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
BLOCK_CHOICES = (120, 240, 480, 744)
TILE_SCALE = 16                                # diagnostic : tuiles d'agrégation réduites (mémoire)
START_YEAR = 1951                              # la série ERA5-Land débute le 1950-01-01 à 01 h : 1950 est incomplète
END_YEAR = 2025
SCALE_M = 11132
STORE_FACTOR = 10                              # dixièmes de mm, entier 16 bits (max 6553 mm)
FOLDER = "catmap"
DESC = "catmap_pmax_{year}"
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


def _tasks_by_desc(ee) -> dict:
    """{description: état} de la tâche la plus récente portant cette description."""
    out = {}
    for t in ee.batch.Task.list():
        st = t.status() if callable(getattr(t, "status", None)) else {}
        d = st.get("description") or ""
        if d.startswith("catmap_pmax_"):
            if d not in out or st.get("creation_timestamp_ms", 0) >= out[d][1]:
                out[d] = (st.get("state", "?"), st.get("creation_timestamp_ms", 0), st.get("error_message", ""))
    return {d: v for d, v in out.items()}


def submit_years(ee_project: Optional[str], ee_account, years: list, block_h: int = BLOCK_H) -> list:
    """Soumet une tâche d'export par année (sauf asset déjà présent ou tâche en cours). Les tâches tournent sur les serveurs Earth Engine, application fermée."""
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    project = ee_project or ch.parse_account(ee_account).get("project_id")
    prepare_folder(ee_project, ee_account)
    proj = ee.ImageCollection(ERA5L).first().select(BAND).projection().getInfo()
    region = ee.Geometry.Rectangle([-180, -90, 180, 90], None, False)
    known = _tasks_by_desc(ee)
    rows = []
    for y in years:
        path, desc = asset_path(project, y), DESC.format(year=y)
        if _asset_exists(ee, path):
            rows.append({"année": y, "résultat": "déjà exporté", "détail": path})
            continue
        if known.get(desc, ("",))[0] in ACTIVE:
            rows.append({"année": y, "résultat": "déjà en cours", "détail": known[desc][0]})
            continue
        try:
            img = to_store(annual_max_mm(ee, y, block_h))
            task = ee.batch.Export.image.toAsset(image=img, description=desc, assetId=path, region=region, crs=proj["crs"], crsTransform=proj["transform"],
                                                 maxPixels=int(1e13), pyramidingPolicy={".default": "mean"})
            task.start()
            rows.append({"année": y, "résultat": "soumis", "détail": desc})
        except Exception as e:                                  # noqa: BLE001
            rows.append({"année": y, "résultat": "ÉCHEC", "détail": f"{type(e).__name__}: {str(e)[:200]}"})
    return rows


def status_table(ee_project: Optional[str], ee_account, years: Optional[list] = None) -> tuple[list, dict]:
    """Une ligne par année (asset présent, état de la dernière tâche) et le décompte par état."""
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
        rows.append({"année": y, "état": state, "détail": (st[2] if st and st[2] else "")[:160]})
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
