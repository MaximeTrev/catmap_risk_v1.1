"""Pluies extrêmes par maille : maxima annuels ERA5-Land (étape 1 de la phase 2 du ruissellement).

Pour chaque année et chaque durée (1 h, 3 h, 6 h, 1 j, 7 j), maximum annuel de la pluie cumulée sur une fenêtre glissante d'un pas horaire, calculé dans
Earth Engine à partir d'ERA5-Land horaire (``ECMWF/ERA5_LAND/HOURLY``, bande ``total_precipitation_hourly``, en m, maille d'environ 11 km, terres émergées) et
exporté dans un asset par année (``projects/<projet>/assets/catmap/era5land_pmax_<année>``), en dixièmes de mm (entier 16 bits).

Calcul en flux (voir ``_block_max``) : cumuls horaires du jour et de la veille, fenêtres de 1, 3, 6 et 24 h à départ horaire (exact) ; 7 jours à pas journalier
(jeu journalier ERA5-Land). La fenêtre compte pour l'année où elle SE TERMINE.

Export : une tâche par bloc (asset « partie » ``era5land_pmax_<année>_b<bloc>_p<k>``) car un graphe d'année entière dépasse la mémoire d'Earth Engine, puis une tâche
d'assemblage par année (maximum des parties) vers l'asset annuel.

Le module contient aussi l'ajustement GEV par moments L et les niveaux de retour par maille (``estimate``, colonnes ``pluie_d{n}h_RP{T}_mm``) ; la colonne 24 h alimente
l'aléa « pluie » de l'Analyse globale (``globalrisk.HAZARDS["pluie"]``) et le changement climatique (``climate.future_frame``).
NON testé en réel depuis l'environnement de développement (réseau bloqué) : ``diagnose`` valide les bandes, les unités, le masque océan et la cohérence du calcul par blocs
sur quelques lieux avant tout export global.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Callable, Optional

from . import coastalhazard as ch

TileError = ch.TileError
ERA5L = "ECMWF/ERA5_LAND/HOURLY"
BAND = "total_precipitation_hourly"          # mètres d'eau par heure
DURATIONS_H = (1, 3, 6, 24, 168)
SHORT_H = (1, 3, 6, 24)                        # durées calculées à pas horaire ; 168 h (7 jours) à pas journalier
DAILY = "ECMWF/ERA5_LAND/DAILY_AGGR"
DAILY_BAND = "total_precipitation_sum"      # m ; à valider par le diagnostic
BANDS = [f"d{n}h" for n in DURATIONS_H]
MAX_H = max(DURATIONS_H)
BLOCK_H = 120                                  # heures par bloc = par tâche d'export (multiple de 24) ; 120 h = 74 tâches par an (2208 h a dépassé la mémoire)
BLOCK_CHOICES = (120, 240, 480, 744, 2208)
TILE_SCALE = 16                                # diagnostic : tuiles d'agrégation réduites (mémoire)
START_YEAR = 1951                              # la série ERA5-Land débute le 1950-01-01 à 01 h : 1950 est incomplète
END_YEAR = 2025
SCALE_M = 11132
STORE_FACTOR = 10                              # dixièmes de mm, entier 16 bits (max 6553 mm)
FOLDER = "catmap"
DESC = "catmap_pmax_{year}"                    # description de base ; la tâche porte « _b<taille de bloc> » en suffixe
ACTIVE = ("READY", "RUNNING", "UNSUBMITTED")
QUEUE_LIMIT = 3000                             # tâches en file par utilisateur (limite Earth Engine) ; on en laisse une marge
QUEUE_MARGIN = 100


def asset_folder(project: str) -> str:
    return f"projects/{project}/assets/{FOLDER}"


def asset_path(project: str, year: int) -> str:
    return f"{asset_folder(project)}/era5land_pmax_{int(year)}"


def hours_in_year(year: int) -> int:
    return (datetime(year + 1, 1, 1) - datetime(year, 1, 1)).days * 24


def block_plan(year: int, block_h: int = BLOCK_H) -> list:
    """[(début du bloc, nombre d'heures de départ de fenêtre)] : chaque heure de l'année est un départ de fenêtre une seule fois."""
    if block_h % 24:
        raise ValueError("la taille de bloc doit être un multiple de 24 h.")
    n = hours_in_year(year)
    t0 = datetime(year, 1, 1)
    return [(t0 + timedelta(hours=off), min(block_h, n - off)) for off in range(0, n, block_h)]


def _block_max(ee, t0: datetime, steps: int) -> dict:
    """Maximum, sur les ``steps`` heures du bloc (multiple de 24), de la pluie cumulée (m) sur chaque durée, fenêtre identifiée par son heure de FIN : {durée: image}.

    Calcul « en flux », sans état qui s'accumule (les versions par ``iterate`` puis par tableau dépassaient la mémoire d'Earth Engine) : une fonction par jour calcule les
    cumuls horaires du jour et de la veille (P[h] = somme des heures 0 à h) ; toute fenêtre de n ≤ 24 h se termine dans le jour et vaut P[h] − P[h−n] (ou
    P[h] + total de la veille − P_veille[h−n+24] si elle chevauche minuit). Le maximum des jours est ensuite pris par une réduction de collection (streaming).
    7 jours : somme de 7 jours consécutifs du jeu journalier ERA5-Land, fenêtres alignées sur le jour (le départ horaire n'est pas exploré : maximum légèrement
    inférieur ou égal à celui des fenêtres de départ horaire)."""
    if steps % 24:
        raise ValueError("le nombre d'heures d'un bloc doit être un multiple de 24.")
    nd = steps // 24
    start = ee.Date(t0.strftime("%Y-%m-%dT%H:%M:%S"))
    base = ee.ImageCollection(ERA5L).select(BAND)
    daily = ee.ImageCollection(DAILY).select(DAILY_BAND)

    def hour(day, h):
        return ee.Image(base.filterDate(day.advance(h, "hour"), day.advance(h + 1, "hour")).first())

    def cumul(day):
        out, acc = [], None
        for h in range(24):
            x = hour(day, h)
            acc = x if acc is None else acc.add(x)
            out.append(acc)
        return out

    def per_day(i):
        day = start.advance(ee.Number(i), "day")
        pc, pp = cumul(day), cumul(day.advance(-1, "day"))
        bands = []
        for n in SHORT_H:
            best = None
            for h in range(24):
                if n <= h + 1:
                    cand = pc[h] if h - n < 0 else pc[h].subtract(pc[h - n])
                else:
                    cand = pc[h].add(pp[23]).subtract(pp[h - n + 24])
                best = cand if best is None else best.max(cand)
            bands.append(best.rename(f"d{n}h"))
        return ee.Image.cat(bands)

    def week(i):
        d = start.advance(ee.Number(i), "day")
        return daily.filterDate(d.advance(-6, "day"), d.advance(1, "day")).sum().rename("d168h")

    idx = ee.List.sequence(0, nd - 1)
    short = ee.ImageCollection.fromImages(idx.map(per_day)).max()
    long_ = ee.ImageCollection.fromImages(idx.map(week)).max()
    allb = short.addBands(long_)
    return {n: allb.select(f"d{n}h") for n in DURATIONS_H}


def annual_max_mm(ee, year: int, block_h: int = BLOCK_H):
    """Image à 5 bandes (``d1h`` … ``d168h``) : maximum annuel de pluie cumulée, en mm, calculé en UN seul graphe (utile pour de petites zones ; l'export global passe
    par ``part_max_mm`` : une tâche par bloc, car un graphe d'année entière dépasse la mémoire d'Earth Engine)."""
    per = {n: [] for n in DURATIONS_H}
    for t0, steps in block_plan(year, block_h):
        for n, im in _block_max(ee, t0, steps).items():
            per[n].append(im)
    return ee.Image.cat([ee.ImageCollection.fromImages(per[n]).max().multiply(1000.0).rename(f"d{n}h") for n in DURATIONS_H])


def part_max_mm(ee, t0: datetime, steps: int):
    """Image à 5 bandes (mm) : maximum, sur UN bloc de ``steps`` heures (fin de fenêtre dans le bloc), de la pluie cumulée sur chaque durée."""
    res = _block_max(ee, t0, steps)
    return ee.Image.cat([res[n].multiply(1000.0).rename(f"d{n}h") for n in DURATIONS_H])


def to_store(img):
    """Image stockée : dixièmes de mm, entier 16 bits (les pixels masqués le restent)."""
    return img.multiply(STORE_FACTOR).round().toUint16()


def from_store(x: Optional[float]) -> Optional[float]:
    return None if x is None else float(x) / STORE_FACTOR


def part_name(year: int, k: int, block_h: int) -> str:
    return f"era5land_pmax_{int(year)}_b{int(block_h)}_p{int(k):03d}"


def part_path(project: str, year: int, k: int, block_h: int) -> str:
    return f"{asset_folder(project)}/{part_name(year, k, block_h)}"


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


def _asset_names(ee, project: str) -> set:
    """Noms (dernier segment) de tous les assets du dossier CatMap : un seul appel paginé au lieu d'un appel par asset."""
    names, token = set(), None
    while True:
        params = {"parent": asset_folder(project), "pageSize": 1000}
        if token:
            params["pageToken"] = token
        res = ee.data.listAssets(params)
        for a in res.get("assets", []):
            names.add((a.get("id") or a.get("name") or "").rsplit("/", 1)[-1])
        token = res.get("nextPageToken")
        if not token:
            return names


_DESC_RE = re.compile(r"^catmap_pmax_(\d{4})(?:_(merge)|_p(\d+))?(?:_b(\d+))?$")


def _task_list(ee) -> list:
    """États de toutes les tâches du compte (dictionnaires), lus en UNE requête paginée. ``Task.status()`` ferait une requête par tâche : avec des milliers de
    tâches, des dizaines de minutes."""
    try:
        return [dict(d) for d in ee.data.getTaskList()]
    except Exception:                                           # noqa: BLE001
        return [t.status() for t in ee.batch.Task.list()]


def _tasks_by_desc(ee, tasks: Optional[list] = None) -> dict:
    """{(année, partie ou 'merge' ou None, bloc ou None) : (état, date de création, message d'erreur, bloc, identifiant)} : tâche la plus récente de chaque clé."""
    out = {}
    for st in (tasks if tasks is not None else _task_list(ee)):
        mt = _DESC_RE.match(st.get("description") or "")
        if not mt:
            continue
        part = "merge" if mt.group(2) else (int(mt.group(3)) if mt.group(3) is not None else None)
        block = int(mt.group(4)) if mt.group(4) else None
        key = (int(mt.group(1)), part, block)
        ts = st.get("creation_timestamp_ms", 0) or 0
        # à date égale ou absente, une tâche active l'emporte sur une tâche terminée (sinon l'ordre de la liste d'Earth Engine masquerait les tâches en attente)
        rank = (ts, st.get("state") in ACTIVE)
        if key not in out or rank >= (out[key][1], out[key][0] in ACTIVE):
            out[key] = (st.get("state", "?"), ts, st.get("error_message", ""), block, st.get("id"))
    return out


def _active_count(tasks: list) -> int:
    """Nombre de tâches en attente ou en cours du compte (toutes confondues : la limite de file d'Earth Engine les compte toutes)."""
    return sum(1 for st in tasks if st.get("state") in ACTIVE)


def _cancel_task(ee, task_id, project: Optional[str] = None) -> Optional[str]:
    """Annule une tâche ; renvoie ``None`` si réussi, sinon le message d'erreur."""
    try:
        ee.data.cancelTask(task_id)
        return None
    except Exception as e:                                      # noqa: BLE001
        if project and hasattr(ee.data, "cancelOperation"):
            try:
                ee.data.cancelOperation(f"projects/{project}/operations/{task_id}")
                return None
            except Exception as e2:                             # noqa: BLE001
                e = e2
        return f"{type(e).__name__}: {str(e)[:160]}"


def cancel_active(ee_project: Optional[str], ee_account, workers: int = 8) -> tuple[int, str]:
    """Annule toutes les tâches CatMap en attente ou en cours (y compris celles d'anciennes versions), en parallèle ; renvoie (nombre annulé, premier message d'erreur)."""
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    project = ee_project or ch.parse_account(ee_account).get("project_id")
    ids = [st.get("id") for st in _task_list(ee) if st.get("state") in ACTIVE and _DESC_RE.match(st.get("description") or "") and st.get("id")]
    ok, first = 0, ""
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for err in pool.map(lambda i: _cancel_task(ee, i, project), ids):
            if err is None:
                ok += 1
            elif not first:
                first = err
    return ok, first


def _export_kwargs(ee):
    proj = ee.ImageCollection(ERA5L).first().select(BAND).projection().getInfo()
    return dict(region=ee.Geometry.Rectangle([-180, -90, 180, 90], None, False), crs=proj["crs"], crsTransform=proj["transform"], maxPixels=int(1e13),
                pyramidingPolicy={".default": "mean"})


_PART_RE = re.compile(r"^era5land_pmax_(\d{4})_b(\d+)_p\d+$")


def _progress(names: set, tasks: dict) -> dict:
    """{(année, taille de bloc) : parties exportées + parties dont la tâche est active} : avancement de chaque année pour chaque taille de bloc."""
    prog: dict = {}
    for n in names:
        m = _PART_RE.match(n)
        if m:
            prog[(int(m.group(1)), int(m.group(2)))] = prog.get((int(m.group(1)), int(m.group(2))), 0) + 1
    for (y, k, b), v in tasks.items():
        if isinstance(k, int) and b and v[0] in ACTIVE and part_name(y, k, b) not in names:
            prog[(y, b)] = prog.get((y, b), 0) + 1
    return prog


CONTINUE_FRACTION = 0.5


def effective_block(year: int, selected: int, prog: dict) -> int:
    """Taille de bloc à utiliser pour une année : celle où elle est déjà avancée d'au moins la moitié (parties exportées ou en cours), pour ne pas la recommencer ;
    sinon la taille choisie (quelques parties exportées à une autre taille ne justifient pas de continuer en nombreuses petites tâches)."""
    c = {b: n for (y, b), n in prog.items() if y == year and n >= CONTINUE_FRACTION * len(block_plan(year, b))}
    return max(c, key=lambda b: (c[b] / len(block_plan(year, b)), b)) if c else int(selected)


def submit_years(ee_project: Optional[str], ee_account, years: list, block_h: int = BLOCK_H, on_progress: Optional[Callable[[int, int], None]] = None,
                 workers: int = 4, force_block: bool = False) -> list:
    """Soumet, pour chaque année non terminée, une tâche d'export PAR BLOC de ``block_h`` heures (assets « parties »), sauf partie déjà exportée ou tâche déjà active
    de même taille de bloc. Les parties d'une année sont ensuite assemblées par ``submit_merges``. Les tâches tournent sur les serveurs Earth Engine, application fermée.
    Une année déjà commencée avec une autre taille de bloc la poursuit avec cette taille (``effective_block``) ; la taille choisie ne s'applique qu'aux années non commencées.
    Une ligne par année : {année, résultat, n (tâches soumises), détail}."""
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    project = ee_project or ch.parse_account(ee_account).get("project_id")
    prepare_folder(ee_project, ee_account)
    kw = _export_kwargs(ee)
    names = _asset_names(ee, project)
    all_tasks = _task_list(ee)
    known = _tasks_by_desc(ee, all_tasks)
    budget = max(0, QUEUE_LIMIT - QUEUE_MARGIN - _active_count(all_tasks))
    prog = _progress(names, known)
    jobs, rows = [], {}
    for y in years:
        rows[y] = {"année": y, "résultat": "déjà exporté", "n": 0, "détail": "", "_skipped": 0, "reste": 0}
        if f"era5land_pmax_{y}" in names:
            continue
        rows[y]["résultat"] = "déjà en cours"
        b = int(block_h) if force_block else effective_block(y, block_h, prog)
        for k, (t0, steps) in enumerate(block_plan(y, b)):
            prev = known.get((y, k, b))
            if part_name(y, k, b) in names or (prev and prev[0] in ACTIVE):
                rows[y]["_skipped"] += 1
                continue
            jobs.append((y, k, t0, steps, b))
    for job in jobs[budget:]:
        rows[job[0]]["reste"] += 1
    jobs = jobs[:budget]

    def run(job):
        y, k, t0, steps, b = job
        try:
            img = to_store(part_max_mm(ee, t0, steps))
            ee.batch.Export.image.toAsset(image=img, description=f"catmap_pmax_{y}_p{k:03d}_b{int(b)}", assetId=part_path(project, y, k, b), **kw).start()
            return y, True, ""
        except Exception as e:                                  # noqa: BLE001
            return y, False, f"{type(e).__name__}: {str(e)[:200]}"
    done = 0
    if on_progress:
        on_progress(0, max(1, len(jobs)))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for fu in as_completed([pool.submit(run, j) for j in jobs]):
            y, ok, err = fu.result()
            rows[y]["n"] += int(ok)
            if not ok:
                rows[y]["résultat"], rows[y]["détail"] = "ÉCHEC", err
            done += 1
            if on_progress:
                on_progress(done, len(jobs))
    for y, r in rows.items():
        if r["résultat"] != "ÉCHEC" and r["n"]:
            r["résultat"] = "soumis"
        r["détail"] = r["détail"] or (f"{r['n']} partie(s) soumise(s)" if r["n"] else "")
        if r["reste"]:
            r["détail"] += f" ; {r['reste']} partie(s) restent à soumettre (file limitée)"
        r.pop("_skipped", None)
    return [rows[y] for y in years]


def complete_block(names: set, year: int) -> Optional[int]:
    """Taille de bloc dont toutes les parties de l'année sont exportées (la plus grande si plusieurs), sinon ``None``."""
    sizes = sorted({int(m.group(1)) for n in names for m in [re.match(rf"^era5land_pmax_{year}_b(\d+)_p\d+$", n)] if m}, reverse=True)
    for b in sizes:
        if all(part_name(year, k, b) in names for k in range(len(block_plan(year, b)))):
            return b
    return None


def submit_merges(ee_project: Optional[str], ee_account, years: list) -> list:
    """Assemble, pour chaque année dont toutes les parties sont exportées, le maximum des parties dans l'asset annuel (tâche courte). Une ligne par année."""
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    project = ee_project or ch.parse_account(ee_account).get("project_id")
    kw = _export_kwargs(ee)
    names = _asset_names(ee, project)
    known = _tasks_by_desc(ee)
    rows = []
    for y in years:
        if f"era5land_pmax_{y}" in names:
            rows.append({"année": y, "résultat": "déjà exporté", "détail": ""})
            continue
        b = complete_block(names, y)
        if b is None:
            rows.append({"année": y, "résultat": "parties incomplètes", "détail": "attendre la fin des parties"})
            continue
        prev = known.get((y, "merge", None))
        if prev and prev[0] in ACTIVE:
            rows.append({"année": y, "résultat": "déjà en cours", "détail": prev[0]})
            continue
        try:
            coll = ee.ImageCollection([ee.Image(part_path(project, y, k, b)) for k in range(len(block_plan(y, b)))])
            ee.batch.Export.image.toAsset(image=coll.max(), description=f"catmap_pmax_{y}_merge", assetId=asset_path(project, y), **kw).start()
            rows.append({"année": y, "résultat": "soumis", "détail": f"assemblage de {len(block_plan(y, b))} parties (bloc {b} h)"})
        except Exception as e:                                  # noqa: BLE001
            rows.append({"année": y, "résultat": "ÉCHEC", "détail": f"{type(e).__name__}: {str(e)[:200]}"})
    return rows


def status_table(ee_project: Optional[str], ee_account, years: Optional[list] = None, block_sel: int = BLOCK_H, only_selected: bool = False, force_block: bool = False) -> tuple[list, dict]:
    """Une ligne par année (état, parties exportées, tâches actives, en échec ou annulées) et le décompte par état.

    Chaque année est suivie avec sa taille de bloc effective (celle où elle a commencé, sinon ``block_sel``). ``only_selected`` limite lignes et décomptes de tâches et
    d'assets à la taille ``block_sel`` ; les années et tâches des autres tailles sont alors résumées en une ligne « autres tailles de bloc »."""
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    project = ee_project or ch.parse_account(ee_account).get("project_id")
    years = years or list(range(START_YEAR, END_YEAR + 1))
    names = _asset_names(ee, project)
    task_list = _task_list(ee)
    tasks = _tasks_by_desc(ee, task_list)
    prog = _progress(names, tasks)
    rows, count = [], {}
    for y in years:
        block_h = int(block_sel) if force_block else effective_block(y, block_sel, prog)
        n = len(block_plan(y, block_h))
        done = sum(part_name(y, k, block_h) in names for k in range(n))
        st = [tasks.get((y, k, int(block_h))) for k in range(n) if part_name(y, k, block_h) not in names]
        failed = [t for t in st if t and t[0] == "FAILED"]
        cancelled = [t for t in st if t and t[0] in ("CANCELLED", "CANCEL_REQUESTED")]
        active = [t for t in st if t and t[0] in ACTIVE]
        merge = tasks.get((y, "merge", None))
        err = ""
        if f"era5land_pmax_{y}" in names:
            state = "terminé"
        elif complete_block(names, y) is not None:
            state = "assemblage en cours" if merge and merge[0] in ACTIVE else ("ÉCHEC assemblage" if merge and merge[0] == "FAILED" else "assemblage à lancer")
            err = merge[2] if merge and merge[0] == "FAILED" else ""
        elif failed:
            state, err = f"ÉCHEC ({len(failed)} partie(s))", failed[0][2] or ""
        elif active:
            state = "en cours" if any(t[0] == "RUNNING" for t in active) else "en attente"
        elif cancelled:
            state = f"annulé ({len(cancelled)} partie(s))"
        elif done:
            state = "partiel"
        else:
            state = "non lancé"
        rows.append({"année": y, "état": state, "parties": f"{done}/{n}", "bloc": f"{block_h} h", "détail": err[:160], "_b": block_h})
    shown = [r for r in rows if r["_b"] == int(block_sel)] if only_selected else rows
    for key, v in tasks.items():
        if only_selected and not (key[2] == int(block_sel) or key[1] == "merge"):
            continue
        count[f"tâches {v[0]}"] = count.get(f"tâches {v[0]}", 0) + 1

    def counted(nm: str) -> bool:
        m = _PART_RE.match(nm)
        return nm.startswith("era5land_pmax_") and (not only_selected or not m or int(m.group(2)) == int(block_sel))
    for stt in ("READY", "RUNNING"):
        count.setdefault(f"tâches {stt}", 0)                    # toujours affichés, même à zéro
    count["tâches lues dans Earth Engine (toutes, CatMap ou non)"] = len(task_list)
    count["assets (parties + années)"] = sum(1 for nm in names if counted(nm))
    for r in shown:
        count[r["état"]] = count.get(r["état"], 0) + 1
    if len(rows) - len(shown):
        count["années suivies avec une autre taille de bloc (masquées)"] = len(rows) - len(shown)
    return [{k: v for k, v in r.items() if k != "_b"} for r in shown], count


def failed_years(rows: list) -> list:
    """Années à (re)lancer : échec, annulé, partiel ou non lancé (les parties déjà exportées ou actives sont sautées)."""
    return [r["année"] for r in rows if (r["état"].startswith("ÉCHEC") and "assemblage" not in r["état"]) or r["état"].startswith("annulé")
            or r["état"] in ("partiel", "non lancé")]


def merge_years(rows: list) -> list:
    return [r["année"] for r in rows if r["état"] in ("assemblage à lancer", "ÉCHEC assemblage")]


# ───────────────────────────── diagnostic ─────────────────────────────
PLACES = {"Biot (Alpes-Maritimes)": (7.10, 43.62), "Chamonix": (6.87, 45.92), "Paris": (2.35, 48.85), "Delta du Gange": (90.4, 22.3),
          "La Réunion": (55.5, -21.1), "Atlantique (mer)": (-30.0, 40.0)}


def diagnose(ee_project: Optional[str], ee_account, year: int = 2020, block_h: int = BLOCK_H) -> list[dict]:
    """Contrôle sur une année et quelques lieux, en reproduisant l'export : un calcul par bloc (comme une tâche d'export, tuiles non réduites), puis maximum des blocs
    en Python. Vérifie jeu de données, nombre d'heures, masque océan, cohérence avec le maximum horaire direct, croissance des durées, temps de calcul."""
    rows = []
    try:
        ch.init_ee(ee_project, ee_account)
        rows.append({"étape": "authentification", "résultat": "OK", "détail": "Earth Engine initialisé"})
    except TileError as e:
        return [{"étape": "authentification", "résultat": "ÉCHEC", "détail": str(e)}]
    ee = ch._ee()
    try:
        bands = ee.ImageCollection(ERA5L).first().bandNames().getInfo()
        rows.append({"étape": "ERA5-Land horaire", "résultat": "OK" if BAND in bands else "ÉCHEC",
                     "détail": f"{ERA5L} : bande {BAND} {'présente' if BAND in bands else 'ABSENTE'} ({len(bands)} bandes)"})
        n_img = ee.ImageCollection(ERA5L).filterDate(f"{year}-01-01", f"{year + 1}-01-01").size().getInfo()
        rows.append({"étape": f"Images horaires {year}", "résultat": "OK" if n_img == hours_in_year(year) else "À CONTRÔLER",
                     "détail": f"{n_img} images pour {hours_in_year(year)} heures attendues"})
        plan = block_plan(year, block_h)
        rows.append({"étape": "Plan de blocs (= tâches d'export par année)", "résultat": "OK" if sum(s for _, s in plan) == hours_in_year(year) else "ÉCHEC",
                     "détail": f"{len(plan)} blocs de {block_h} h, chaque jour est calculé avec la veille ; 7 jours : 6 jours précédents"})
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point(list(c)), {"nom": n}) for n, c in PLACES.items()])
        t_start = time.time()

        def one(part):
            t0, steps = part
            res = part_max_mm(ee, t0, steps).reduceRegions(collection=fc, reducer=ee.Reducer.first(), scale=SCALE_M).getInfo()
            return {f["properties"]["nom"]: f["properties"] for f in res.get("features", [])}
        best: dict = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for got in pool.map(one, plan):
                for name, p in got.items():
                    cur = best.setdefault(name, {})
                    for b in BANDS:
                        v = p.get(b)
                        if v is not None:
                            cur[b] = max(cur.get(b, v), v)
        ref = ee.ImageCollection(ERA5L).filterDate(f"{year}-01-01", f"{year + 1}-01-01").select(BAND).max().multiply(1000.0).rename("ref1h") \
            .reduceRegions(collection=fc, reducer=ee.Reducer.first(), scale=SCALE_M).getInfo()
        refs = {f["properties"]["nom"]: (f["properties"].get("ref1h") if f["properties"].get("ref1h") is not None else f["properties"].get("first"))
                for f in ref.get("features", [])}
        rows.append({"étape": f"Calcul des {len(plan)} blocs (6 lieux)", "résultat": "OK",
                     "détail": f"{time.time() - t_start:.0f} s ; un bloc correspond à une tâche d'export de l'année"})
        try:
            d0, d1 = f"{year}-07-15", f"{year}-07-16"
            hsum = ee.ImageCollection(ERA5L).filterDate(d0, d1).select(BAND).sum().multiply(1000.0).rename("h")
            dly = ee.ImageCollection(DAILY).filterDate(d0, d1).select(DAILY_BAND).first().multiply(1000.0).rename("j")
            chk = hsum.addBands(dly).reduceRegions(collection=fc, reducer=ee.Reducer.first(), scale=SCALE_M).getInfo()
            diffs = [abs(f["properties"]["h"] - f["properties"]["j"]) for f in chk.get("features", [])
                     if f["properties"].get("h") is not None and f["properties"].get("j") is not None]
            ok = bool(diffs) and max(diffs) < 0.05
            rows.append({"étape": "Jeu journalier (7 jours)", "résultat": "OK" if ok else "À CONTRÔLER",
                         "détail": f"{DAILY} bande {DAILY_BAND} ; écart maximal avec la somme des 24 heures du {d0} : "
                                   + (f"{max(diffs):.3f} mm" if diffs else "aucune valeur comparable")})
        except Exception as e:                                  # noqa: BLE001
            rows.append({"étape": "Jeu journalier (7 jours)", "résultat": "ÉCHEC", "détail": f"{type(e).__name__}: {str(e)[:200]}"})
        for name in PLACES:
            vals = [best.get(name, {}).get(b) for b in BANDS]
            if any(v is None for v in vals):
                sea = "mer" in name
                rows.append({"étape": name, "résultat": "OK" if sea else "À CONTRÔLER",
                             "détail": "masqué (aucune valeur)" + (" : attendu en mer" if sea else " : inattendu sur terre")})
                continue
            mono = all(vals[i] <= vals[i + 1] + 1e-6 for i in range(len(vals) - 1))
            r1 = refs.get(name)
            same = r1 is not None and abs(vals[0] - r1) < 1e-3 * max(1.0, vals[0])
            r1 = r1 if r1 is not None else float("nan")
            rows.append({"étape": name, "résultat": "OK" if (mono and same) else "À CONTRÔLER",
                         "détail": " ; ".join(f"{b} {v:.1f} mm" for b, v in zip(BANDS, vals)) + f" ; maximum horaire direct {r1:.1f} mm"
                         + ("" if mono else " ; durées NON croissantes") + ("" if same else " ; 1 h ≠ maximum horaire direct")})
    except TileError as e:
        rows.append({"étape": "lecture", "résultat": "ÉCHEC", "détail": str(e)})
    except Exception as e:                                      # noqa: BLE001
        hint = " Réduisez la taille de bloc et relancez." if "memory" in str(e).lower() else ""
        rows.append({"étape": "lecture", "résultat": "ÉCHEC", "détail": f"{type(e).__name__}: {str(e)[:260]}.{hint}"})
    return rows


# ───────────────────────────── étape 2 : loi GEV et périodes de retour (Python pur, testable sans Earth Engine) ─────────────────────────────
import math

import numpy as np
import pandas as pd

RETURN_PERIODS = (2, 5, 10, 20, 50, 100, 250)   # 250 ans : extrapolation au-delà de la série (≈ 75 ans) ; T = 1 n'existe pas (probabilité 1 par an)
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
