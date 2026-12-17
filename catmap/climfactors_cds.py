"""Facteurs de changement CMIP6 (Copernicus CDS, ``projections-cmip6``) pour la pluie extrême journalière et le vent journalier : précalcul en arrière-plan.

Principe (méthode CatMap, simple et documentée) : pour chaque modèle CMIP6 et chaque cellule d'une grille commune de 1°, moyenne des maxima annuels de la variable journalière sur 20 ans
(historique 1995-2014, puis 2021-2040, 2041-2060, 2081-2100 pour chaque scénario SSP) ; facteur du modèle = moyenne future / moyenne historique ; puis médiane et quartiles entre modèles.
Le facteur est supposé valable pour toutes les périodes de retour (hypothèse CatMap : 20 ans ne permettent pas d'estimer un changement fiable à T = 100 ans).

Limites : la vitesse du vent est la VITESSE MOYENNE JOURNALIÈRE à 10 m (pas la rafale) ; la pluie est le cumul journalier (pas d'échelle horaire) ; les modèles à grille non régulière sont ignorés.
Les noms des paramètres de la requête sont vérifiés dans le formulaire du CDS au lancement. NON testé en réel (réseau bloqué) : tests avec faux CDS et faux fichiers.

Cache durable (dossiers séparés par jeu de données) : ``rain_cmip6/`` (pluie) et ``gust_cmip6/`` (vent), avec un fichier par scénario et horizon ``cmip6_<scénario>_<horizon>.npz``,
un fichier de reprise ``parts.npz`` et un ``manifest.json``.
"""
from __future__ import annotations

import io
import json
import re
import threading
import time
import zipfile
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import climfactors_severino as sv
from . import jobs
from . import wind

DATASET = "projections-cmip6"
SCENARIO_EXP = {"faible": "ssp1_2_6", "median": "ssp2_4_5", "fort": "ssp5_8_5"}
HIST_YEARS = (1995, 2014)
HORIZON_YEARS = {2030: (2021, 2040), 2050: (2041, 2060), 2080: (2081, 2100)}
VARIABLES = {
    "rain": {"folder": "rain_cmip6", "cands": ("precipitation",), "scale": 86400.0, "unit": "mm/jour", "min_hist": 1.0,
             "label": "Pluie journalière maximale (cumul sur 24 h)"},
    "wind": {"folder": "gust_cmip6", "cands": ("near_surface_wind_speed",), "scale": 1.0, "unit": "m/s", "min_hist": 2.0,
             "label": "Vitesse moyenne journalière du vent à 10 m, maximale annuelle (pas la rafale)"},
}
DEFAULT_MODELS = ("access_cm2", "bcc_csm2_mr", "canesm5", "cesm2", "cmcc_esm2", "cnrm_cm6_1", "ec_earth3", "fgoals_g3", "gfdl_esm4", "inm_cm5_0", "ipsl_cm6a_lr",
                  "kace_1_0_g", "miroc6", "mpi_esm1_2_hr", "mri_esm2_0", "noresm2_mm", "ukesm1_0_ll", "nesm3")
EUROPE_BOX = (30.0, -30.0, 75.0, 45.0)               # sud, ouest, nord, est
STEP_DEG = 1.0
MIN_MODELS = sv.MIN_MODELS
REQUEST_VARIANTS = ({"data_format": "netcdf"}, {"format": "netcdf"}, {})
_LICENCE = re.compile(r"licen[cs]es?\s+not\s+accepted|required licen[cs]es", re.I)


class LicenceError(Exception):
    """Licence du jeu de données non acceptée sur le compte CDS : inutile de poursuivre."""


_TRANSIENT = re.compile(r"size mismatch|FileNotFoundError|No such file|ConnectionError|ConnectionReset|Connection (?:broken|aborted)|IncompleteRead|RemoteDisconnected|"
                        r"ChunkedEncoding|ReadTimeout|ConnectTimeout|Timeout|HTTP (?:500|502|503|504)|\b(?:502|503|504)\b", re.I)    # téléchargement interrompu : on retente
TRANSIENT_RETRIES = 4
_BAD_REQUEST = re.compile(r"valid combination|invalid|unknown|not a valid|incorrect|bad request|unexpected", re.I)


# ----------------------------------------------------------------------------- formulaire et requêtes
def form_values(form, field: str) -> list:
    """Valeurs autorisées d'un champ du formulaire CDS (liste vide si le champ est absent)."""
    from . import copernicus as cop
    widgets = form if isinstance(form, list) else (form.get("widgets") or form.get("form") or []) if isinstance(form, dict) else []
    for w in widgets:
        if isinstance(w, dict) and w.get("name") == field:
            vals: list = []
            cop._collect(w.get("details", w), vals, {})
            return list(dict.fromkeys(vals))
    return []


def resolve_variable(form, kind: str) -> str:
    """Nom de variable CDS pour ``kind`` ; lève ValueError (avec les valeurs voisines) si absent du formulaire."""
    vals = form_values(form, "variable")
    for c in VARIABLES[kind]["cands"]:
        if c in vals:
            return c
    key = "precip" if kind == "rain" else "wind_speed"
    near = [v for v in vals if key in v]
    raise ValueError(f"variable CDS introuvable pour « {kind} » (essayé : {', '.join(VARIABLES[kind]['cands'])}). Valeurs voisines : {', '.join(near[:8]) or 'aucune'}.")


def check_models(form, models) -> tuple:
    """(modèles présents dans le formulaire, modèles absents)."""
    allowed = set(form_values(form, "model"))
    if not allowed:
        return list(models), []
    return [m for m in models if m in allowed], [m for m in models if m not in allowed]


def build_request(variable: str, experiment: str, model: str, y0: int, y1: int, area, variant: int = 0) -> dict:
    s, w, n, e = (float(v) for v in area)
    req = {"temporal_resolution": "daily", "experiment": experiment, "variable": variable, "model": model,
           "year": [str(y) for y in range(int(y0), int(y1) + 1)], "month": [f"{m:02d}" for m in range(1, 13)], "area": [n, w, s, e]}
    req.update(REQUEST_VARIANTS[min(variant, len(REQUEST_VARIANTS) - 1)])
    return req


# ----------------------------------------------------------------------------- lecture des fichiers NetCDF4 (HDF5)
def _attr(ds, name: str, default: str = "") -> str:
    v = ds.attrs.get(name, default)
    return v.decode() if isinstance(v, bytes) else str(v)


def years_of(time_vals, units: str, calendar: str = "standard") -> np.ndarray:
    """Année de chaque pas de temps (unités « days since AAAA-MM-JJ »), selon le calendrier (360_day, noleap/365_day, 366_day, sinon grégorien)."""
    m = re.match(r"\s*days\s+since\s+(\d{1,4})-(\d{1,2})-(\d{1,2})", units)
    if not m:
        raise ValueError(f"unités de temps non gérées : {units!r}")
    y0, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    t = np.floor(np.asarray(time_vals, float))
    cal = (calendar or "standard").lower()
    if cal == "360_day":
        off = (mo - 1) * 30 + (d - 1)
        return (y0 + np.floor((t + off) / 360.0)).astype(int)
    if cal in ("noleap", "365_day", "366_day"):
        ylen = 366 if cal == "366_day" else 365
        mdays = [31, 29 if ylen == 366 else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        off = sum(mdays[:mo - 1]) + (d - 1)
        return (y0 + np.floor((t + off) / ylen)).astype(int)
    base = np.datetime64(f"{y0:04d}-{mo:02d}-{d:02d}")
    return (base + t.astype("timedelta64[D]")).astype("datetime64[Y]").astype(int) + 1970


def retrieve_file(client, dataset: str, request: dict, tmp: Path) -> Path:
    """Télécharge la réponse du CDS dans un fichier du disque (sans la charger en mémoire) et renvoie son chemin ; l'appelant le supprime."""
    tmp = Path(tmp)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    try:
        out = client.retrieve(dataset, request, str(tmp))
        path = Path(str(out)) if out is not None and Path(str(out)).exists() else tmp
        if not path.exists() or path.stat().st_size == 0:
            raise wind.WindError("réponse vide.")
        return path
    except wind.WindError:
        tmp.unlink(missing_ok=True)
        raise
    except Exception as e:                                       # noqa: BLE001
        tmp.unlink(missing_ok=True)
        raise wind.WindError(f"{type(e).__name__}: {str(e)[:900]}") from e


def netcdf_files(path: Path, workdir: Path) -> list:
    """Chemins des NetCDF de la réponse : le fichier lui-même, ou ceux extraits (sur disque) d'une archive zip."""
    path = Path(path)
    with open(path, "rb") as f:
        magic = f.read(2)
    if magic != b"PK":
        return [path]
    out = []
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for n in sorted(z.namelist()):
            if n.lower().endswith((".nc", ".nc4")):
                out.append(Path(z.extract(n, workdir)))
    if not out:
        raise ValueError("aucun fichier NetCDF dans la réponse.")
    return out


def pick_variable(f, ntime: int):
    """Variable (3 dimensions, temps en premier) du fichier : celle dont la première dimension est le temps ; à défaut la première à 3 dimensions. (nom, jeu) ou (None, None)."""
    cands = [(k, d) for k, d in f.items() if getattr(d, "ndim", 0) == 3 and "bnds" not in k and "bounds" not in k]
    for k, d in cands:
        if d.shape[0] == ntime:
            return k, d
    return cands[0] if cands else (None, None)


def find_coords(f, ds) -> tuple:
    """(lat, lon) correspondant à la grille du champ ``ds`` (temps, Y, X) : 2D de forme (Y, X), ou 1D de longueurs Y et X. Cherche d'abord les noms de l'attribut ``coordinates``,
    puis tout jeu dont le nom contient « lat » ou « lon » (xlat, lat, latitude…) ; lève ValueError avec les formes rencontrées sinon (grille tournée à coordonnées non standard)."""
    ny, nx = ds.shape[1], ds.shape[2]
    coord_attr = ds.attrs.get("coordinates", "") if hasattr(ds, "attrs") else ""
    coord_attr = coord_attr.decode() if isinstance(coord_attr, bytes) else str(coord_attr)
    first = [t for t in coord_attr.replace(",", " ").split() if t]
    keys = list(f.keys())
    order = [k for k in first if k in keys] + [k for k in keys if k not in first]
    seen = []

    def ok(d, which: str) -> bool:
        sh = tuple(getattr(d, "shape", ()))
        if len(sh) == 2:
            return sh == (ny, nx)
        if len(sh) == 1:
            return sh[0] == (ny if which == "lat" else nx)
        return False

    found = {}
    for which in ("lat", "lon"):
        for k in order:
            kl = k.lower()
            if which not in kl or "bnds" in kl or "bounds" in kl or "vertices" in kl:
                continue
            d = f[k]
            seen.append(f"{k}{tuple(getattr(d, 'shape', ()))}")
            if ok(d, which):
                found[which] = np.asarray(d[...], float)
                break
    if len(found) < 2:
        raise ValueError(f"coordonnées de la grille introuvables : champ {tuple(ds.shape)} (temps, Y, X) ; jeux lat/lon rencontrés : {', '.join(seen) or 'aucun'}.")
    return found["lat"], found["lon"]


def iter_year_maxima(files, scale: float = 1.0, chunk_days: int = 92, min_days: int = 300):
    """Pour chaque année complète des fichiers NetCDF4 : (année, maximum annuel 2D (float32), lat, lon). Lecture par tranches de ``chunk_days`` jours : la mémoire
    reste de l'ordre d'une tranche. ``lat``/``lon`` sont 1D (grille régulière) ou 2D (grille tournée)."""
    import h5py
    for fp in files:
        try:
            f = h5py.File(str(fp), "r")
        except OSError as e:
            raise ValueError("fichier NetCDF classique (non HDF5) non lisible : bibliothèque h5py requise.") from e
        with f:
            names = {k.lower(): k for k in f.keys()}
            tn = f[names["time"]]
            yrs = years_of(tn[...], _attr(tn, "units"), _attr(tn, "calendar", "standard"))
            var, ds = pick_variable(f, len(yrs))
            if var is None:
                raise ValueError("variable à 3 dimensions introuvable.")
            la, lo = find_coords(f, ds)
            fill = ds.attrs.get("_FillValue", ds.attrs.get("missing_value", None))
            fillv = float(np.ravel(fill)[0]) if fill is not None else None
            for y in np.unique(yrs):
                idx = np.where(yrs == y)[0]
                if len(idx) < min_days:
                    continue
                mx = None
                for a in range(int(idx[0]), int(idx[-1]) + 1, chunk_days):
                    b = min(a + chunk_days, int(idx[-1]) + 1)
                    v = np.asarray(ds[a:b], np.float32)
                    if fillv is not None:
                        v[np.isclose(v, fillv)] = np.nan
                    v[np.abs(v) > 1e15] = np.nan
                    with np.errstate(all="ignore"):
                        m = np.nanmax(v, axis=0)
                    mx = m if mx is None else np.fmax(mx, m)
                if scale != 1.0:
                    mx = mx * np.float32(scale)
                yield int(y), mx, la, lo


def read_year_maxima(path: Path, scale: float, workdir: Path):
    """Générateur ``iter_year_maxima`` sur la réponse (fichier ou zip) ; les fichiers extraits sont supprimés ensuite par l'appelant."""
    return iter_year_maxima(netcdf_files(path, workdir), scale)


def regrid(lat, lon, field, glat, glon) -> np.ndarray:
    """Interpolation bilinéaire séparable d'un champ (lat, lon) régulier vers la grille commune ; NaN hors de l'emprise du modèle. Longitudes ramenées à [-180, 180]."""
    la, lo, f = np.asarray(lat, float), np.asarray(lon, float), np.asarray(field, float)
    lo = np.where(lo > 180, lo - 360, lo)
    io_ = np.argsort(lo)
    lo, f = lo[io_], f[:, io_]
    ia = np.argsort(la)
    la, f = la[ia], f[ia]
    tmp = np.full((len(la), len(glon)), np.nan)
    inlon = (glon >= lo.min()) & (glon <= lo.max())
    for i in range(len(la)):
        row = f[i]
        ok = np.isfinite(row)
        if ok.sum() >= 2:
            tmp[i, inlon] = np.interp(glon[inlon], lo[ok], row[ok])
    out = np.full((len(glat), len(glon)), np.nan)
    inlat = (glat >= la.min()) & (glat <= la.max())
    for j in range(len(glon)):
        col = tmp[:, j]
        ok = np.isfinite(col)
        if ok.sum() >= 2:
            out[inlat, j] = np.interp(glat[inlat], la[ok], col[ok])
    return out


def common_grid(area, step: float = STEP_DEG) -> tuple:
    """Points (lat, lon) de la grille commune, à plat, et axes."""
    s, w, n, e = (float(v) for v in area)
    glat = np.arange(np.ceil(s / step) * step, n + 1e-9, step)
    glon = np.arange(np.ceil(w / step) * step, e + 1e-9, step)
    return glat, glon


# ----------------------------------------------------------------------------- cache : reprise, fichiers par scénario/horizon, manifeste
def _key(*a) -> str:
    return "__".join(str(x) for x in a)


def encode_parts(parts: dict) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **{k: (np.asarray(v, np.float32) if np.asarray(v).dtype.kind == "f" else np.asarray(v)) for k, v in parts.items()})
    return buf.getvalue()


def decode_parts(raw: Optional[bytes]) -> dict:
    if not raw:
        return {}
    z = np.load(io.BytesIO(raw), allow_pickle=False)
    return {k: z[k] for k in z.files}


def file_name(kind: str, scn: str, horizon: int) -> str:
    return f"{VARIABLES[kind]['folder']}/cmip6_{scn}_{horizon}.npz"


def parts_name(kind: str) -> str:
    return f"{VARIABLES[kind]['folder']}/parts.npz"


def manifest_name(kind: str) -> str:
    return f"{VARIABLES[kind]['folder']}/manifest.json"


def read_manifest(store, kind: str) -> dict:
    try:
        raw = store.get(manifest_name(kind))
        return json.loads(raw.decode("utf-8")) if raw else {}
    except Exception:                                                  # noqa: BLE001
        return {}


def progress_dict(done: int, total: int, area, block_years: int, band_deg: float) -> dict:
    """Avancement inscrit dans le manifeste : les fichiers de facteurs sont reconstruits à chaque enregistrement, même tant que le calcul est partiel."""
    return {"done": int(done), "total": int(total), "complete": bool(total and done >= total), "box": [float(x) for x in area],
            "block_years": int(block_years), "band_deg": float(band_deg)}


def mark_complete(store, kind: str, prog: dict) -> None:
    """Ajoute (ou met à jour) l'avancement dans un manifeste existant sans toucher aux fichiers de facteurs."""
    try:
        man = read_manifest(store, kind)
        if man:
            man["progress"] = prog
            store.put(manifest_name(kind), json.dumps(man, ensure_ascii=False, indent=1).encode("utf-8"), f"{kind} : avancement")
    except Exception:                                                  # noqa: BLE001
        pass


def progress_report(store, kind: str, area, models, block_years: int = 5, band_deg: float = 60.0) -> dict:
    """Lit le cache de reprise et compare avec les requêtes prévues par ces réglages : ``{done, total, missing_by_model, box_ok}``."""
    parts = decode_parts(store.get(parts_name(kind)))
    done_ids = set(str(x) for x in parts["DONE"].tolist()) if "DONE" in parts else set()
    tasks = make_tasks(tuple(models), area, block_years, band_deg)
    miss: dict = {}
    for t in tasks:
        if task_id(t) not in done_ids:
            miss.setdefault(t[0], []).append(f"{t[3]} {t[4]}-{t[5]}")
    box = parts.get("BOX")
    return {"done": len(tasks) - sum(len(v) for v in miss.values()), "total": len(tasks), "missing_by_model": miss,
            "box_ok": box is None or bool(np.allclose(box, np.asarray(area, float))), "has_parts": bool(parts)}


MIN_YEARS = 15


def _period_key(model: str, scn: Optional[str], h: Optional[int]) -> str:
    return _key("P", model, scn or "hist", h or 0)


def _mean_of(parts: dict, key: str) -> Optional[np.ndarray]:
    """Moyenne des maxima annuels = somme / nombre d'années, par cellule ; NaN si moins de MIN_YEARS années."""
    a = parts.get(key)
    if a is None:
        return None
    a = np.asarray(a, float)
    with np.errstate(all="ignore"):
        return np.where(a[1] >= MIN_YEARS, a[0] / a[1], np.nan)


def build_outputs(parts: dict, kind: str, glat, glon, models_used: Optional[list] = None, min_models: int = MIN_MODELS) -> tuple:
    """Fichiers agrégés (un par scénario et horizon ayant au moins ``min_models`` modèles) et manifeste."""
    cfg = VARIABLES[kind]
    gl = np.repeat(glat, len(glon))
    go = np.tile(glon, len(glat))
    models = sorted({k.split("__")[1] for k in parts if k.startswith("P__") and k.split("__")[2] == "hist"})
    outs, man = {}, {}
    hist = {m: _mean_of(parts, _period_key(m, None, None)) for m in models}
    for scn in SCENARIO_EXP:
        for h in HORIZON_YEARS:
            facs, used = [], []
            for m in models:
                fut = _mean_of(parts, _period_key(m, scn, h))
                if hist[m] is None or fut is None or not np.isfinite(fut).any() or not np.isfinite(hist[m]).any():
                    continue
                with np.errstate(all="ignore"):
                    facs.append(np.where(hist[m] >= cfg["min_hist"], fut / hist[m], np.nan))
                used.append(m)
            if len(facs) >= min_models:
                agg = sv.aggregate(facs, gl, go)
                meta = {"source": "CMIP6, Copernicus CDS projections-cmip6", "variable": kind, "scenario": SCENARIO_EXP[scn], "horizon": h,
                        "periode": f"{HORIZON_YEARS[h][0]}-{HORIZON_YEARS[h][1]} contre {HIST_YEARS[0]}-{HIST_YEARS[1]}", "n_models": len(used), "models": ",".join(used),
                        "method": "moyenne des maxima annuels journaliers, rapport futur/historique par modèle, grille 1°, médiane et quartiles",
                        "built": time.strftime("%Y-%m-%d")}
                outs[file_name(kind, scn, h)] = sv.encode(agg, meta)
                man[f"{scn}_{h}"] = {"n_models": len(used), "built": meta["built"]}
    return outs, {"variable": kind, "unit": cfg["unit"], "files": man, "models_with_history": len(models)}


# ----------------------------------------------------------------------------- calcul
def bands(area, band_deg: float) -> list:
    """Découpe la boîte en bandes de latitude (sud, nord, dernière) pour limiter la taille de chaque requête."""
    s, _w, n, _e = (float(v) for v in area)
    bd = max(5.0, float(band_deg))
    edges = list(np.arange(s, n, bd)) + [n]
    return [(float(edges[i]), float(edges[i + 1]), i == len(edges) - 2) for i in range(len(edges) - 1)]


def blocks(y0: int, y1: int, size: int) -> list:
    return [(a, min(a + int(size) - 1, int(y1))) for a in range(int(y0), int(y1) + 1, int(size))]


def make_tasks(models, area, block_years: int = 5, band_deg: float = 60.0) -> list:
    """[(modèle, scénario|None, horizon|None, expérience, an_début, an_fin, bande)] ; l'historique est partagé par les trois scénarios."""
    out = []
    for m in models:
        for bd in bands(area, band_deg):
            for a, b in blocks(HIST_YEARS[0], HIST_YEARS[1], block_years):
                out.append((m, None, None, "historical", a, b, bd))
            for scn, exp in SCENARIO_EXP.items():
                for h, (y0, y1) in HORIZON_YEARS.items():
                    for a, b in blocks(y0, y1, block_years):
                        out.append((m, scn, h, exp, a, b, bd))
    return out


def task_id(t) -> str:
    m, scn, h, exp, a, b, bd = t
    return f"{m}|{exp}|{a}|{b}|{bd[0]:g}|{bd[1]:g}"


def _retrieve_task(client, req_fn, tmp: Path, job, gate, nap: Callable, max_retries: int = 12, retry_wait_s: float = 90.0, dataset: str = DATASET) -> Optional[Path]:
    """Une requête CDS avec porte partagée, variantes de requête et reprise si file pleine ; renvoie le chemin du fichier téléchargé. None si abandon ou arrêt."""
    variant = 0
    transient = 0
    for attempt in range(max_retries + TRANSIENT_RETRIES):
        if job.stopping:
            return None
        if gate is not None and not gate.acquire(job.stop_event):
            return None
        try:
            path = retrieve_file(client, dataset, req_fn(variant), tmp)
            if gate is not None:
                gate.success()
            return path
        except wind.WindError as e:
            msg = str(e)
            if _LICENCE.search(msg):
                raise LicenceError(msg) from e
            if wind._QUEUE_FULL.search(msg):
                if gate is not None:
                    gate.queue_full()
                job.log(f"File CDS pleine, nouvelle tentative dans {int(retry_wait_s)} s.")
                nap(retry_wait_s)
                continue
            if _TRANSIENT.search(msg) and not _BAD_REQUEST.search(msg) and transient < TRANSIENT_RETRIES:
                transient += 1
                job.log(f"Téléchargement interrompu ({msg[:90]}) : nouvelle tentative {transient}/{TRANSIENT_RETRIES} dans {int(min(retry_wait_s, 30))} s.")
                nap(min(retry_wait_s, 30.0))
                continue
            if _BAD_REQUEST.search(msg) and variant < len(REQUEST_VARIANTS) - 1:
                variant += 1
                continue
            raise
        finally:
            if gate is not None:
                gate.release()
    return None


def run_job(job, store, client, kind: str, area=EUROPE_BOX, models=DEFAULT_MODELS, workers: int = 3, save_every_s: float = 600.0,
            form=None, sleep: Optional[Callable] = None, tmp_dir: Optional[Path] = None, reader: Optional[Callable] = None,
            block_years: int = 5, band_deg: float = 60.0) -> None:
    """Calcul d'arrière-plan reprenable, en flux (mémoire bornée) : une requête par modèle, expérience, bloc d'années et bande de latitude ; les sommes de maxima annuels
    sont cumulées par période. ``job`` : ``jobs.Job`` ; ``store`` : cache durable (get/put) ; ``client`` : client CDS."""
    import shutil
    cfg = VARIABLES[kind]
    nap = sleep or (lambda s: job.stop_event.wait(s))
    tmp_dir = Path(tmp_dir or wind.CACHE_DIR)
    if form is None:
        from . import copernicus as cop
        form = cop.fetch_form(cop.DATASETS["cmip6"])
    var = resolve_variable(form, kind)
    models, missing = check_models(form, models)
    if missing:
        job.log("Modèles absents du formulaire CDS (ignorés) : " + ", ".join(missing))
    if not models:
        job.log("Aucun modèle à traiter.")
        return
    glat, glon = common_grid(area)
    if len(glat) == 0 or len(glon) == 0:
        job.log(f"Boîte invalide {[float(x) for x in area]} (sud, ouest, nord, est) : la grille de {STEP_DEG:g}° est vide. Il faut sud < nord et ouest < est, avec au moins 1° "
                "d'écart (une boîte à cheval sur l'antiméridien n'est pas gérée). Calcul non lancé.")
        return
    parts = decode_parts(store.get(parts_name(kind)))
    box_prev = parts.get("BOX")
    if box_prev is not None and not np.allclose(box_prev, np.asarray(area, float)):
        job.log(f"Le cache de reprise existant a été construit pour la boîte {[float(x) for x in box_prev]} (sud, ouest, nord, est) ; la boîte demandée est "
                f"{[float(x) for x in area]}. Reprenez avec la même boîte, ou supprimez {parts_name(kind)} dans le dépôt de cache pour repartir de zéro. Calcul non lancé.")
        return
    parts["BOX"] = np.asarray(area, np.float32)
    if any(k.startswith(("H__", "F__")) for k in parts):
        job.log("Ancien format de reprise détecté (versions précédentes) : supprimez " + parts_name(kind) + " dans le dépôt de cache, puis relancez. Calcul non lancé.")
        return
    done_ids = set(str(x) for x in parts.get("DONE", np.array([], dtype="<U1")).tolist()) if "DONE" in parts else set()
    all_tasks = make_tasks(models, area, block_years, band_deg)
    todo = [t for t in all_tasks if task_id(t) not in done_ids]
    total_all = len(all_tasks)
    job.s["total"] = total_all
    job.progress(done=total_all - len(todo), skipped=total_all - len(todo))
    job.log(f"{len(models)} modèle(s), {len(todo)} requête(s) à faire ({total_all - len(todo)} déjà en cache), blocs de {block_years} an(s), bandes de {band_deg:g}° de latitude, "
            f"{int(workers)} simultanée(s) demandée(s), grille {len(glat)}×{len(glon)} à {STEP_DEG:g}°.")
    if not todo:
        job.log("Toutes les requêtes demandées sont déjà dans le cache de reprise : rien à télécharger.")
        mark_complete(store, kind, progress_dict(total_all, total_all, area, block_years, band_deg))
        return
    gate = None
    if int(workers) > 1:
        jobs.CDS_GATE.register(f"cmip6_{kind}", int(workers))
        gate = jobs.CDS_GATE
    lock = threading.Lock()
    st = {"done": total_all - len(todo), "errors": 0, "last": time.time(), "dirty": False, "skipped_ex": 0}
    fails: dict = {}
    oks: dict = {}
    excluded: set = set()
    import queue
    qq: "queue.Queue" = queue.Queue()
    for t in todo:
        qq.put(t)

    def flush(final: bool = False) -> None:
        with lock:
            snap = dict(parts)
            snap["DONE"] = np.array(sorted(done_ids) or [""])
            dirty = st["dirty"]
            st["dirty"], st["last"] = False, time.time()
        if not dirty and not final:
            return
        try:
            store.put(parts_name(kind), encode_parts(snap), f"CMIP6 {kind} : reprise ({len(done_ids)} requêtes)")
            outs, man = build_outputs(snap, kind, glat, glon)
            for name, raw in outs.items():
                store.put(name, raw, f"CMIP6 {kind} : {name}")
            man["progress"] = progress_dict(len(done_ids), total_all - sum(1 for _t in all_tasks if _t[0] in excluded), area, block_years, band_deg)
            if excluded:
                man["excluded_models"] = sorted(excluded)
            store.put(manifest_name(kind), json.dumps(man, ensure_ascii=False, indent=1).encode("utf-8"), f"CMIP6 {kind} : manifeste")
            job.log(f"Cache enregistré ({len(done_ids)} requêtes, {len(outs)} fichier(s) de facteurs).")
        except Exception as e:                                       # noqa: BLE001
            job.log(f"Enregistrement impossible : {type(e).__name__}: {str(e)[:200]}")

    def do(task) -> None:
        m, scn, h, exp, a, b, bd = task
        sb, nb, last = bd
        req_area = (max(-90.0, sb - 1.0), area[1], min(90.0, nb + 1.0), area[3])
        label = f"{m} {exp} {a}-{b} [{sb:g}…{nb:g}°N]"
        tmpf = tmp_dir / f"cmip6_{kind}_{m}_{exp}_{a}_{sb:g}.nc"
        workdir = tmp_dir / f"x_{kind}_{m}_{exp}_{a}_{sb:g}"
        path = _retrieve_task(client, lambda v: build_request(var, exp, m, a, b, req_area, v), tmpf, job, gate, nap)
        if path is None:
            return
        try:
            rows = (glat >= sb) & ((glat < nb) | (last & (glat <= nb + 1e-9)))
            s_sum = np.zeros((len(glat), len(glon)))
            s_cnt = np.zeros((len(glat), len(glon)))
            for yr, mx, la, lo in (reader or read_year_maxima)(path, cfg["scale"], workdir):
                if not (a <= yr <= b):
                    continue
                if np.ndim(la) != 1 or np.ndim(lo) != 1:
                    raise ValueError("grille non régulière : modèle ignoré.")
                fld = regrid(la, lo, mx, glat, glon)
                fld[~rows] = np.nan
                ok = np.isfinite(fld)
                s_sum[ok] += fld[ok]
                s_cnt[ok] += 1
        finally:
            Path(path).unlink(missing_ok=True)
            shutil.rmtree(workdir, ignore_errors=True)
        key = _period_key(m, scn, h)
        with lock:
            cur = parts.get(key)
            add = np.stack([s_sum.ravel(), s_cnt.ravel()]).astype(np.float32)
            parts[key] = add if cur is None else (np.asarray(cur, np.float32) + add)
            done_ids.add(task_id(task))
            oks[m] = oks.get(m, 0) + 1
            st["done"] += 1
            st["dirty"] = True
        job.progress(done=st["done"], completed=1)
        job.log(f"OK {label}")

    def worker() -> None:
        while not job.stopping:
            try:
                t = qq.get_nowait()
            except queue.Empty:
                return
            if t[0] in excluded:
                with lock:
                    st["skipped_ex"] += 1
                continue
            try:
                do(t)
            except LicenceError:
                job.log("Licence du jeu de données CMIP6 non acceptée sur votre compte Copernicus : ouvrez la page du jeu « CMIP6 climate projections » sur cds.climate.copernicus.eu "
                        "(onglet Download), acceptez les conditions d'utilisation en bas de la page, puis relancez. Calcul arrêté (aucune autre requête envoyée).")
                job.stop()
                return
            except Exception as e:                                   # noqa: BLE001
                with lock:
                    st["errors"] += 1
                    fails[t[0]] = fails.get(t[0], 0) + 1
                    if fails[t[0]] >= 3 and not oks.get(t[0]) and t[0] not in excluded:
                        excluded.add(t[0])
                        job.log(f"Modèle {t[0]} écarté pour cette session : {fails[t[0]]} échecs consécutifs sans aucun succès (erreur côté serveur CDS pour ce modèle, par "
                                "exemple RoocsValueError). Ses requêtes restantes ne sont pas envoyées ; retirez-le de la liste ou relancez plus tard.")
                job.progress(errors=st["errors"])
                job.log(f"Échec {t[0]} {t[3]} {t[4]}-{t[5]} : {type(e).__name__}: {str(e)[:250]}")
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
            jobs.CDS_GATE.unregister(f"cmip6_{kind}")
    flush(final=True)
    job.log(("Arrêté" if job.stopping else "Terminé") + f" : {st['done']}/{total_all} requêtes en cache, {st['errors']} échec(s).")
