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


def read_netcdf(data: bytes, scale: float = 1.0) -> dict:
    """{lat, lon, years, values (temps, lat, lon, multiplié par ``scale``)} depuis un NetCDF4 ou une archive zip de NetCDF4 (concaténés selon le temps)."""
    import h5py
    blobs = []
    if data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            blobs = [z.read(n) for n in sorted(z.namelist()) if n.lower().endswith((".nc", ".nc4"))]
    else:
        blobs = [data]
    if not blobs:
        raise ValueError("aucun fichier NetCDF dans la réponse.")
    parts = []
    for b in blobs:
        try:
            f = h5py.File(io.BytesIO(b), "r")
        except OSError as e:
            raise ValueError("fichier NetCDF classique (non HDF5) non lisible : bibliothèque h5py requise.") from e
        with f:
            names = {k.lower(): k for k in f.keys()}
            la = np.asarray(f[names.get("lat", names.get("latitude"))][...], float)
            lo = np.asarray(f[names.get("lon", names.get("longitude"))][...], float)
            tn = f[names["time"]]
            yrs = years_of(tn[...], _attr(tn, "units"), _attr(tn, "calendar", "standard"))
            var = next((k for k, d in f.items() if getattr(d, "ndim", 0) == 3 and not k.endswith("_bnds") and "bnds" not in k and "bounds" not in k), None)
            if var is None or la.ndim != 1 or lo.ndim != 1:
                raise ValueError("grille non régulière ou variable introuvable.")
            v = np.asarray(f[var][...], float)
            fill = f[var].attrs.get("_FillValue", f[var].attrs.get("missing_value", None))
            if fill is not None:
                v = np.where(np.isclose(v, float(np.ravel(fill)[0])), np.nan, v)
            v = np.where(np.abs(v) > 1e15, np.nan, v)
            parts.append((la, lo, yrs, v * scale))
    la, lo = parts[0][0], parts[0][1]
    return {"lat": la, "lon": lo, "years": np.concatenate([p[2] for p in parts]), "values": np.concatenate([p[3] for p in parts], axis=0)}


def annual_max_mean(d: dict, y0: int, y1: int, min_years: int = 15) -> np.ndarray:
    """Moyenne (sur les années) du maximum annuel, par cellule (lat, lon) ; NaN si moins de ``min_years`` années disponibles."""
    ys = d["years"]
    mx = []
    for y in range(int(y0), int(y1) + 1):
        sel = ys == y
        if sel.sum() >= 300:
            with np.errstate(all="ignore"):
                mx.append(np.nanmax(d["values"][sel], axis=0))
    if len(mx) < min_years:
        return np.full(d["values"].shape[1:], np.nan)
    return np.nanmean(np.stack(mx), axis=0)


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
    np.savez_compressed(buf, **{k: np.asarray(v, np.float32) for k, v in parts.items()})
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


def build_outputs(parts: dict, kind: str, glat, glon, models_used: Optional[list] = None, min_models: int = MIN_MODELS) -> tuple:
    """Fichiers agrégés (un par scénario et horizon ayant au moins ``min_models`` modèles) et manifeste."""
    cfg = VARIABLES[kind]
    gl = np.repeat(glat, len(glon))
    go = np.tile(glon, len(glat))
    models = sorted({k.split("__")[1] for k in parts if k.startswith("H__")})
    outs, man = {}, {}
    for scn in SCENARIO_EXP:
        for h in HORIZON_YEARS:
            facs, used = [], []
            for m in models:
                hk, fk = _key("H", m), _key("F", m, scn, h)
                if hk in parts and fk in parts:
                    hist, fut = np.asarray(parts[hk], float), np.asarray(parts[fk], float)
                    with np.errstate(all="ignore"):
                        facs.append(np.where(hist >= cfg["min_hist"], fut / hist, np.nan))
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
def _retrieve_task(client, req_fn, tmp: Path, job, gate, nap: Callable, max_retries: int = 12, retry_wait_s: float = 90.0, dataset: str = DATASET) -> Optional[bytes]:
    """Une requête CDS avec porte partagée, variantes de requête et reprise si file pleine. None si abandon ou arrêt."""
    variant = 0
    for attempt in range(max_retries):
        if job.stopping:
            return None
        if gate is not None and not gate.acquire(job.stop_event):
            return None
        try:
            data = wind._retrieve(client, dataset, req_fn(variant), tmp)
            if gate is not None:
                gate.success()
            return data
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
            if _BAD_REQUEST.search(msg) and variant < len(REQUEST_VARIANTS) - 1:
                variant += 1
                continue
            raise
        finally:
            if gate is not None:
                gate.release()
    return None


def run_job(job, store, client, kind: str, area=EUROPE_BOX, models=DEFAULT_MODELS, workers: int = 3, save_every_s: float = 600.0,
            form=None, sleep: Optional[Callable] = None, tmp_dir: Optional[Path] = None, reader: Optional[Callable] = None) -> None:
    """Calcul d'arrière-plan reprenable. ``job`` : ``jobs.Job`` ; ``store`` : cache durable (get/put) ; ``client`` : client CDS."""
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
    tasks = []
    for m in models:
        if _key("H", m) not in parts:
            tasks.append(("H", m, None, None))
        for scn in SCENARIO_EXP:
            for h in HORIZON_YEARS:
                if _key("F", m, scn, h) not in parts:
                    tasks.append(("F", m, scn, h))
    total_all = len(models) * (1 + len(SCENARIO_EXP) * len(HORIZON_YEARS))
    job.s["total"] = total_all
    job.progress(done=total_all - len(tasks), skipped=total_all - len(tasks))
    job.log(f"{len(models)} modèle(s), {len(tasks)} requête(s) à faire ({total_all - len(tasks)} déjà en cache), {int(workers)} simultanée(s) demandée(s), "
            f"grille {len(glat)}×{len(glon)} à {STEP_DEG:g}°.")
    gate = None
    if int(workers) > 1:
        jobs.CDS_GATE.register(f"cmip6_{kind}", int(workers))
        gate = jobs.CDS_GATE
    lock = threading.Lock()
    st = {"done": total_all - len(tasks), "errors": 0, "last": time.time(), "dirty": False}
    import queue
    qq: "queue.Queue" = queue.Queue()
    for t in tasks:
        qq.put(t)

    def flush(final: bool = False) -> None:
        with lock:
            snap = dict(parts)
            dirty = st["dirty"]
            st["dirty"], st["last"] = False, time.time()
        if not dirty and not final:
            return
        try:
            store.put(parts_name(kind), encode_parts(snap), f"CMIP6 {kind} : reprise ({len(snap)} tableaux)")
            outs, man = build_outputs(snap, kind, glat, glon)
            for name, raw in outs.items():
                store.put(name, raw, f"CMIP6 {kind} : {name}")
            store.put(manifest_name(kind), json.dumps(man, ensure_ascii=False, indent=1).encode("utf-8"), f"CMIP6 {kind} : manifeste")
            job.log(f"Cache enregistré ({len(snap)} tableaux, {len(outs)} fichier(s) de facteurs).")
        except Exception as e:                                       # noqa: BLE001
            job.log(f"Enregistrement impossible : {type(e).__name__}: {str(e)[:200]}")

    def do(task) -> None:
        typ, m, scn, h = task
        y0, y1 = HIST_YEARS if typ == "H" else HORIZON_YEARS[h]
        exp = "historical" if typ == "H" else SCENARIO_EXP[scn]
        label = f"{m} {exp} {y0}-{y1}"
        data = _retrieve_task(client, lambda v: build_request(var, exp, m, y0, y1, area, v), tmp_dir / f"cmip6_{kind}_{m}_{exp}_{y0}.nc", job, gate, nap)
        if data is None:
            return
        d = (reader or read_netcdf)(data, cfg["scale"])
        field = regrid(d["lat"], d["lon"], annual_max_mean(d, y0, y1), glat, glon)
        with lock:
            parts[_key("H", m) if typ == "H" else _key("F", m, scn, h)] = field.ravel()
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
                job.progress(errors=st["errors"])
                job.log(f"Échec {t[1]} {t[2] or 'historique'} {t[3] or ''} : {type(e).__name__}: {str(e)[:250]}")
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
