"""Facteurs de sécheresse sous changement climatique (CMIP6, Copernicus CDS ``projections-cmip6``, données MENSUELLES) : précalcul en arrière-plan.

Idée (demande du projet) : la sécheresse se déduit de l'évolution de la température et des précipitations. Pour chaque modèle et chaque cellule d'une grille de 2° :
1. climatologie mensuelle moyenne (20 ans) des précipitations P (mm/mois) et de la température T (°C), pour l'historique (1995-2014) et pour chaque scénario et horizon ;
2. évapotranspiration potentielle mensuelle PET par la formule de Thornthwaite (1948, avec la correction de Willmott et al. 1985 au-dessus de 26,5 °C, durée du jour selon la
   latitude), appliquée à la climatologie mensuelle moyenne (formules écrites de mémoire, non relues dans les articles) ;
3. PÉRIODE LA PLUS SÈCHE de chaque modèle et de chaque cellule : fenêtre de 3 mois consécutifs (circulaire) de l'historique où P / PET est minimal. Elle dépend donc de la cellule
   et de l'hémisphère (été boréal au nord, été austral au sud, saison sèche tropicale ailleurs) ; la même fenêtre sert pour le futur ;
4. indice d'aridité de la fenêtre AI = somme(P) / somme(PET) ; facteur du modèle F = AI historique / AI futur (> 1 : période sèche plus sèche) ;
5. médiane et quartiles entre modèles (au moins 5), comme pour la pluie et le vent.

Limites : la formule de Thornthwaite ne dépend que de la température et surestime l'évolution de la PET à long terme (Berg et Sheffield, 2018 ; étude HESS 2026 sur l'indice
d'aridité, lues en partie) ; le CO2 ne réduit pas la transpiration des plantes ici ; PET sur la climatologie moyenne et non année par année ; un indice P / PET n'est pas l'humidité
du sol. Une option Penman-Monteith est prévue plus tard. NON testé en réel (réseau bloqué) : tests avec faux CDS.

Cache durable (dossier ``drought_cmip6/``) : un fichier de reprise PAR MODÈLE ``parts_<modèle>.npz`` (un seul fichier mondial dépasserait la limite de 100 Mo de GitHub), un fichier
de facteurs par scénario et horizon ``cmip6_<scénario>_<horizon>.npz`` et ``manifest.json`` (avancement, modèles écartés).
"""
from __future__ import annotations

import io
import json
import queue
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import climfactors_cds as cc
from . import climfactors_severino as sv
from . import jobs
from . import wind

FOLDER = "drought_cmip6"
STEP_DEG = 2.0
WINDOW = 3                                   # mois de la période la plus sèche
MIN_YEARS = 15
MIN_PET_MM = 10.0                            # PET minimale sur la fenêtre pour définir un indice (sinon cellule sans valeur : froid ou désert polaire)
VARS = {"pr": {"cands": ("precipitation",), "label": "précipitations", "scale": 86400.0, "offset": 0.0},
        "tas": {"cands": ("near_surface_air_temperature",), "label": "température de l'air", "scale": 1.0, "offset": -273.15}}
MDAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], float)
MID_DOY = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349], float)


# ----------------------------------------------------------------------------- physique
def daylight_hours(lat_deg, doy) -> np.ndarray:
    """Durée du jour (h) à la latitude ``lat_deg`` (tableau) le jour de l'année ``doy`` (déclinaison de Cooper)."""
    phi = np.radians(np.asarray(lat_deg, float))
    dec = 0.409 * np.sin(2.0 * np.pi * float(doy) / 365.0 - 1.39)
    x = np.clip(-np.tan(phi) * np.tan(dec), -1.0, 1.0)
    return 24.0 / np.pi * np.arccos(x)


def thornthwaite_pet(t_month: np.ndarray, lat) -> np.ndarray:
    """PET mensuelle (mm/mois) de Thornthwaite. ``t_month`` : (12, N) °C ; ``lat`` : (N,) degrés. 0 pour T ≤ 0 ; NaN si T est NaN."""
    t = np.asarray(t_month, float)
    with np.errstate(all="ignore"):
        heat = np.sum((np.maximum(t, 0.0) / 5.0) ** 1.514, axis=0)
        a = 6.75e-7 * heat ** 3 - 7.71e-5 * heat ** 2 + 1.792e-2 * heat + 0.49239
        raw = np.where(heat > 0, 16.0 * (10.0 * np.maximum(t, 0.0) / np.where(heat > 0, heat, 1.0)) ** a, 0.0)
        hot = -415.85 + 32.24 * t - 0.43 * t ** 2
        raw = np.where(t >= 26.5, hot, raw)
        raw = np.where(t <= 0, 0.0, raw)
        n = np.stack([daylight_hours(lat, d) for d in MID_DOY])
        pet = raw * (n / 12.0) * (MDAYS[:, None] / 30.0)
    pet[~np.isfinite(t)] = np.nan
    return np.maximum(pet, 0.0)


def window_sums(x: np.ndarray, w: int = WINDOW) -> np.ndarray:
    """Somme glissante circulaire sur ``w`` mois : la ligne i est la somme des mois i … i+w-1 (modulo 12)."""
    return sum(np.roll(x, -j, axis=0) for j in range(w))


def dry_window_index(p: np.ndarray, pet: np.ndarray, w: int = WINDOW, min_pet: float = MIN_PET_MM) -> tuple:
    """(début de la fenêtre la plus sèche (0 à 11) par cellule, masque valide) d'après P / PET de l'historique."""
    wp, we = window_sums(p, w), window_sums(pet, w)
    with np.errstate(all="ignore"):
        ai = np.where(we >= min_pet, wp / we, np.inf)
    start = np.argmin(ai, axis=0)
    ok = np.isfinite(np.min(ai, axis=0)) & np.all(np.isfinite(p), axis=0)
    return start, ok


def model_factor(p_h, t_h, p_f, t_f, lat, w: int = WINDOW) -> np.ndarray:
    """Facteur F = AI historique / AI futur sur la période la plus sèche historique ; NaN si indéfini."""
    pet_h, pet_f = thornthwaite_pet(t_h, lat), thornthwaite_pet(t_f, lat)
    start, ok = dry_window_index(p_h, pet_h, w)
    idx = start[None, :]
    wp_h, we_h = window_sums(p_h, w), window_sums(pet_h, w)
    wp_f, we_f = window_sums(p_f, w), window_sums(pet_f, w)
    take = lambda a: np.take_along_axis(a, idx, axis=0)[0]          # noqa: E731
    with np.errstate(all="ignore"):
        ai_h = take(wp_h) / take(we_h)
        ai_f = take(wp_f) / take(we_f)
        f = ai_h / ai_f
    good = ok & np.isfinite(f) & (take(we_f) >= 1.0) & (ai_f > 0) & (ai_h > 0)
    return np.where(good, f, np.nan)


# ----------------------------------------------------------------------------- requête et lecture
def resolve_var(form, var: str) -> str:
    vals = cc.form_values(form, "variable")
    for c in VARS[var]["cands"]:
        if c in vals:
            return c
    key = "precip" if var == "pr" else "temperature"
    near = [v for v in vals if key in v]
    raise ValueError(f"variable CDS introuvable pour « {var} » (essayé : {', '.join(VARS[var]['cands'])}). Valeurs voisines : {', '.join(near[:8]) or 'aucune'}.")


def build_request(variable: str, experiment: str, model: str, y0: int, y1: int, area, variant: int = 0) -> dict:
    req = cc.build_request(variable, experiment, model, y0, y1, area, variant)
    req["temporal_resolution"] = "monthly"
    return req


def iter_year_months(files, scale: float = 1.0, offset: float = 0.0):
    """Pour chaque année complète (12 pas mensuels) : (année, tableau (12, lat, lon) float32, lat, lon)."""
    import h5py
    for fp in files:
        try:
            f = h5py.File(str(fp), "r")
        except OSError as e:
            raise ValueError("fichier NetCDF classique (non HDF5) non lisible : bibliothèque h5py requise.") from e
        with f:
            names = {k.lower(): k for k in f.keys()}
            la = np.asarray(f[names.get("lat", names.get("latitude"))][...], float)
            lo = np.asarray(f[names.get("lon", names.get("longitude"))][...], float)
            tn = f[names["time"]]
            tv = np.asarray(tn[...], float)
            yrs = cc.years_of(tv, cc._attr(tn, "units"), cc._attr(tn, "calendar", "standard"))
            var = next((k for k, d in f.items() if getattr(d, "ndim", 0) == 3 and "bnds" not in k and "bounds" not in k), None)
            if var is None:
                raise ValueError("variable à 3 dimensions introuvable.")
            ds = f[var]
            fill = ds.attrs.get("_FillValue", ds.attrs.get("missing_value", None))
            fillv = float(np.ravel(fill)[0]) if fill is not None else None
            for y in np.unique(yrs):
                idx = np.sort(np.where(yrs == y)[0])
                if len(idx) != 12:
                    continue
                v = np.asarray(ds[int(idx[0]):int(idx[-1]) + 1], np.float32)
                if fillv is not None:
                    v[np.isclose(v, fillv)] = np.nan
                v[np.abs(v) > 1e15] = np.nan
                yield int(y), v * np.float32(scale) + np.float32(offset), la, lo


def read_year_months(path: Path, var: str, workdir: Path):
    cfg = VARS[var]
    return iter_year_months(cc.netcdf_files(path, workdir), cfg["scale"], cfg["offset"])


# ----------------------------------------------------------------------------- cache
def parts_name(model: str) -> str:
    return f"{FOLDER}/parts_{model}.npz"


def manifest_name() -> str:
    return f"{FOLDER}/manifest.json"


def file_name(scn: str, h: int) -> str:
    return f"{FOLDER}/cmip6_{scn}_{h}.npz"


def read_manifest(store) -> dict:
    try:
        raw = store.get(manifest_name())
        return json.loads(raw.decode("utf-8")) if raw else {}
    except Exception:                                                  # noqa: BLE001
        return {}


def _k(var: str, scn: Optional[str], h: Optional[int]) -> str:
    return f"{var}__{scn or 'hist'}__{h or 0}"


def encode_model(d: dict) -> bytes:
    """Moyennes mensuelles en float16 (écart ≤ 0,05 °C ou 1 mm), nombres d'années et identifiants des requêtes faites."""
    out = {}
    for k, v in d.items():
        v = np.asarray(v)
        out[k] = v.astype(np.float16) if k.startswith("M__") else v
    buf = io.BytesIO()
    np.savez_compressed(buf, **out)
    return buf.getvalue()


def decode_model(raw: Optional[bytes]) -> dict:
    if not raw:
        return {}
    z = np.load(io.BytesIO(raw), allow_pickle=False)
    return {k: z[k] for k in z.files}


def periods():
    yield None, None, "historical", cc.HIST_YEARS
    for scn, exp in cc.SCENARIO_EXP.items():
        for h, yy in cc.HORIZON_YEARS.items():
            yield scn, h, exp, yy


def make_tasks(models, block_years: int = 20) -> list:
    """[(modèle, scénario|None, horizon|None, expérience, an_début, an_fin, variable)] ; une requête par modèle, période, variable et bloc d'années."""
    out = []
    for m in models:
        for scn, h, exp, (y0, y1) in periods():
            for a, b in cc.blocks(y0, y1, block_years):
                for v in VARS:
                    out.append((m, scn, h, exp, a, b, v))
    return out


def task_id(t) -> str:
    m, _scn, _h, exp, a, b, v = t
    return f"{m}|{exp}|{a}|{b}|{v}"


def _mean_n(d: dict, var: str, scn, h):
    k = _k(var, scn, h)
    mm, n = d.get("M__" + k), d.get("N__" + k)
    if mm is None or n is None or float(np.ravel(n)[0]) < MIN_YEARS:
        return None
    return np.asarray(mm, np.float32)


def build_outputs(models_parts: dict, glat, glon) -> tuple:
    """Fichiers de facteurs (un par scénario et horizon ayant au moins ``MIN_MODELS`` modèles) et manifeste. ``models_parts`` : {modèle: parts}."""
    lat_flat = np.repeat(glat, len(glon))
    lon_flat = np.tile(glon, len(glat))
    outs, man = {}, {}
    for scn in cc.SCENARIO_EXP:
        for h in cc.HORIZON_YEARS:
            facs, used = [], []
            for m, d in sorted(models_parts.items()):
                ph, th = _mean_n(d, "pr", None, None), _mean_n(d, "tas", None, None)
                pf, tf = _mean_n(d, "pr", scn, h), _mean_n(d, "tas", scn, h)
                if any(x is None for x in (ph, th, pf, tf)):
                    continue
                f = model_factor(ph, th, pf, tf, lat_flat)
                if np.isfinite(f).any():
                    facs.append(f)
                    used.append(m)
            if len(facs) >= sv.MIN_MODELS:
                agg = sv.aggregate(facs, lat_flat, lon_flat)
                meta = {"source": "CMIP6, Copernicus CDS projections-cmip6 (mensuel)", "scenario": cc.SCENARIO_EXP[scn], "horizon": h,
                        "periode": f"{cc.HORIZON_YEARS[h][0]}-{cc.HORIZON_YEARS[h][1]} contre {cc.HIST_YEARS[0]}-{cc.HIST_YEARS[1]}", "n_models": len(used), "models": ",".join(used),
                        "method": f"F = AI historique / AI futur, AI = somme P / somme PET (Thornthwaite) sur les {WINDOW} mois les plus secs de l'historique, par modèle et cellule ; "
                                  "grille 2°, médiane et quartiles", "built": time.strftime("%Y-%m-%d")}
                outs[file_name(scn, h)] = sv.encode(agg, meta)
                man[f"{scn}_{h}"] = {"n_models": len(used), "built": meta["built"]}
    return outs, {"variable": "secheresse", "unit": "sans unité (> 1 : période la plus sèche plus sèche)", "files": man, "models_with_history": len(models_parts)}


def load_factors(store) -> dict:
    """{(scénario, horizon): facteur décodé} lu dans le cache durable."""
    out = {}
    for scn in cc.SCENARIO_EXP:
        for h in cc.HORIZON_YEARS:
            try:
                raw = store.get(file_name(scn, h))
                if raw:
                    out[(scn, h)] = sv.decode(raw)
            except Exception:                                          # noqa: BLE001
                pass
    return out


def progress_report(store, models, area, block_years: int = 20) -> dict:
    """Compare les fichiers de reprise (un par modèle) aux requêtes prévues : ``{done, total, missing_by_model, box_ok, has_parts}``."""
    miss: dict = {}
    box_ok, has = True, False
    tasks = make_tasks(tuple(models), block_years)
    done_by = {}
    for m in models:
        d = decode_model(store.get(parts_name(m)))
        if d:
            has = True
        done_by[m] = set(str(x) for x in d["DONE"].tolist()) if "DONE" in d else set()
        if "BOX" in d and not np.allclose(d["BOX"], np.asarray(area, float)):
            box_ok = False
    for t in tasks:
        if task_id(t) not in done_by[t[0]]:
            miss.setdefault(t[0], []).append(f"{t[3]} {t[4]}-{t[5]} {t[6]}")
    return {"done": len(tasks) - sum(len(v) for v in miss.values()), "total": len(tasks), "missing_by_model": miss, "box_ok": box_ok, "has_parts": has}


# ----------------------------------------------------------------------------- calcul
def run_job(job, store, client, area=(-90.0, -180.0, 90.0, 180.0), models=cc.DEFAULT_MODELS, workers: int = 3, save_every_s: float = 600.0, form=None,
            sleep: Optional[Callable] = None, tmp_dir: Optional[Path] = None, reader: Optional[Callable] = None, block_years: int = 20) -> None:
    """Calcul d'arrière-plan reprenable : une requête par modèle, période, variable (précipitations, température) et bloc d'années ; moyennes mensuelles cumulées par modèle."""
    nap = sleep or (lambda s: job.stop_event.wait(s))
    tmp_dir = Path(tmp_dir or wind.CACHE_DIR)
    if form is None:
        from . import copernicus as cop
        form = cop.fetch_form(cop.DATASETS["cmip6"])
    names = {v: resolve_var(form, v) for v in VARS}
    models, missing = cc.check_models(form, models)
    if missing:
        job.log("Modèles absents du formulaire CDS (ignorés) : " + ", ".join(missing))
    if not models:
        job.log("Aucun modèle à traiter.")
        return
    glat, glon = cc.common_grid(area, STEP_DEG)
    if len(glat) == 0 or len(glon) == 0:
        job.log(f"Boîte invalide {[float(x) for x in area]} (sud, ouest, nord, est) : la grille de {STEP_DEG:g}° est vide. Calcul non lancé.")
        return
    mp: dict = {}
    for m in models:
        d = decode_model(store.get(parts_name(m)))
        box_prev = d.get("BOX")
        if box_prev is not None and not np.allclose(box_prev, np.asarray(area, float)):
            job.log(f"Le cache de reprise de {m} a été construit pour la boîte {[float(x) for x in box_prev]} ; boîte demandée {[float(x) for x in area]}. Reprenez avec la même boîte, "
                    f"ou supprimez {parts_name(m)} (et les autres parts_*.npz) dans le dépôt de cache. Calcul non lancé.")
            return
        d["BOX"] = np.asarray(area, np.float32)
        mp[m] = d
    done_ids = {m: set(str(x) for x in d["DONE"].tolist()) if "DONE" in d else set() for m, d in mp.items()}
    all_tasks = make_tasks(models, block_years)
    todo = [t for t in all_tasks if task_id(t) not in done_ids[t[0]]]
    total_all = len(all_tasks)
    job.s["total"] = total_all
    job.progress(done=total_all - len(todo), skipped=total_all - len(todo))
    job.log(f"{len(models)} modèle(s), {len(todo)} requête(s) à faire ({total_all - len(todo)} déjà en cache), blocs de {block_years} an(s), {int(workers)} simultanée(s) demandée(s), "
            f"grille {len(glat)}×{len(glon)} à {STEP_DEG:g}°.")
    if not todo:
        job.log("Toutes les requêtes demandées sont déjà dans le cache de reprise : rien à télécharger.")
        man = read_manifest(store)
        if man:
            man["progress"] = cc.progress_dict(total_all, total_all, area, block_years, 0.0)
            store.put(manifest_name(), json.dumps(man, ensure_ascii=False, indent=1).encode("utf-8"), "sécheresse CMIP6 : avancement")
        return
    gate = None
    if int(workers) > 1:
        jobs.CDS_GATE.register("cmip6_drought", int(workers))
        gate = jobs.CDS_GATE
    lock = threading.Lock()
    st = {"done": total_all - len(todo), "errors": 0, "last": time.time()}
    dirty: set = set()
    fails: dict = {}
    oks: dict = {}
    excluded: set = set()
    qq: "queue.Queue" = queue.Queue()
    for t in todo:
        qq.put(t)

    def flush(final: bool = False) -> None:
        with lock:
            snaps = {m: dict(mp[m]) for m in dirty}
            for m in snaps:
                snaps[m]["DONE"] = np.array(sorted(done_ids[m]) or [""])
            dirty.clear()
            st["last"] = time.time()
            n_done = sum(len(v) for v in done_ids.values())
        if not snaps and not final:
            return
        try:
            for m, d in snaps.items():
                store.put(parts_name(m), encode_model(d), f"sécheresse CMIP6 : reprise {m}")
            with lock:
                allp = {m: dict(d) for m, d in mp.items()}
            outs, man = build_outputs(allp, glat, glon)
            for name, raw in outs.items():
                store.put(name, raw, f"sécheresse CMIP6 : {name}")
            man["progress"] = cc.progress_dict(n_done, total_all - sum(1 for _t in all_tasks if _t[0] in excluded), area, block_years, 0.0)
            if excluded:
                man["excluded_models"] = sorted(excluded)
            store.put(manifest_name(), json.dumps(man, ensure_ascii=False, indent=1).encode("utf-8"), "sécheresse CMIP6 : manifeste")
            job.log(f"Cache enregistré ({n_done} requêtes, {len(outs)} fichier(s) de facteurs).")
        except Exception as e:                                       # noqa: BLE001
            job.log(f"Enregistrement impossible : {type(e).__name__}: {str(e)[:200]}")

    def do(task) -> None:
        m, scn, h, exp, a, b, v = task
        label = f"{m} {exp} {a}-{b} {v}"
        req_area = (max(-90.0, area[0] - 1.0), area[1], min(90.0, area[2] + 1.0), area[3])
        tmpf = tmp_dir / f"drought_{v}_{m}_{exp}_{a}.nc"
        workdir = tmp_dir / f"x_drought_{v}_{m}_{exp}_{a}"
        path = cc._retrieve_task(client, lambda var_: build_request(names[v], exp, m, a, b, req_area, var_), tmpf, job, gate, nap)
        if path is None:
            return
        s = np.zeros((12, len(glat) * len(glon)))
        n = 0
        try:
            for yr, arr, la, lo in (reader or read_year_months)(path, v, workdir):
                if not (a <= yr <= b):
                    continue
                if np.ndim(la) != 1 or np.ndim(lo) != 1:
                    raise ValueError("grille non régulière : modèle ignoré.")
                for mo in range(12):
                    s[mo] += cc.regrid(la, lo, arr[mo], glat, glon).ravel()
                n += 1
        finally:
            Path(path).unlink(missing_ok=True)
            shutil.rmtree(workdir, ignore_errors=True)
        if n == 0:
            raise ValueError("aucune année complète dans la réponse.")
        k = _k(v, scn, h)
        with lock:
            d = mp[m]
            old_m, old_n = d.get("M__" + k), float(np.ravel(d.get("N__" + k, [0.0]))[0])
            tot = old_n + n
            new = s / tot if old_m is None else (np.asarray(old_m, np.float64) * old_n + s) / tot
            d["M__" + k] = new.astype(np.float16)
            d["N__" + k] = np.array([tot], np.float32)
            done_ids[m].add(task_id(task))
            dirty.add(m)
            oks[m] = oks.get(m, 0) + 1
            st["done"] += 1
        job.progress(done=st["done"], completed=1)
        job.log(f"OK {label}")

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
                job.log("Licence du jeu de données CMIP6 non acceptée sur votre compte Copernicus : acceptez les conditions sur la page du jeu « CMIP6 climate projections » "
                        "(cds.climate.copernicus.eu, onglet Download), puis relancez. Calcul arrêté.")
                job.stop()
                return
            except Exception as e:                                   # noqa: BLE001
                with lock:
                    st["errors"] += 1
                    fails[t[0]] = fails.get(t[0], 0) + 1
                    if fails[t[0]] >= 3 and not oks.get(t[0]) and t[0] not in excluded:
                        excluded.add(t[0])
                        job.log(f"Modèle {t[0]} écarté pour cette session : {fails[t[0]]} échecs sans aucun succès (erreur côté serveur CDS pour ce modèle). "
                                "Retirez-le de la liste ou relancez plus tard.")
                job.progress(errors=st["errors"])
                job.log(f"Échec {t[0]} {t[3]} {t[4]}-{t[5]} {t[6]} : {type(e).__name__}: {str(e)[:250]}")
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
            jobs.CDS_GATE.unregister("cmip6_drought")
    flush(final=True)
    job.log(("Arrêté" if job.stopping else "Terminé") + f" : {st['done']}/{total_all} requêtes en cache, {st['errors']} échec(s).")
