"""Précalcul en arrière-plan des GEV de rafale pour toutes les mailles terrestres d'une zone (pays, boîte ou continent), enregistrées dans le cache durable (``gustcache``).

Mailles : grille ERA5 de 0,25° (centres multiples de 0,25°), filtrée côté Earth Engine par les polygones des pays (LSIB) élargis de 15 km pour garder les mailles côtières dont le centre
est en mer. Une maille = une requête CDS de l'historique complet 1940-année dernière (environ 40 s mesurées, une requête à la fois), ajustement GEV, enregistrement aux paliers choisis,
fichier journalier temporaire supprimé aussitôt. Les mailles déjà en cache sont sautées : relancer reprend où l'on s'est arrêté.
Limites : un travail de plusieurs heures ou jours ; l'hébergement peut mettre l'application en veille ou la redémarrer (le cache enregistré aux paliers n'est pas perdu : relancer).
NON testé en réel (réseau bloqué) : tests avec faux Earth Engine / faux CDS.
"""
from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np

from . import eventgust as eg
from . import wind

STEP = 0.25
BUFFER_M = 15000
CONTINENTS = {                                   # boîtes (sud, ouest, nord, est) : la sélection des mailles terrestres retire la mer ; débordements voisins possibles
    "Europe": (34.0, -25.0, 72.0, 45.0),
    "Afrique": (-35.0, -20.0, 38.0, 52.0),
    "Asie": (-11.0, 25.0, 78.0, 180.0),
    "Amérique du Nord": (7.0, -170.0, 84.0, -50.0),
    "Amérique du Sud": (-56.0, -82.0, 13.0, -34.0),
    "Océanie": (-48.0, 110.0, 0.0, 180.0),
}


def grid(bbox) -> list:
    """Centres des mailles de 0,25° dans la boîte (sud, ouest, nord, est) ; antiméridien admis (ouest > est)."""
    s, w, n, e = (float(v) for v in bbox)
    lats = np.arange(np.ceil(s / STEP) * STEP, n + 1e-9, STEP)
    if w <= e:
        lons = np.arange(np.ceil(w / STEP) * STEP, e + 1e-9, STEP)
    else:
        lons = np.concatenate([np.arange(np.ceil(w / STEP) * STEP, 180 + 1e-9, STEP), np.arange(-180, e + 1e-9, STEP)])
    return [wind.cell_of(float(la), float(lo)) for la in lats for lo in lons if abs(la) <= 90]


def land_cells(ee, per, max_cells: int = 60000) -> tuple:
    """Mailles terrestres du périmètre (pays ou boîte) : ``(liste de (lat, lon), tronquée ?)``."""
    lsib = ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017")
    if per.bbox is None:
        fc = lsib.filter(ee.Filter.inList("country_na", list(per.countries)))
        region = fc.geometry().buffer(BUFFER_M, 2000)
        b = region.bounds().getInfo()["coordinates"][0]
        bbox = (min(p[1] for p in b), min(p[0] for p in b), max(p[1] for p in b), max(p[0] for p in b))
    else:
        bbox = per.bbox
        s, w, n, e = bbox
        rect = ee.Geometry.Rectangle([w, s, e, n], None, False) if w <= e else None
        region = (lsib.filterBounds(rect) if rect is not None else lsib).geometry().buffer(BUFFER_M, 2000)
    cand = list(dict.fromkeys(grid(bbox)))
    keep = []
    for a in range(0, len(cand), 2000):
        part = cand[a:a + 2000]
        pts = [ee.Feature(ee.Geometry.Point([float(lo), float(la)]), {"i": a + k}) for k, (la, lo) in enumerate(part)]
        res = ee.FeatureCollection(pts).filterBounds(region).getInfo()
        keep += [int(f["properties"]["i"]) for f in res.get("features", [])]
    cells = [cand[i] for i in sorted(keep)]
    return cells[:max_cells], len(cells) > max_cells


_LOCK = threading.Lock()
_STOP = threading.Event()
_JOB: dict = {"running": False, "lines": [], "total": 0, "done": 0, "skipped": 0, "errors": 0, "started": None}


def state() -> dict:
    with _LOCK:
        d = dict(_JOB)
        d["lines"] = list(_JOB["lines"])
        return d


def stop() -> None:
    _STOP.set()


def _log(t: str) -> None:
    with _LOCK:
        _JOB["lines"].append(f"[{time.strftime('%H:%M:%S')}] {t}")


def run(cells, client, cache, step: int = 5, retry_wait_s: float = 120.0, max_total_s: float = 24 * 3600.0, max_retries: int = 20, sleep=None) -> dict:
    """Boucle de calcul séquentielle, reprenable. Renvoie le décompte {calculees, sautees, echecs, restantes}."""
    nap = sleep or (lambda s: _STOP.wait(s))
    ylast = time.localtime().tm_year - 1
    t0 = time.time()
    n = len(cells)
    comp = skip = err = 0
    next_mark = step if step and step > 0 else 101
    for i, c in enumerate(cells):
        if _STOP.is_set() or time.time() - t0 > max_total_s:
            break
        if cache.lookup(c) is not None:
            skip += 1
        else:
            tries = 0
            while True:
                try:
                    got = wind.ensure_cells([c], eg.Y0, ylast, client, budget_s=300.0)
                except Exception as e:                                   # noqa: BLE001
                    got = {"done": [], "pending": [], "errors": {c: f"{type(e).__name__}: {str(e)[:100]}"}, "queue_full": False}
                if got["done"]:
                    p = wind.cell_path(c, eg.Y0, ylast)
                    par = eg.fit_cell(wind.load_daily(p))
                    p.unlink(missing_ok=True)
                    if par is not None:
                        cache.put(c, *par)
                        comp += 1
                    else:
                        err += 1
                        _log(f"Maille {c[0]:+.2f};{c[1]:+.2f} : moins de 30 années exploitables, ignorée.")
                    break
                if got["errors"]:
                    err += 1
                    _log(f"Maille {c[0]:+.2f};{c[1]:+.2f} : échec : {str(got['errors'][c])[:140]}")
                    break
                tries += 1                                               # file Copernicus pleine : on attend puis on réessaie la même maille
                if tries > max_retries or _STOP.is_set() or time.time() - t0 > max_total_s:
                    break
                _log(f"File Copernicus saturée : nouvelle tentative dans {int(retry_wait_s)} s ({tries}/{max_retries}).")
                nap(retry_wait_s)
            if tries > max_retries:
                _log("Trop de tentatives sans succès : arrêt (relancez plus tard).")
                break
        pct = 100.0 * (i + 1) / max(1, n)
        if pct >= next_mark:
            cache.flush()
            while next_mark <= pct:
                next_mark += step
        with _LOCK:
            _JOB.update(done=i + 1, skipped=skip, errors=err)
    cache.flush()
    return {"calculees": comp, "sautees": skip, "echecs": err, "restantes": max(0, n - comp - skip - err)}


def start(cells, client, cache, step: int = 5, retry_wait_s: float = 120.0, max_total_s: float = 24 * 3600.0) -> bool:
    with _LOCK:
        if _JOB["running"]:
            return False
        _JOB.update(running=True, lines=[], total=len(cells), done=0, skipped=0, errors=0, started=time.time())
    _STOP.clear()

    def work() -> None:
        try:
            _log(f"Démarrage : {len(cells)} mailles.")
            r = run(cells, client, cache, step, retry_wait_s, max_total_s)
            _log(f"Terminé : {r['calculees']} calculées, {r['sautees']} déjà en cache, {r['echecs']} en échec, {r['restantes']} restantes."
                 + (f" Dernière erreur d'enregistrement : {cache.last_error}" if cache.last_error else ""))
        except Exception as e:                                           # noqa: BLE001
            _log(f"Erreur : {type(e).__name__}: {str(e)[:300]}")
        finally:
            with _LOCK:
                _JOB["running"] = False

    threading.Thread(target=work, daemon=True).start()
    return True
