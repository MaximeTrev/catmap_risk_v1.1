"""Facteurs de changement de la rafale en Europe à partir des empreintes de tempêtes hivernales de Severino et al. (2024), fondées sur des modèles CMIP6.

Données (Zenodo, enregistrement 11058585, licence CC-BY 4.0) : ``data-files.zip`` (≈ 1,1 Go) de fichiers HDF5 « hazard » CLIMADA, un par modèle climatique et scénario
(``<modèle>_historical_EU_cmip6_winter_windstorm_hazard.h5``, ``<modèle>_ssp585_…``). Structure lue sur un fichier réel : 552 centroïdes (latitude 31 à 75°, longitude -28,75 à 28,75°),
événements avec date (ordinal de jour) et intensité creuse (rafale en m/s), poids 1/30 par an. Historique ≈ 1980-2010, scénarios ≈ 2070-2100.

Méthode (hypothèses CatMap, à valider) :
1. maxima de rafale par saison hivernale (juillet à juin) et par centroïde, pour chaque modèle, historique et scénario (années sans événement = 0) ;
2. loi de Gumbel ajustée par moments L, niveau de retour à T ans (50 par défaut) ;
3. facteur du modèle = niveau de retour du scénario / niveau de retour historique du MÊME modèle (jamais d'un modèle à l'autre) ;
4. facteur central = médiane des modèles, incertitude = quartiles ; au moins ``MIN_MODELS`` modèles.
Le facteur décrit un changement entre ≈ 1995 et ≈ 2085 en SSP5-8.5 : pour d'autres scénarios et horizons, CatMap le met à l'échelle du réchauffement mondial (``climate.pattern_scale``,
hypothèse de linéarité). Couverture : Europe (31-75° N, 28,75° O à 28,75° E seulement). Le changement des tempêtes d'hiver est dominé par la dispersion entre modèles (Severino et al., 2024).
NON testé en réel (réseau et h5py indisponibles ici) : tests sur données synthétiques.
"""
from __future__ import annotations

import datetime as _dt
import io
import re
import time
from typing import Callable, Optional

import numpy as np

RECORD = "11058585"
GAMMA = 0.5772156649015329
MIN_MODELS = 5
RT_DEFAULT = 50
LAT0_NAME = "severino_ssp585_factors"
CACHE_NAME = "gust_cmip6/severino_ssp585_factors.npz"          # nom dans le cache durable : dossier propre au vent CMIP6
_FILE_RE = re.compile(r"^(?P<model>.+?)_(?P<scn>historical|ssp\d{3})_EU_cmip6_winter_windstorm_hazard\.h5$")


def parse_member(filename: str) -> Optional[tuple]:
    """(modèle, scénario) d'un nom de fichier du zip ; ``None`` si le nom n'est pas un fichier CMIP6 (ex. ERA5)."""
    m = _FILE_RE.match(filename.split("/")[-1])
    return (m.group("model"), m.group("scn")) if m else None


# --------------------------------------------------------------------------- lecture d'un fichier hazard
class Hazard:
    """Empreintes d'événements : intensité creuse (événements × centroïdes) + dates et noms."""

    def __init__(self, lat, lon, data, indices, indptr, dates, names):
        self.lat, self.lon = np.asarray(lat, float), np.asarray(lon, float)
        self.data, self.indices, self.indptr = np.asarray(data, float), np.asarray(indices), np.asarray(indptr)
        self.dates, self.names = np.asarray(dates, int), [str(n) for n in names]
        self.n_events, self.n_cent = len(self.dates), len(self.lat)


def read_hazard(fileobj) -> Hazard:
    """Lit un fichier HDF5 CLIMADA (objet fichier ou chemin). Nécessite ``h5py``."""
    import h5py
    with h5py.File(fileobj, "r") as h:
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in h["event_name"][:]]
        return Hazard(h["centroids/lat"][:], h["centroids/lon"][:], h["intensity/data"][:], h["intensity/indices"][:], h["intensity/indptr"][:], h["date"][:], names)


def season_of(ordinal: int) -> int:
    """Saison hivernale d'une date (ordinal de jour) : l'année de juillet à décembre, l'année précédente de janvier à juin."""
    d = _dt.date.fromordinal(int(ordinal))
    return d.year if d.month >= 7 else d.year - 1


def annual_maxima(hz: Hazard) -> np.ndarray:
    """Matrice (saisons × centroïdes) des maxima de rafale par saison hivernale et par membre ; 0 quand aucun événement. Les saisons vont de la première à la dernière observée."""
    seasons = np.array([season_of(d) for d in hz.dates])
    members = np.array([n.rsplit("_", 1)[-1] for n in hz.names])
    s0, s1 = int(seasons.min()), int(seasons.max())
    mem_ids = sorted(set(members))
    out = np.zeros((len(mem_ids) * (s1 - s0 + 1), hz.n_cent))
    for e in range(hz.n_events):
        a, b = hz.indptr[e], hz.indptr[e + 1]
        if b <= a:
            continue
        row = mem_ids.index(members[e]) * (s1 - s0 + 1) + (seasons[e] - s0)
        cols = hz.indices[a:b]
        out[row, cols] = np.maximum(out[row, cols], hz.data[a:b])
    return out


# --------------------------------------------------------------------------- niveaux de retour et facteurs
def gumbel_return_level(am: np.ndarray, T: float = RT_DEFAULT) -> np.ndarray:
    """Niveau de retour à T ans par centroïde (colonnes), loi de Gumbel ajustée par moments L sur les lignes (années). NaN si moins de 10 années ou dispersion nulle."""
    am = np.asarray(am, float)
    n = am.shape[0]
    res = np.full(am.shape[1], np.nan)
    if n < 10:
        return res
    x = np.sort(am, axis=0)
    i = np.arange(n)[:, None]
    l1 = x.mean(axis=0)
    b1 = (i * x).sum(axis=0) / (n * (n - 1))
    l2 = 2 * b1 - l1
    ok = l2 > 1e-9
    scale = np.where(ok, l2 / np.log(2.0), np.nan)
    loc = l1 - GAMMA * scale
    return loc - scale * np.log(-np.log(1.0 - 1.0 / T))


def model_factor(hist: Hazard, fut: Hazard, T: float = RT_DEFAULT, min_level: float = 5.0) -> np.ndarray:
    """Facteur par centroïde d'un modèle : niveau de retour futur / historique (même grille exigée). NaN là où le niveau historique est < ``min_level`` m/s."""
    if hist.n_cent != fut.n_cent or not np.allclose(hist.lat, fut.lat) or not np.allclose(hist.lon, fut.lon):
        raise ValueError("grilles différentes entre historique et scénario")
    rh, rf = gumbel_return_level(annual_maxima(hist), T), gumbel_return_level(annual_maxima(fut), T)
    with np.errstate(all="ignore"):
        f = np.where(rh >= min_level, rf / rh, np.nan)
    return f


def aggregate(factors: list, lat, lon) -> dict:
    """Médiane et quartiles des facteurs des modèles (une ligne par modèle) ; NaN si moins de ``MIN_MODELS`` modèles valides au centroïde."""
    a = np.vstack(factors)
    n = np.isfinite(a).sum(axis=0)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            q25, med, q75 = (np.nanpercentile(a, q, axis=0) for q in (25, 50, 75))
    bad = n < MIN_MODELS
    for arr in (q25, med, q75):
        arr[bad] = np.nan
    return {"lat": np.asarray(lat, float), "lon": np.asarray(lon, float), "q25": q25, "median": med, "q75": q75, "n_models": n}


def encode(fac: dict, meta: Optional[dict] = None) -> bytes:
    buf = io.BytesIO()
    extra = {"meta_" + k: np.array(str(v)) for k, v in (meta or {}).items()}
    np.savez_compressed(buf, lat=fac["lat"], lon=fac["lon"], q25=fac["q25"], median=fac["median"], q75=fac["q75"], n_models=fac["n_models"], **extra)
    return buf.getvalue()


def decode(raw: bytes) -> dict:
    z = np.load(io.BytesIO(raw), allow_pickle=False)
    d = {k: z[k] for k in ("lat", "lon", "q25", "median", "q75", "n_models")}
    d["meta"] = {k[5:]: str(z[k]) for k in z.files if k.startswith("meta_")}
    return d


def factor_at_points(fac: dict, lat, lon, case: str = "median", max_deg: float = 0.75) -> np.ndarray:
    """Facteur du centroïde le plus proche de chaque point (distance en degrés ≤ ``max_deg``) ; 1,0 (aucun changement) hors couverture ou sans valeur."""
    la, lo = np.asarray(lat, float), np.asarray(lon, float)
    vals = np.asarray(fac[case], float)
    out = np.ones(len(la))
    ok_c = np.isfinite(vals)
    if not ok_c.any():
        return out
    cl, co, cv = fac["lat"][ok_c], fac["lon"][ok_c], vals[ok_c]
    for i in range(len(la)):
        if not (np.isfinite(la[i]) and np.isfinite(lo[i])):
            continue
        d = np.hypot(cl - la[i], (co - lo[i]) * np.cos(np.radians(la[i])))
        j = int(np.argmin(d))
        if d[j] <= max_deg:
            out[i] = cv[j]
    return out


# --------------------------------------------------------------------------- construction depuis le zip Zenodo
class HttpRangeFile:
    """Fichier distant en lecture seule par plages d'octets (utilisable par ``zipfile``) : le zip de 1,1 Go n'est pas téléchargé en entier."""

    def __init__(self, url: str, session=None):
        import requests
        self.s = session or requests
        r = self.s.head(url, allow_redirects=True, timeout=60)
        r.raise_for_status()
        self.size, self.url, self.pos = int(r.headers["Content-Length"]), r.url, 0

    def seekable(self): return True
    def readable(self): return True
    def writable(self): return False
    def tell(self): return self.pos
    def close(self): pass
    closed = False

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}, timeout=180)
        r.raise_for_status()
        self.pos += len(r.content)
        return r.content


def zip_url(session=None) -> str:
    import requests
    meta = (session or requests).get(f"https://zenodo.org/api/records/{RECORD}", timeout=60).json()
    return next(f["links"]["self"] for f in meta["files"] if f["key"].endswith(".zip"))


def build(zf, scenario: str = "ssp585", T: float = RT_DEFAULT, on_model: Optional[Callable[[str, int, int], None]] = None,
          stop: Optional[Callable[[], bool]] = None, read=read_hazard) -> tuple:
    """Facteurs d'un scénario sur tous les modèles qui ont à la fois l'historique et le scénario. ``zf`` : ``zipfile.ZipFile``. Renvoie (agrégat, liste des modèles utilisés, erreurs).
    ``read`` : lecteur de fichier hazard (``read_hazard`` ; remplaçable pour les tests)."""
    members: dict = {}
    for info in zf.infolist():
        pm = parse_member(info.filename)
        if pm:
            members.setdefault(pm[0], {})[pm[1]] = info
    models = sorted(m for m, d in members.items() if "historical" in d and scenario in d)
    factors, used, errors, grid = [], [], {}, None
    for i, m in enumerate(models):
        if stop and stop():
            break
        try:
            hz = {}
            for scn in ("historical", scenario):
                with zf.open(members[m][scn]) as src:
                    hz[scn] = read(io.BytesIO(src.read()))
            f = model_factor(hz["historical"], hz[scenario], T)
            grid = grid or (hz["historical"].lat, hz["historical"].lon)
            if len(f) != len(grid[0]) or not (np.allclose(hz["historical"].lat, grid[0]) and np.allclose(hz["historical"].lon, grid[1])):
                raise ValueError("grille différente des autres modèles (ignoré)")
            factors.append(f)
            used.append(m)
        except Exception as e:                                       # noqa: BLE001
            errors[m] = f"{type(e).__name__}: {str(e)[:120]}"
        if on_model:
            on_model(m, i + 1, len(models))
    if not factors:
        return None, used, errors
    return aggregate(factors, grid[0], grid[1]), used, errors


def _open_zip():
    """Ouvre l'archive Zenodo à distance (lectures par plage HTTP)."""
    return zipfile.ZipFile(HttpRangeFile(zip_url()))


def run_job(job, store, scenario: str = "ssp585", T: float = RT_DEFAULT) -> None:
    """Calcul d'arrière-plan : lit le zip à distance, construit les facteurs, les enregistre dans le cache durable (``gust_cmip6/``). ``job`` : ``jobs.Job``."""
    import zipfile
    job.log("Lecture de l'index du zip Zenodo (sans téléchargement complet)…")
    zf = _open_zip()
    t0 = time.time()

    def tick(m, i, n):
        job.progress(done=i, completed=1)
        job.log(f"Modèle {m} : {i}/{n}")
    job.s["total"] = len([1 for x in zf.infolist() if (parse_member(x.filename) or ("", ""))[1] == scenario])
    fac, used, errors = build(zf, scenario, T, tick, stop=lambda: job.stopping)
    if fac is None:
        job.log("Aucun modèle exploitable : rien n'est enregistré.")
        return
    meta = {"source": f"Severino et al. 2024, Zenodo {RECORD}", "scenario": scenario, "T": T, "models": ",".join(used), "n_models": len(used),
            "method": "Gumbel (moments L) sur maxima par saison hivernale ; facteur = futur/historique par modèle ; médiane et quartiles", "built": time.strftime("%Y-%m-%d")}
    store.put(CACHE_NAME, encode(fac, meta), f"facteurs vent CMIP6 (Severino et al. 2024), {len(used)} modèles")
    job.progress(errors=len(errors))
    job.log(f"Terminé en {int(time.time() - t0)} s : {len(used)} modèles, {len(errors)} en erreur, enregistré dans {CACHE_NAME}."
            + (" Erreurs : " + "; ".join(f"{k}: {v}" for k, v in list(errors.items())[:5]) if errors else ""))


def main(argv=None) -> int:
    """Ligne de commande : ``python -m catmap.climfactors_severino --out facteurs.npz`` (lit le zip à distance, aucun secret)."""
    import argparse
    import zipfile
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="severino_ssp585_factors.npz")
    ap.add_argument("--scenario", default="ssp585")
    ap.add_argument("--T", type=float, default=RT_DEFAULT)
    a, _ = ap.parse_known_args(argv)
    zf = _open_zip()
    fac, used, errors = build(zf, a.scenario, a.T, lambda m, i, n: print(f"{i}/{n} {m}"))
    if fac is None:
        print("Aucun modèle exploitable.", errors)
        return 1
    open(a.out, "wb").write(encode(fac, {"source": f"Severino et al. 2024, Zenodo {RECORD}", "scenario": a.scenario, "T": a.T, "models": ",".join(used)}))
    print("Enregistré :", a.out, "|", len(used), "modèles |", len(errors), "erreurs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
