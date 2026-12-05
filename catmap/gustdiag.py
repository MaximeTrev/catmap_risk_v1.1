"""Diagnostic du jeu Copernicus « derived-era5-single-levels-daily-statistics » pour la rafale (étape 1 du précalcul mondial des périodes de retour).

Quatre essais, tous via la clé ``CDSAPI_KEY`` des secrets (jamais affichée) :
  A. une journée, petite zone (Bretagne) : quelle valeur d'option « maximum » est acceptée, contenu du fichier, durée ;
  B. la même journée sans zone (monde) : taille, durée ;
  C. comparaison avec la série ponctuelle déjà utilisée (jeu « timeseries ») à la maille de Brest ;
  D. (facultatif) un mois entier, zone Europe : durée, pour estimer les ~1 020 requêtes mensuelles 1940-2025.
Lecture des netCDF par h5netcdf (déjà dans requirements.txt), sans xarray. NON testé en réel (réseau bloqué) : tests avec client factice.
"""
from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import wind

DATASET = "derived-era5-single-levels-daily-statistics"
VAR = wind.GUST_VAR
MAX_OPTIONS = ("daily_maximum", "maximum", "daily_max")
DAY = ("2023", "11", "02")                                   # tempête Ciarán
BREST = (48.5, -4.5)
TOL_MS = 0.2
COORD_NAMES = ("latitude", "longitude", "lat", "lon", "time", "valid_time", "date", "number", "expver")


def build_request(stat: str, year: str, month: str, days: list, area: Optional[list] = None) -> dict:
    r = {"product_type": "reanalysis", "variable": [VAR], "year": year, "month": [month], "day": list(days),
         "daily_statistic": stat, "time_zone": "utc+00:00", "frequency": "1_hourly"}
    if area:
        r["area"] = list(area)                                # [N, O, S, E]
    return r


def read_nc(data: bytes, tmp: Path) -> dict:
    """{nom: (dims, tableau)} d'un netCDF (éventuellement zippé)."""
    import h5netcdf
    if data[:2] == b"PK":
        z = zipfile.ZipFile(io.BytesIO(data))
        names = [n for n in z.namelist() if n.endswith(".nc")]
        data = z.read(names[0])
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(data)
    out = {}
    try:
        with h5netcdf.File(str(tmp), "r") as f:
            for k, v in f.variables.items():
                out[k] = (tuple(v.dimensions), np.asarray(v[...], dtype="float64") if v.dtype.kind in "fiu" else None)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def main_var(content: dict) -> Optional[str]:
    """Variable de rafale : la première qui n'est pas une coordonnée et a au moins 2 dimensions."""
    for k, (dims, arr) in content.items():
        if k not in COORD_NAMES and arr is not None and len(dims) >= 2:
            return k
    return None


def nearest_value(content: dict, name: str, lat: float, lon: float) -> Optional[float]:
    dims, arr = content[name]
    la = next((k for k in ("latitude", "lat") if k in content), None)
    lo = next((k for k in ("longitude", "lon") if k in content), None)
    if la is None or lo is None:
        return None
    lats, lons = content[la][1], content[lo][1]
    lon0 = ((lon + 180) % 360) - 180
    lons_n = ((lons + 180) % 360) - 180
    i, j = int(np.argmin(np.abs(lats - lat))), int(np.argmin(np.abs(lons_n - lon0)))
    ia, ja = dims.index(la), dims.index(lo)
    idx = [0] * arr.ndim
    idx[ia], idx[ja] = i, j
    return float(arr[tuple(idx)])


def _get(client, request: dict, tmp: Path):
    t = time.time()
    try:
        out = client.retrieve(DATASET, request, str(tmp))
        p = Path(str(out)) if out is not None and Path(str(out)).exists() else tmp
        data = p.read_bytes()
        p.unlink(missing_ok=True)
        return data, time.time() - t, None
    except Exception as e:                                    # noqa: BLE001
        return None, time.time() - t, f"{type(e).__name__}: {str(e)[:400]}"


def run(client, log: Callable[[str], None], tmp_dir: Path, month_test: bool = False, world_test: bool = False) -> dict:
    """Exécute les essais ; ``log`` reçoit chaque ligne. Renvoie un résumé {option, zone_ok, secondes_jour, secondes_mois, ecart_ms}."""
    tmp_dir = Path(tmp_dir)
    res: dict = {"option": None, "zone_ok": None, "secondes_jour": None, "secondes_mois": None, "ecart_ms": None}
    log("A. une journée, Bretagne (zone 50 / -6 / 47 / -1)")
    ds = None
    name = None
    for stat in MAX_OPTIONS:
        data, dt, err = _get(client, build_request(stat, *DAY[:2], [DAY[2]], [50, -6, 47, -1]), tmp_dir / "a.dat")
        log(f"   option '{stat}' : " + (f"refusée — {err}" if err else f"acceptée en {dt:.0f} s, {len(data) / 1e3:.0f} ko"))
        if data:
            res["option"], res["zone_ok"], res["secondes_jour"] = stat, True, round(dt, 1)
            try:
                ds = read_nc(data, tmp_dir / "a.nc")
            except Exception as e:                            # noqa: BLE001
                log(f"   lecture du fichier impossible : {type(e).__name__}: {str(e)[:300]}")
            break
    if not res["option"]:
        log("   → aucune option « maximum » acceptée avec zone. Essai sans zone (étape B) avec la première option.")
    elif ds is not None:
        name = main_var(ds)
        log("   variables : " + ", ".join(f"{k}{ds[k][0]}" + (f"{ds[k][1].shape}" if ds[k][1] is not None else "") for k in ds))
        if name:
            a = ds[name][1]
            log(f"   rafale max sur la zone : {np.nanmax(a):.1f} m/s ; valeurs manquantes : {int(np.isnan(a).sum())}")
    log("C. comparaison avec le jeu « timeseries » (maille de Brest, 2 novembre 2023)")
    try:
        s = wind.fetch_daily(client, BREST[0], BREST[1], 2023, 2023, tmp_dir / "cache")
        ref = float(s[s.index == "2023-11-02"].iloc[0])
        if ds is not None and name:
            x = nearest_value(ds, name, *BREST)
            if x is None:
                log("   coordonnées introuvables dans le fichier.")
            else:
                res["ecart_ms"] = round(x - ref, 2)
                log(f"   timeseries : {ref:.2f} m/s ; statistiques journalières : {x:.2f} m/s ; écart : {x - ref:+.2f} m/s")
                log("   " + ("accord correct." if abs(x - ref) <= TOL_MS else f"écart > {TOL_MS} m/s : décalage horaire ou source différente, ne pas mélanger les deux."))
        else:
            log(f"   timeseries : {ref:.2f} m/s ; pas de valeur du jeu journalier à comparer.")
    except Exception as e:                                    # noqa: BLE001
        log(f"   comparaison impossible : {type(e).__name__}: {str(e)[:300]}")
    if month_test and res["option"]:
        log("D. un mois entier, zone Europe (72 / -25 / 34 / 45)")
        data, dt, err = _get(client, build_request(res["option"], "2023", "11", [f"{d:02d}" for d in range(1, 31)], [72, -25, 34, 45]), tmp_dir / "d.dat")
        log("   " + (f"refusée — {err}" if err else f"{dt:.0f} s, {len(data) / 1e6:.1f} Mo"))
        if not err:
            res["secondes_mois"] = round(dt, 1)
            log(f"   extrapolation : 1 020 requêtes mensuelles × {dt:.0f} s ≈ {1020 * dt / 3600:.0f} h par zone si séquentielles")
    if not world_test and not res["option"]:
        world_test = True                                     # sans option valable avec zone, on tente le monde
    if world_test:
        log("B. même journée, monde entier (dernier essai : peut durer plus de 10 minutes)")
        stat = res["option"] or MAX_OPTIONS[0]
        data, dt, err = _get(client, build_request(stat, *DAY[:2], [DAY[2]]), tmp_dir / "b.dat")
        log("   " + (f"refusée — {err}" if err else f"{dt:.0f} s, {len(data) / 1e6:.1f} Mo"))
        if data and res["option"] is None:
            res["option"] = stat
            res["zone_ok"] = False
    else:
        log("B. monde entier : non demandé (case à cocher)")
    return res


# ───────────────────────────── exécution en arrière-plan ─────────────────────────────
# Les requêtes durent des minutes : une exécution dans le script Streamlit est interrompue (rechargement, déconnexion) et sa sortie perdue.
# Le travail tourne donc dans un fil du processus serveur ; l'interface relit ``state()``.
import tempfile
import threading

_LOCK = threading.Lock()
_JOB: dict = {"lines": [], "running": False, "result": None}


def state() -> tuple:
    with _LOCK:
        return list(_JOB["lines"]), bool(_JOB["running"]), _JOB["result"]


def start(client, month_test: bool = False, world_test: bool = False) -> bool:
    """Lance le diagnostic en arrière-plan ; False si un diagnostic est déjà en cours."""
    with _LOCK:
        if _JOB["running"]:
            return False
        _JOB.update(lines=[], running=True, result=None)

    def log(t: str) -> None:
        with _LOCK:
            _JOB["lines"].append(f"[{time.strftime('%H:%M:%S')}] {t}")

    def work() -> None:
        res = None
        try:
            with tempfile.TemporaryDirectory() as td:
                res = run(client, log, Path(td), month_test, world_test)
            log("Terminé.")
        except Exception as e:                                # noqa: BLE001
            log(f"Erreur : {type(e).__name__}: {str(e)[:300]}")
        finally:
            with _LOCK:
                _JOB.update(running=False, result=res)

    threading.Thread(target=work, daemon=True).start()
    return True
