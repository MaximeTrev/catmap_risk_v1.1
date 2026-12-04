"""Vent d'un événement par maille et période de retour (scénarios tempête / ouragan), calculés dans Earth Engine.

1. **Maxima annuels (export unique)** : vitesse horaire du vent à 10 m, v = √(u² + v²), d'ERA5-Land horaire (``ECMWF/ERA5_LAND/HOURLY``, ≈ 11 km), maximum de chaque mois exporté dans un asset
   (``era5land_wmax_<année>_<mm>``, en cm/s, entier 16 bits) ; le maximum annuel est le maximum des 12 mois. Un mois par tâche : 12 tâches par an, 900 pour 1951-2025.
2. **Paramètres GEV (export unique)** : position, échelle, forme par maille, ajustés par moments L sur les maxima annuels (mêmes formules que la pluie, ``eventrain``), 12 tuiles
   (``era5land_wgev_t<i>``).
3. **Événement** : maximum, sur chaque pas horaire de la période, de la vitesse du vent (enveloppe de l'événement : toutes les heures sont analysées, pas seulement le passage de l'œil),
   puis inversion de la GEV → période de retour par maille.

Limites (à écrire dans l'infobulle) : vent MOYEN horaire instantané, pas de rafale (ERA5-Land n'a pas de bande de rafale) ; maille de 0,1° et ERA5 sous-estiment les vents extrêmes des
cyclones intenses ; pas de vent sur mer (ERA5-Land : terres émergées).

NON testé en réel (réseau bloqué) : tests des parties pures ; ``diagnose`` compare l'asset à l'ajustement Python.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from typing import Callable, Optional

import numpy as np
import pandas as pd

from . import coastalhazard as ch
from . import eventrain as er
from . import rainfall as rf
from . import scenario as sc

TileError = ch.TileError
U, V = "u_component_of_wind_10m", "v_component_of_wind_10m"
BAND = "w10"
STORE = 100.0                                   # cm/s : 655 m/s au maximum en entier 16 bits signé
START_YEAR, END_YEAR = rf.START_YEAR, rf.END_YEAR
DESC_RE = re.compile(r"^catmap_wmax_(\d{4})_(\d{2})$")
NAME_RE = re.compile(r"^era5land_wmax_(\d{4})_(\d{2})$")
GEV_DESC = "catmap_wgev_t{i}"
HELP_LIMITS = ("Vent moyen horaire instantané à 10 m (√(u² + v²)), sans rafale : ERA5-Land n'a pas de bande de rafale. Maille de 0,1° : les vents extrêmes des cyclones intenses sont "
               "sous-estimés. Terres émergées seulement.")


def asset_name(year: int, month: int) -> str:
    return f"era5land_wmax_{int(year)}_{int(month):02d}"


def asset_path(project: str, year: int, month: int) -> str:
    return f"{rf.asset_folder(project)}/{asset_name(year, month)}"


def gev_asset(project: str, i: int) -> str:
    return f"{rf.asset_folder(project)}/era5land_wgev_t{int(i)}"


def month_plan(years) -> list:
    return [(int(y), m) for y in years for m in range(1, 13)]


def month_bounds(year: int, month: int) -> tuple:
    a = datetime(year, month, 1)
    b = datetime(year + (month == 12), 1 if month == 12 else month + 1, 1)
    return a, b


def to_store(x_ms):
    return x_ms.multiply(STORE).round().int16()


def from_store(v: Optional[float]) -> Optional[float]:
    return None if v is None else float(v) / STORE


def complete_years(names: set, years=None) -> list:
    """Années dont les 12 mois sont exportés."""
    have: dict = {}
    for n in names:
        m = NAME_RE.match(n)
        if m:
            have.setdefault(int(m.group(1)), set()).add(int(m.group(2)))
    ys = [y for y, ms in have.items() if len(ms) == 12]
    if years is not None:
        ys = [y for y in ys if y in set(years)]
    return sorted(ys)


# ───────────────────────────── Earth Engine ─────────────────────────────
def speed(img):
    return img.select(U).pow(2).add(img.select(V).pow(2)).sqrt().rename(BAND)


def period_max_ms(ee, t0: datetime, t1: datetime):
    """Vitesse maximale (m/s) sur les pas horaires de [t0, t1[ : enveloppe sur tous les pas de temps."""
    return ee.ImageCollection(rf.ERA5L).filterDate(t0.strftime("%Y-%m-%d"), t1.strftime("%Y-%m-%d")).select([U, V]).map(speed).max().rename(BAND)


def submit_months(ee_project: Optional[str], ee_account, years: list, on_progress: Optional[Callable[[int, int], None]] = None, workers: int = 4) -> list:
    """Une tâche d'export par mois manquant (hors tâche déjà active), dans la limite de la file Earth Engine. Une ligne par année."""
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    project = ee_project or ch.parse_account(ee_account).get("project_id")
    rf.prepare_folder(ee_project, ee_account)
    kw = rf._export_kwargs(ee)
    names = rf._asset_names(ee, project)
    tasks = rf._task_list(ee)
    active = {d for d in (st.get("description") for st in tasks if st.get("state") in rf.ACTIVE) if d}
    budget = max(0, rf.QUEUE_LIMIT - rf.QUEUE_MARGIN - rf._active_count(tasks))
    rows = {y: {"année": y, "résultat": "déjà exporté", "n": 0, "détail": "", "reste": 0} for y in years}
    jobs = []
    for y, m in month_plan(years):
        if asset_name(y, m) in names or f"catmap_wmax_{y}_{m:02d}" in active:
            continue
        jobs.append((y, m))
        rows[y]["résultat"] = "à soumettre"
    for y, m in jobs[budget:]:
        rows[y]["reste"] += 1
    jobs = jobs[:budget]

    def run(job):
        y, m = job
        try:
            a, b = month_bounds(y, m)
            ee.batch.Export.image.toAsset(image=to_store(period_max_ms(ee, a, b)), description=f"catmap_wmax_{y}_{m:02d}", assetId=asset_path(project, y, m), **kw).start()
            return y, True, ""
        except Exception as e:                                  # noqa: BLE001
            return y, False, f"{type(e).__name__}: {str(e)[:200]}"
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for fu in as_completed([pool.submit(run, j) for j in jobs]):
            y, ok, err = fu.result()
            rows[y]["n"] += int(ok)
            if not ok:
                rows[y]["résultat"], rows[y]["détail"] = "ÉCHEC", err
            done += 1
            if on_progress:
                on_progress(done, max(1, len(jobs)))
    for y, r in rows.items():
        if r["résultat"] == "à soumettre":
            r["résultat"] = "soumis" if r["n"] else "en attente de file"
        if r["n"]:
            r["détail"] = r["détail"] or f"{r['n']} mois soumis"
        if r["reste"]:
            r["détail"] += f" ; {r['reste']} mois restent à soumettre (file limitée)"
    return [rows[y] for y in years]


def status(ee_project: Optional[str], ee_account) -> dict:
    """Mois exportés, années complètes, tâches actives et en échec."""
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    project = ee_project or ch.parse_account(ee_account).get("project_id")
    names = rf._asset_names(ee, project)
    months = sum(1 for n in names if NAME_RE.match(n))
    tasks = [st for st in rf._task_list(ee) if DESC_RE.match(st.get("description") or "")]
    failed = {}
    for st in tasks:
        if st.get("state") == "FAILED":
            d = st["description"]
            if asset_name(*map(int, DESC_RE.match(d).groups())) not in names:
                failed[d] = st.get("error_message", "")
    gev = sum(1 for n in names if re.match(r"^era5land_wgev_t\d+$", n))
    return {"mois": months, "annees_completes": complete_years(names), "actives": sum(1 for st in tasks if st.get("state") in rf.ACTIVE), "echecs": failed, "tuiles_gev": gev}


def annual_images(ee, project: str, years: list):
    """Image à une bande par année (m/s) : maximum des 12 mois."""
    out = []
    for y in years:
        mo = ee.ImageCollection([ee.Image(asset_path(project, y, m)).select(0) for m in range(1, 13)]).max()
        out.append(mo.divide(STORE).rename(f"w_{y}"))
    return ee.Image.cat(out)


def gev_params_image(ee, project: str, years: list):
    """Image à 3 bandes ``loc``, ``alpha``, ``k`` : GEV des maxima annuels de vitesse (m/s) en chaque maille. Exige ≥ MIN_YEARS années complètes."""
    if len(years) < rf.MIN_YEARS:
        raise TileError(f"{len(years)} année(s) complète(s) : minimum {rf.MIN_YEARS}.")
    w = er.pwm_weights(len(years))
    arr = annual_images(ee, project, years).toArray().arraySort()
    bb = [arr.arrayDotProduct(ee.Image.constant([float(v) for v in wi]).toArray()).arrayGet([0]) for wi in w]
    loc, al, k = er.gev_from_pwm(*bb)
    return ee.Image.cat([loc.rename("loc"), al.rename("alpha"), k.rename("k")])


def submit_gev_export(ee_project: Optional[str], ee_account, years: list) -> list:
    ch.init_ee(ee_project, ee_account)
    ee = ch._ee()
    project = ee_project or ch.parse_account(ee_account).get("project_id")
    kw = rf._export_kwargs(ee)
    names = rf._asset_names(ee, project)
    img = gev_params_image(ee, project, years)
    done = []
    for i, (w, s, e, n) in enumerate(er.TILES):
        if f"era5land_wgev_t{i}" in names:
            continue
        ee.batch.Export.image.toAsset(image=img, description=GEV_DESC.format(i=i), assetId=gev_asset(project, i), **dict(kw, region=ee.Geometry.Rectangle([w, s, e, n], None, False))).start()
        done.append(GEV_DESC.format(i=i))
    return done


def gev_mosaic(ee, project: str):
    return ee.ImageCollection([ee.Image(gev_asset(project, i)) for i in range(len(er.TILES))]).mosaic()


def event_max_ms(ee, start, end):
    """Vitesse maximale (m/s) du vent horaire à 10 m sur [début, fin] incluses, par maille."""
    s, e = sc.check_period(start, end)
    return period_max_ms(ee, datetime(s.year, s.month, s.day), datetime(e.year, e.month, e.day) + timedelta(days=1))


def event_rp_image(ee, project: str, start, end):
    """Image à 2 bandes : ``V`` (m/s) et ``T`` (période de retour, ans)."""
    gev = gev_mosaic(ee, project)
    x = event_max_ms(ee, start, end)
    t = er.rp_from_gev(x, gev.select("loc"), gev.select("alpha"), gev.select("k")).rename("T")
    return ee.Image.cat([x.rename("V"), t])


def sample_points(ee, df: pd.DataFrame, lat_col: str, lon_col: str, project: str, start, end, chunk: int = 500) -> pd.DataFrame:
    """Vitesse maximale du vent (m/s) et période de retour de l'événement aux points (valeur de la maille ERA5-Land)."""
    img = event_rp_image(ee, project, start, end)
    out = df.copy().reset_index(drop=True)
    lat = pd.to_numeric(out[lat_col], errors="coerce").to_numpy(float)
    lon = pd.to_numeric(out[lon_col], errors="coerce").to_numpy(float)
    v, t = np.full(len(out), np.nan), np.full(len(out), np.nan)
    idx = [i for i in range(len(out)) if np.isfinite(lat[i]) and np.isfinite(lon[i]) and abs(lat[i]) <= 90 and abs(lon[i]) <= 180]
    for a in range(0, len(idx), chunk):
        sub = idx[a:a + chunk]
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(lon[i]), float(lat[i])]), {"k": int(i)}) for i in sub])
        res = img.reduceRegions(fc, ee.Reducer.first(), scale=rf.SCALE_M).getInfo()
        for f in res.get("features", []):
            pr = f.get("properties", {})
            i = int(pr["k"])
            v[i] = np.nan if pr.get("V") is None else float(pr["V"])
            t[i] = np.nan if pr.get("T") is None else float(pr["T"])
    out["scenario_vent_max_ms"] = np.round(v, 2)
    out["scenario_vent_T"] = np.round(t, 1)
    out["scenario_vent_statut"] = np.where(np.isfinite(v), "ok", "hors terre ou hors couverture (ERA5-Land sans valeur)")
    return out


def diagnose(ee_project: Optional[str], ee_account, lat: float = 48.2, lon: float = 1.8) -> list:
    """Teste l'accès aux bandes de vent, l'état des exports et compare la GEV de l'asset à l'ajustement Python en un lieu (si les exports sont faits)."""
    rows = []

    def add(step, ok, detail=""):
        rows.append({"étape": step, "ok": bool(ok), "détail": detail})
    try:
        ch.init_ee(ee_project, ee_account)
        ee = ch._ee()
        project = ee_project or ch.parse_account(ee_account).get("project_id")
        bands = ee.ImageCollection(rf.ERA5L).first().bandNames().getInfo()
        add("bandes de vent ERA5-Land", U in bands and V in bands, f"{U} et {V} " + ("présentes" if U in bands and V in bands else "absentes") + " ; bande de rafale : " + ("oui" if any("gust" in b for b in bands) else "non"))
        pt = ee.Geometry.Point([lon, lat])
        x = period_max_ms(ee, datetime(2020, 2, 1), datetime(2020, 3, 1)).reduceRegion(ee.Reducer.first(), pt, rf.SCALE_M).getInfo().get(BAND)
        add("vent maximal février 2020 (point d'essai)", x is not None, f"{x:.1f} m/s" if x is not None else "aucune valeur")
        st = status(ee_project, ee_account)
        add("exports mensuels", len(st["annees_completes"]) >= rf.MIN_YEARS, f"{st['mois']} mois, {len(st['annees_completes'])} années complètes, {st['actives']} tâches actives, {len(st['echecs'])} en échec")
        add("tuiles GEV", st["tuiles_gev"] == len(er.TILES), f"{st['tuiles_gev']} / {len(er.TILES)}")
        if len(st["annees_completes"]) >= rf.MIN_YEARS:
            ys = st["annees_completes"]
            vals = annual_images(ee, project, ys).reduceRegion(ee.Reducer.first(), pt, rf.SCALE_M).getInfo()
            ser = np.array([vals.get(f"w_{y}") for y in ys], float)
            if np.all(np.isfinite(ser)):
                loc, al, k = (float(a[0]) for a in rf.gev_fit(ser[None, :]))
                add("maxima annuels au point d'essai", True, f"{len(ys)} ans ; moyenne {ser.mean():.1f} m/s ; GEV Python : loc {loc:.2f}, alpha {al:.2f}, k {k:.3f}")
                if st["tuiles_gev"] == len(er.TILES):
                    g = gev_mosaic(ee, project).reduceRegion(ee.Reducer.first(), pt, rf.SCALE_M).getInfo()
                    add("GEV de l'asset = ajustement Python", abs(g.get("loc", np.nan) - loc) < 0.05 and abs(g.get("alpha", np.nan) - al) < 0.05, f"asset : loc {g.get('loc')}, alpha {g.get('alpha')}, k {g.get('k')}")
            else:
                add("maxima annuels au point d'essai", False, "valeurs manquantes (point en mer ?)")
    except Exception as e:                                      # noqa: BLE001
        add("diagnostic vent", False, f"{type(e).__name__}: {str(e)[:200]}")
    return rows
