"""Pluie d'un événement par maille et période de retour (scénarios d'inondation), calculées dans Earth Engine.

1. **Export unique (option Earth Engine)** : paramètres GEV (position, échelle, forme) de chaque durée (1, 3, 6, 24 h, 7 j), par maille ERA5-Land, ajustés par moments L sur
   les 75 maxima annuels déjà exportés (``rainfall``). Calculés par tuiles (tâches d'export vers ``era5land_gev_t<i>``). Une fois fait, un scénario ne coûte plus que quelques
   calculs d'image : pluie maximale de l'événement par durée sur la période choisie, puis inversion de la GEV → période de retour par maille.
2. **Événement** : maximum, sur la période (fenêtres se terminant dans la période, heure de fin), de la pluie cumulée par durée (``rainfall.part_max_mm``).
3. **Tableau de bord** : répartition des mailles par classe de période de retour, médiane, maximum, classement des pays.

Les formules (gamma de Lanczos, moments L, inversion GEV) sont écrites avec des méthodes d'image (``add``, ``multiply``, ``pow``, ``exp``…) et testées avec un double NumPy qui
imite ces méthodes ; le comportement réel d'Earth Engine (mémoire, ``arraySort``) n'a PAS pu être vérifié (réseau bloqué) : ``diagnose`` compare le résultat à l'ajustement Python.
Limite : les fenêtres comptées se terminent dans la période mais peuvent commencer avant (jusqu'à 7 jours pour la durée de 168 h).
"""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from . import coastalhazard as ch
from . import rainfall as rf
from . import scenario as sc

TileError = ch.TileError
LANCZOS = (0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012,
           9.9843695780195716e-6, 1.5056327351493116e-7)
T_MAX = 10000.0
TILES = [(w, s, w + 90, s + 60) for s in (-90, -30, 30) for w in (-180, -90, 0, 90)]       # 12 tuiles (ouest, sud, est, nord) pour l'export des paramètres
GEV_BANDS = [f"{p}_{b}" for b in rf.BANDS for p in ("loc", "alpha", "k")]
SCALE_M = rf.SCALE_M


def gev_asset(project: str, i: int) -> str:
    return f"{rf.asset_folder(project)}/era5land_gev_t{int(i)}"


# ───────────────────────────── formules (méthodes d'image ou double NumPy) ─────────────────────────────
def lanczos_gamma(x):
    """Γ(1 + x) pour x ≥ −0,5 (approximation de Lanczos, g = 7), avec les seules méthodes add/multiply/pow/exp."""
    g = 7.0
    a = x.multiply(0.0).add(LANCZOS[0])
    for i in range(1, 9):
        a = a.add(x.add(float(i)).pow(-1.0).multiply(LANCZOS[i]))
    t = x.add(g + 0.5)
    return t.pow(x.add(0.5)).multiply(t.multiply(-1.0).exp()).multiply(math.sqrt(2.0 * math.pi)).multiply(a)


def pwm_weights(n: int) -> tuple:
    """Poids des moments pondérés non biaisés b0, b1, b2 appliqués aux n valeurs triées (même formule que ``rainfall.lmoments``)."""
    j = np.arange(1, n + 1, dtype=float)
    return np.ones(n) / n, (j - 1) / (n - 1) / n, (j - 1) * (j - 2) / ((n - 1) * (n - 2)) / n


def gev_from_pwm(b0, b1, b2, k_bounds=rf.K_BOUNDS):
    """(position, échelle, forme) de la GEV (convention de ``rainfall.gev_fit``) à partir des moments pondérés. Maille plate (échelle nulle) : échelle 0, forme 0."""
    l1 = b0
    l2 = b1.multiply(2.0).subtract(b0)
    l3 = b2.multiply(6.0).subtract(b1.multiply(6.0)).add(b0)
    flat = l2.lte(1e-12)
    t3 = l3.divide(l2.max(1e-12)).where(flat, 0.0).clamp(-0.99, 0.99)
    c = t3.add(3.0).pow(-1.0).multiply(2.0).subtract(math.log(2) / math.log(3))
    k = c.multiply(7.8590).add(c.pow(2.0).multiply(2.9554)).clamp(*k_bounds)
    ks = k.where(k.abs().lt(1e-6), 1e-6)
    g = lanczos_gamma(ks)
    alpha = l2.multiply(ks).divide(ks.multiply(-1.0).exp().multiply(0.0).add(1.0).subtract(ks.multiply(-math.log(2.0)).exp()).multiply(g))
    loc = l1.add(alpha.multiply(g.subtract(1.0)).divide(ks))
    return loc.where(flat, l1), alpha.where(flat, 0.0), ks.where(flat, 0.0)


def rp_from_gev(x, loc, alpha, k):
    """Période de retour (années, entre 1 et T_MAX) d'une valeur x : F = exp(−(1 − k(x − ξ)/α)^(1/k)), T = 1/(1 − F). Maille plate : 1 si x ≤ ξ, T_MAX sinon."""
    flat = alpha.lte(1e-9)
    ks = k.where(k.abs().lt(1e-6), 1e-6)
    z = x.subtract(loc).divide(alpha.max(1e-9))
    base = z.multiply(ks).multiply(-1.0).add(1.0)
    over = base.lte(0.0)                                         # au-delà de la borne supérieure (k > 0) : probabilité de dépassement nulle
    y = base.max(1e-12).pow(ks.pow(-1.0))
    f = y.multiply(-1.0).exp()
    t = f.multiply(-1.0).add(1.0).max(1.0 / T_MAX).pow(-1.0)
    t = t.where(over, T_MAX)
    t = t.where(flat, x.subtract(loc).gt(1e-9).multiply(T_MAX - 1.0).add(1.0))
    return t.clamp(1.0, T_MAX)


# ───────────────────────────── Earth Engine ─────────────────────────────
def gev_params_image(ee, project: str, years: list):
    """Image à 15 bandes ``loc_/alpha_/k_<durée>`` : GEV de chaque durée, ajustée en chaque maille sur les maxima annuels (mm). Exige ≥ MIN_YEARS années complètes."""
    if len(years) < rf.MIN_YEARS:
        raise TileError(f"{len(years)} année(s) exportée(s) : minimum {rf.MIN_YEARS}.")
    w = pwm_weights(len(years))
    out = []
    for b in rf.BANDS:
        imgs = [ee.Image(rf.asset_path(project, y)).select(b).divide(float(rf.STORE_FACTOR)) for y in years]
        arr = ee.Image.cat(imgs).toArray().arraySort()
        bb = [arr.arrayDotProduct(ee.Image.constant([float(v) for v in wi]).toArray()).arrayGet([0]) for wi in w]
        loc, al, k = gev_from_pwm(*bb)
        out += [loc.rename(f"loc_{b}"), al.rename(f"alpha_{b}"), k.rename(f"k_{b}")]
    return ee.Image.cat(out)


def submit_gev_export(ee, project: str, years: list) -> list:
    """Lance une tâche d'export par tuile (12) des paramètres GEV vers ``era5land_gev_t<i>`` ; renvoie les descriptions lancées (les tuiles déjà exportées sont ignorées)."""
    kw = rf._export_kwargs(ee)
    names = rf._asset_names(ee, project)
    img = gev_params_image(ee, project, years)
    done = []
    for i, (w, s, e, n) in enumerate(TILES):
        if f"era5land_gev_t{i}" in names:
            continue
        kw2 = dict(kw, region=ee.Geometry.Rectangle([w, s, e, n], None, False))
        desc = f"catmap_gev_t{i}"
        ee.batch.Export.image.toAsset(image=img, description=desc, assetId=gev_asset(project, i), **kw2).start()
        done.append(desc)
    return done


def gev_mosaic(ee, project: str):
    return ee.ImageCollection([ee.Image(gev_asset(project, i)) for i in range(len(TILES))]).mosaic()


def event_max_mm(ee, start: date, end: date):
    """Image à 5 bandes (mm) : pluie cumulée maximale de chaque durée sur la période [début, fin] incluses (fenêtres se terminant dans la période)."""
    s, e = sc.check_period(start, end)
    days = (e - s).days + 1
    t0 = datetime(s.year, s.month, s.day)
    chunks, d = [], 0
    while d < days:
        n = min(5, days - d)
        chunks.append(rf.part_max_mm(ee, t0 + timedelta(days=d), 24 * n))
        d += n
    return ee.ImageCollection.fromImages(chunks).max()


def event_rp_image(ee, project: str, start: date, end: date, duration: Optional[int] = None):
    """Période de retour de l'événement par maille. ``duration`` (h) : une durée ; sinon la plus sévère des 5 durées (maximum des périodes de retour)."""
    gev = gev_mosaic(ee, project)
    x = event_max_mm(ee, start, end)
    bands = [f"d{duration}h"] if duration else list(rf.BANDS)
    tt = [rp_from_gev(x.select(b), gev.select(f"loc_{b}"), gev.select(f"alpha_{b}"), gev.select(f"k_{b}")).rename(f"T_{b}") for b in bands]
    return ee.Image.cat(tt).reduce(ee.Reducer.max()).rename("T")


def rp_class_image(ee, t):
    """Classe de période de retour 0 à 7 (voir ``scenario.RP_BINS``)."""
    cls = t.multiply(0.0)
    for lo, hi, _ in sc.RP_BINS[1:]:
        cls = cls.add(t.gte(float(lo)))
    return cls.rename("cls")


def dashboard(ee, t, region, scale: int = SCALE_M) -> tuple:
    """(histogramme par classe, résumé, classement des pays) sur ``region`` : réductions côté serveur, sans rapatrier les mailles."""
    cls = rp_class_image(ee, t)
    hist = cls.reduceRegion(ee.Reducer.frequencyHistogram(), region, scale, maxPixels=int(1e13), tileScale=8).getInfo().get("cls", {})
    counts = {int(float(k)): int(v) for k, v in hist.items()}
    h = pd.DataFrame([{"classe": lab, "mailles": counts.get(i, 0)} for i, (_, _, lab) in enumerate(sc.RP_BINS)])
    tot = max(int(h["mailles"].sum()), 1)
    h["part (%)"] = (100.0 * h["mailles"] / tot).round(1)
    st = t.reduceRegion(ee.Reducer.median().combine(ee.Reducer.max(), sharedInputs=True), region, scale, maxPixels=int(1e13), tileScale=8).getInfo()
    top = h[h["mailles"] > 0].iloc[-1] if h["mailles"].sum() else None
    summ = {"n": int(h["mailles"].sum()), "mediane": st.get("T_median"), "maximum": st.get("T_max"), "classe_haute": None if top is None else top["classe"],
            "part_classe_haute": None if top is None else float(top["part (%)"])}
    return h, summ, country_stats(ee, t, region, scale)


def country_stats(ee, t, region, scale: int = SCALE_M) -> pd.DataFrame:
    """Par pays (LSIB) : mailles, score = moyenne de log2(max(T, 1)), médiane, maximum, part des mailles à 10 ans ou plus ; classement décroissant du score."""
    fc = ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017")
    names = fc.aggregate_array("country_na").getInfo()
    nm = ee.List(names)
    fc2 = fc.map(lambda f: f.set("cid", nm.indexOf(f.get("country_na"))))
    cid = fc2.reduceToImage(["cid"], ee.Reducer.first()).rename("cid")
    lg = t.max(1.0).log().divide(math.log(2.0)).rename("lg")
    ge = t.gte(10.0).rename("ge")
    img = ee.Image.cat([cid, lg, t.rename("T"), ge, ee.Image.constant(1).rename("one")])

    def grouped(reducer, band):
        r = img.select([band, "cid"]).reduceRegion(reducer.group(groupField=1, groupName="cid"), region, scale, maxPixels=int(1e13), tileScale=8).getInfo()
        out = {}
        for g in r.get("groups", []):
            key = next(k for k in g if k != "cid")
            out[int(g["cid"])] = g[key]
        return out
    mean_lg, med, mx, share, cnt = (grouped(ee.Reducer.mean(), "lg"), grouped(ee.Reducer.median(), "T"), grouped(ee.Reducer.max(), "T"), grouped(ee.Reducer.mean(), "ge"),
                                    grouped(ee.Reducer.count(), "one"))
    rows = [{"pays": names[i], "mailles": int(cnt.get(i, 0)), "score": round(v, 2), "médiane": round(med.get(i, np.nan), 1), "maximum": round(mx.get(i, np.nan), 1),
             "part ≥ 10 ans (%)": round(100 * share.get(i, 0), 1)} for i, v in mean_lg.items() if i in cnt]
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True) if rows else pd.DataFrame(columns=["pays", "mailles", "score", "médiane", "maximum", "part ≥ 10 ans (%)"])


def diagnose(ee_project: Optional[str], ee_account, project: str, lat: float = 48.2, lon: float = 1.8) -> list:
    """Compare les paramètres GEV exportés (asset) à l'ajustement Python en un lieu, et teste l'inversion en période de retour."""
    rows = []
    try:
        ch.init_ee(ee_project, ee_account)
        ee = ch._ee()
        yrs = rf.available_years(ee, project)
        rows.append({"étape": "années exportées", "ok": len(yrs) >= rf.MIN_YEARS, "détail": f"{len(yrs)} années"})
        names = rf._asset_names(ee, project)
        n_t = sum(1 for i in range(len(TILES)) if f"era5land_gev_t{i}" in names)
        rows.append({"étape": "tuiles de paramètres GEV exportées", "ok": n_t == len(TILES), "détail": f"{n_t} / {len(TILES)}"})
        pt = ee.Geometry.Point([lon, lat])
        stack = rf.maxima_image(ee, project, yrs)
        vals = stack.reduceRegion(ee.Reducer.first(), pt, SCALE_M).getInfo()
        for b in rf.BANDS[:2]:
            x = np.array([[vals[f"{b}_{y}"] / rf.STORE_FACTOR for y in yrs]], float)
            loc, al, k = rf.gev_fit(x)
            rows.append({"étape": f"GEV Python ({b})", "ok": True, "détail": f"position {loc[0]:.2f}, échelle {al[0]:.2f}, forme {k[0]:.3f}"})
            if n_t:
                g = gev_mosaic(ee, project).reduceRegion(ee.Reducer.first(), pt, SCALE_M).getInfo()
                ok = all(abs(g.get(f"{p}_{b}", np.nan) - v) < 0.05 * max(1.0, abs(v)) for p, v in (("loc", loc[0]), ("alpha", al[0])))
                rows.append({"étape": f"GEV exportée ({b}) comparée à Python", "ok": bool(ok), "détail": f"position {g.get(f'loc_{b}')}, échelle {g.get(f'alpha_{b}')}, forme {g.get(f'k_{b}')}"})
    except Exception as e:                                       # noqa: BLE001
        rows.append({"étape": "diagnostic", "ok": False, "détail": f"{type(e).__name__}: {str(e)[:200]}"})
    return rows
