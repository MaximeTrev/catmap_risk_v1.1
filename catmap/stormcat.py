"""Catalogue d'événements « tempête / ouragan » pour le scénario : recherche par période et périmètre, puis proposition de période et de périmètre.

Cyclones tropicaux : IBTrACS v04r01 (NOAA / NCEI, domaine public).
* jeu Earth Engine ``NOAA/IBTrACS/v4`` (table de points ; couverture annoncée jusqu'au 19/05/2024) ;
* complément récent : fichier CSV « last3years » du NCEI (adresse non vérifiée depuis l'environnement de développement : lecteur tolérant, diagnostic).
Les pistes provisoires (« PROVISIONAL ») sont conservées, les pistes secondaires (« spur ») écartées. Vent : ``USA_WIND`` (moyenne sur 1 min, nœuds) sinon ``WMO_WIND``
(moyenne variable selon l'agence, 1 à 10 min, non harmonisée).

Hypothèse CatMap : le périmètre proposé est l'emprise de la piste élargie d'une marge (3° ≈ 330 km par défaut), de l'ordre du rayon des vents de 34 nœuds ; ce n'est pas
l'enveloppe réelle du vent, que le calcul de l'aléa déterminera.

NON testé en réel : tests sur données synthétiques.
"""
from __future__ import annotations

import io
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from . import cyclones as cy

IBTRACS_EE = "NOAA/IBTrACS/v4"
NCEI_RECENT = ["https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.last3years.list.v04r01.csv"]
BASIN_LABEL = {"NA": "Atlantique Nord", "EP": "Pacifique Nord-Est", "WP": "Pacifique Nord-Ouest", "NI": "océan Indien Nord", "SI": "océan Indien Sud", "SP": "Pacifique Sud",
               "SA": "Atlantique Sud", "MM": "bassins multiples"}
COLS = ["sid", "name", "season", "basin", "time", "lat", "lon", "wind", "pres", "track_type"]


def _num(x):
    return pd.to_numeric(pd.Series(x).replace({" ": np.nan, "": np.nan}), errors="coerce")


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Colonnes sid, name, season, basin, time, lat, lon, wind (nœuds), pres (hPa), track_type ; pistes « spur » écartées, lignes sans position ni date écartées."""
    d = pd.DataFrame({c: df[c] if c in df else np.nan for c in COLS})
    d["time"] = pd.to_datetime(d["time"], errors="coerce")
    for c in ("season", "lat", "lon", "wind", "pres"):
        d[c] = _num(d[c]).to_numpy()
    d["name"] = d["name"].astype(str).str.strip().str.upper().replace({"NAN": "SANS NOM", "NOT_NAMED": "SANS NOM", "": "SANS NOM"})
    d = d[~d["track_type"].astype(str).str.lower().str.contains("spur")]
    d = d.dropna(subset=["time", "lat", "lon", "sid"]).reset_index(drop=True)
    return d


def parse_ncei_csv(text: str) -> pd.DataFrame:
    """CSV IBTrACS du NCEI : deux lignes d'en-tête (noms, puis unités) ; colonnes SID, SEASON, BASIN, NAME, ISO_TIME, LAT, LON, USA_WIND, WMO_WIND, USA_PRES, WMO_PRES, TRACK_TYPE."""
    raw = pd.read_csv(io.StringIO(text), skiprows=[1], low_memory=False, dtype=str)
    up = {c: c.strip().upper() for c in raw.columns}
    raw = raw.rename(columns=up)
    need = {"SID", "ISO_TIME", "LAT", "LON"}
    if not need <= set(raw.columns):
        raise ValueError(f"colonnes IBTrACS manquantes : {sorted(need - set(raw.columns))} ; colonnes lues : {list(raw.columns)[:12]}")
    wind = _num(raw.get("USA_WIND")).fillna(_num(raw.get("WMO_WIND"))) if "USA_WIND" in raw or "WMO_WIND" in raw else np.nan
    pres = _num(raw.get("USA_PRES")).fillna(_num(raw.get("WMO_PRES"))) if "USA_PRES" in raw or "WMO_PRES" in raw else np.nan
    return normalize(pd.DataFrame({"sid": raw["SID"], "name": raw.get("NAME"), "season": raw.get("SEASON"), "basin": raw.get("BASIN"), "time": raw["ISO_TIME"], "lat": raw["LAT"],
                                   "lon": raw["LON"], "wind": wind, "pres": pres, "track_type": raw.get("TRACK_TYPE")}))


def fetch_recent(session=None, urls=NCEI_RECENT) -> tuple[Optional[pd.DataFrame], str]:
    import requests
    s = session or requests
    err = ""
    for u in urls:
        try:
            r = s.get(u, timeout=60)
            if r.status_code != 200:
                err = f"{u} : statut {r.status_code}"
                continue
            return parse_ncei_csv(r.text), u
        except Exception as e:                                  # noqa: BLE001
            err = f"{u} : {type(e).__name__}: {str(e)[:120]}"
    return None, err


def ee_points(ee, y0: int, y1: int) -> pd.DataFrame:
    """Points IBTrACS des saisons y0 à y1 (Earth Engine)."""
    fc = ee.FeatureCollection(IBTRACS_EE).filter(ee.Filter.And(ee.Filter.gte("SEASON", int(y0)), ee.Filter.lte("SEASON", int(y1))))

    def add(f):
        c = f.geometry().coordinates()
        return ee.Feature(None, {"SID": f.get("SID"), "NAME": f.get("NAME"), "SEASON": f.get("SEASON"), "BASIN": f.get("BASIN"), "ISO_TIME": f.get("ISO_TIME"), "USA_WIND": f.get("USA_WIND"),
                                 "WMO_WIND": f.get("WMO_WIND"), "USA_PRES": f.get("USA_PRES"), "WMO_PRES": f.get("WMO_PRES"), "TRACK_TYPE": f.get("TRACK_TYPE"),
                                 "lon": c.get(0), "lat": c.get(1)})
    props = ["SID", "NAME", "SEASON", "BASIN", "ISO_TIME", "USA_WIND", "WMO_WIND", "USA_PRES", "WMO_PRES", "TRACK_TYPE", "lon", "lat"]
    m = fc.map(add)
    arr = {p: m.aggregate_array(p).getInfo() for p in props}
    n = len(arr["SID"])
    d = pd.DataFrame({p: (arr[p] if len(arr[p]) == n else [None] * n) for p in props})
    wind = _num(d["USA_WIND"]).fillna(_num(d["WMO_WIND"]))
    pres = _num(d["USA_PRES"]).fillna(_num(d["WMO_PRES"]))
    return normalize(pd.DataFrame({"sid": d["SID"], "name": d["NAME"], "season": d["SEASON"], "basin": d["BASIN"], "time": d["ISO_TIME"], "lat": d["lat"], "lon": d["lon"],
                                   "wind": wind, "pres": pres, "track_type": d["TRACK_TYPE"]}))


def merge(*tables) -> pd.DataFrame:
    d = pd.concat([t for t in tables if t is not None and len(t)], ignore_index=True)
    if d.empty:
        return pd.DataFrame(columns=COLS)
    return d.drop_duplicates(["sid", "time"]).sort_values(["sid", "time"]).reset_index(drop=True)


def in_box(lat, lon, bbox: tuple) -> np.ndarray:
    s, w, n, e = bbox
    la, lo = np.asarray(lat, float), np.asarray(lon, float)
    in_lon = (lo >= w) & (lo <= e) if w <= e else (lo >= w) | (lo <= e)
    return (la >= s) & (la <= n) & in_lon


def catalogue(points: pd.DataFrame, start: date, end: date, bbox: Optional[tuple] = None, margin_deg: float = 0.0) -> pd.DataFrame:
    """Tempêtes dont la piste a au moins un point dans [début, fin] (et dans la boîte élargie de ``margin_deg`` si un périmètre est donné). Une ligne par tempête."""
    cols = ["sid", "nom", "bassin", "début", "fin", "vent max (nœuds)", "catégorie (Saffir-Simpson)", "pression min (hPa)", "points"]
    if points is None or points.empty:
        return pd.DataFrame(columns=cols)
    t = points[(points["time"].dt.date >= start) & (points["time"].dt.date <= end)]
    if bbox is not None:
        s, w, n, e = bbox
        t = t[in_box(t["lat"], t["lon"], (s - margin_deg, w - margin_deg if w <= e else w, n + margin_deg, e + margin_deg if w <= e else e))]
    rows = []
    for sid, g in points[points["sid"].isin(t["sid"].unique())].groupby("sid"):
        wmax = g["wind"].max()
        rows.append({"sid": sid, "nom": g["name"].iloc[0], "bassin": BASIN_LABEL.get(str(g["basin"].iloc[0]), str(g["basin"].iloc[0])), "début": g["time"].min().date(), "fin": g["time"].max().date(),
                     "vent max (nœuds)": None if pd.isna(wmax) else float(wmax), "catégorie (Saffir-Simpson)": None if pd.isna(wmax) else cy.category_from_wind(float(wmax)),
                     "pression min (hPa)": None if g["pres"].isna().all() else float(g["pres"].min()), "points": int(len(g))})
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values("vent max (nœuds)", ascending=False, na_position="last").reset_index(drop=True)


def track_bbox(lat, lon, margin_deg: float = 3.0) -> tuple:
    """(sud, ouest, nord, est) de la piste élargie de la marge ; si la piste franchit l'antiméridien (étendue > 180°), ouest > est."""
    la, lo = np.asarray(lat, float), np.asarray(lon, float)
    s, n = max(-90.0, la.min() - margin_deg), min(90.0, la.max() + margin_deg)
    if lo.max() - lo.min() > 180:
        l2 = np.where(lo < 0, lo + 360.0, lo)
        w, e = l2.min() - margin_deg, l2.max() + margin_deg
        w, e = (w - 360.0 if w > 180 else w), (e - 360.0 if e > 180 else e)
        return float(s), float(w), float(n), float(e)
    return float(s), float(max(-180.0, lo.min() - margin_deg)), float(n), float(min(180.0, lo.max() + margin_deg))


def suggest(points: pd.DataFrame, sid: str, margin_deg: float = 3.0, pad_days: int = 1) -> dict:
    """Période (premier et dernier point de la piste, ± ``pad_days``) et boîte proposées pour rejouer la tempête."""
    g = points[points["sid"] == sid]
    if g.empty:
        raise ValueError("tempête introuvable dans le catalogue.")
    d0 = (g["time"].min() - pd.Timedelta(days=pad_days)).date()
    d1 = (g["time"].max() + pd.Timedelta(days=pad_days)).date()
    return {"start": d0, "end": d1, "bbox": track_bbox(g["lat"], g["lon"], margin_deg), "name": g["name"].iloc[0], "basin": BASIN_LABEL.get(str(g["basin"].iloc[0]), str(g["basin"].iloc[0]))}


def touched_countries(ee, lat, lon, radius_km: float = 330.0, max_points: int = 400) -> list:
    """Pays (LSIB) à moins de ``radius_km`` de la piste (points sous-échantillonnés régulièrement)."""
    la, lo = np.asarray(lat, float), np.asarray(lon, float)
    if len(la) > max_points:
        idx = np.linspace(0, len(la) - 1, max_points).astype(int)
        la, lo = la[idx], lo[idx]
    geom = ee.Geometry.MultiPoint([[float(x), float(y)] for x, y in zip(lo, la)]).buffer(radius_km * 1000.0)
    return sorted(ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017").filterBounds(geom).aggregate_array("country_na").getInfo())
