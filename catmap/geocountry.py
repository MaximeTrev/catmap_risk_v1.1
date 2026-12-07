"""Pays d'un point (nom anglais LSIB) déduit des coordonnées, via Earth Engine (géographie seulement : polygones LSIB, utilisation non commerciale au regard de l'abonnement).

Les points sont arrondis à 0,05° (≈ 5 km) et dédupliqués : un portefeuille de dizaines de milliers de bâtiments ne coûte que quelques centaines de points distincts par pays. Près d'une
frontière, un point peut être rattaché au pays voisin (erreur de l'ordre de la maille d'arrondi) ; en mer ou hors des polygones, le pays est vide (« inconnu »).
NON testé en réel (réseau bloqué) : tests avec faux Earth Engine.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ROUND = 0.05
BATCH = 400


def country_names(ee, lat, lon, on_batch=None) -> pd.Series:
    """Série des noms de pays (chaîne vide si inconnu), alignée sur ``lat`` / ``lon``."""
    la = pd.to_numeric(pd.Series(lat), errors="coerce").to_numpy(float)
    lo = pd.to_numeric(pd.Series(lon), errors="coerce").to_numpy(float)
    ok = np.isfinite(la) & np.isfinite(lo) & (np.abs(la) <= 90) & (np.abs(lo) <= 180)
    rl, rn = np.round(la / ROUND) * ROUND, np.round(lo / ROUND) * ROUND
    keys = sorted({(round(float(a), 2), round(float(b), 2)) for a, b, k in zip(rl, rn, ok) if k})
    lsib = ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017")
    found: dict = {}
    for a in range(0, len(keys), BATCH):
        part = keys[a:a + BATCH]
        pts = [ee.Feature(ee.Geometry.Point([float(b), float(c)]), {"i": a + k}) for k, (c, b) in enumerate(part)]
        fc = ee.FeatureCollection(pts).map(lambda f: f.set("c", ee.Algorithms.If(lsib.filterBounds(f.geometry()).size().gt(0), lsib.filterBounds(f.geometry()).first().get("country_na"), "")))
        for f in fc.getInfo().get("features", []):
            found[int(f["properties"]["i"])] = str(f["properties"].get("c") or "")
        if on_batch:
            on_batch(min(a + BATCH, len(keys)), len(keys))
    by_key = {k: found.get(i, "") for i, k in enumerate(keys)}
    return pd.Series([by_key.get((round(float(a), 2), round(float(b), 2)), "") if k else "" for a, b, k in zip(rl, rn, ok)])
