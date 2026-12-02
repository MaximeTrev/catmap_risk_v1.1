"""Scénarios d'événements (rejeu historique) : période, périmètre, fenêtre antérieure de saturation, tableau de bord des périodes de retour, pays les plus touchés.

Fonctions pures (testées sans réseau). Les lectures Earth Engine / Copernicus viendront s'y brancher.
Règles : la période de retour d'un événement se lit sur la période choisie seulement ; la saturation du sol est lue au début de la période (ERA5-Land) ou estimée
à partir de la pluie des 5 jours précédents ; le périmètre n'a pas de limite de taille (une sécheresse continentale est possible).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

ANTECEDENT_DAYS = 5
RP_BINS = [(0, 2, "< 2 ans"), (2, 5, "2 à 5"), (5, 10, "5 à 10"), (10, 20, "10 à 20"), (20, 50, "20 à 50"), (50, 100, "50 à 100"), (100, 250, "100 à 250"), (250, np.inf, "> 250")]
MAX_NAMED_COUNTRIES = 10


@dataclass
class Perimeter:
    """Un ou plusieurs pays (codes ISO ou noms), ou une boîte (sud, ouest, nord, est) en degrés, sans limite de taille."""
    countries: list = field(default_factory=list)
    bbox: Optional[tuple] = None

    def validate(self) -> list:
        err = []
        if not self.countries and self.bbox is None:
            return ["périmètre vide : choisissez un ou plusieurs pays, ou dessinez une boîte."]
        if self.countries and self.bbox is not None:
            err.append("choisissez soit des pays, soit une boîte (pas les deux).")
        if self.bbox is not None:
            s, w, n, e = self.bbox
            if not (-90 <= s < n <= 90):
                err.append("latitudes de la boîte invalides (sud < nord, entre −90 et 90).")
            if not (-180 <= w <= 180 and -180 <= e <= 180):
                err.append("longitudes de la boîte hors de −180 à 180.")
        return err

    def contains(self, lat, lon) -> np.ndarray:
        """Masque des points dans la boîte ; boîte à cheval sur l'antiméridien admise (ouest > est). Pour des pays : à résoudre par la géométrie (non géré ici)."""
        la, lo = np.asarray(lat, float), np.asarray(lon, float)
        if self.bbox is None:
            raise ValueError("périmètre par pays : le masque vient de la géométrie des pays.")
        s, w, n, e = self.bbox
        in_lon = (lo >= w) & (lo <= e) if w <= e else (lo >= w) | (lo <= e)
        return (la >= s) & (la <= n) & in_lon


def parse_day(x) -> date:
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    return pd.Timestamp(x).date()


def check_period(start, end) -> tuple[date, date]:
    s, e = parse_day(start), parse_day(end)
    if e < s:
        raise ValueError("la fin de la période précède son début.")
    if e > date.today():
        raise ValueError("la fin de la période est dans le futur.")
    return s, e


def antecedent_window(start, days: int = ANTECEDENT_DAYS) -> tuple[date, date]:
    """Fenêtre de pluie antérieure (par défaut 5 jours juste avant le début de la période) pour estimer la saturation du sol."""
    s = parse_day(start)
    return s - timedelta(days=days), s - timedelta(days=1)


def scs_amc_from_antecedent(p5_mm: float, growing: bool) -> str:
    """Condition d'humidité antérieure SCS (I sec, II moyen, III humide) selon la pluie des 5 jours précédents et la saison de végétation (seuils du SCS / NEH-4)."""
    lo, hi = (36.0, 53.0) if growing else (13.0, 28.0)
    return "I" if p5_mm < lo else ("III" if p5_mm > hi else "II")


# ───────────────────────────── tableau de bord des périodes de retour ─────────────────────────────
def rp_histogram(T) -> pd.DataFrame:
    """Répartition des mailles par classe de période de retour (nombre et part du total des mailles avec valeur)."""
    t = np.asarray(T, float)
    t = t[np.isfinite(t)]
    rows = []
    for lo, hi, lab in RP_BINS:
        n = int(((t >= lo) & (t < hi)).sum())
        rows.append({"classe": lab, "mailles": n, "part (%)": round(100.0 * n / len(t), 1) if len(t) else 0.0})
    return pd.DataFrame(rows)


def rp_summary(T) -> dict:
    """Médiane, maximum et part des mailles dans la classe la plus haute atteinte."""
    t = np.asarray(T, float)
    t = t[np.isfinite(t)]
    if not len(t):
        return {"n": 0}
    h = rp_histogram(t)
    top = h[h["mailles"] > 0].iloc[-1]
    return {"n": int(len(t)), "mediane": float(np.median(t)), "maximum": float(t.max()), "classe_haute": top["classe"], "part_classe_haute": float(top["part (%)"]),
            "mailles_classe_haute": int(top["mailles"])}


def rp_text(T, unit: str = "ans") -> str:
    s = rp_summary(T)
    if not s["n"]:
        return "Aucune maille avec une période de retour sur ce périmètre."
    multi = s["n"] > 1
    txt = f"Période de retour médiane : {s['mediane']:.0f} {unit}. Période la plus haute : {s['maximum']:.0f} {unit}"
    if multi:
        txt += f" (classe « {s['classe_haute']} » : {s['part_classe_haute']:.1f} % des {s['n']} mailles)."
    else:
        txt += "."
    return txt


def country_ranking(T, country) -> pd.DataFrame:
    """Pays les plus touchés : score = moyenne de log2(max(T, 1)) sur les mailles du pays (plus la distribution est orientée vers les hautes périodes, plus le score est haut) ;
    on donne aussi la médiane, le maximum et la part des mailles à 10 ans ou plus. Pays classés par score décroissant."""
    d = pd.DataFrame({"T": np.asarray(T, float), "pays": np.asarray(country, object)})
    d = d[np.isfinite(d["T"]) & d["pays"].notna()]
    if d.empty:
        return pd.DataFrame(columns=["pays", "mailles", "score", "médiane", "maximum", "part ≥ 10 ans (%)"])
    d["lg"] = np.log2(np.maximum(d["T"], 1.0))
    g = d.groupby("pays")
    out = pd.DataFrame({"mailles": g.size(), "score": g["lg"].mean().round(2), "médiane": g["T"].median().round(1), "maximum": g["T"].max().round(1),
                        "part ≥ 10 ans (%)": g["T"].apply(lambda v: round(100.0 * (v >= 10).mean(), 1))}).reset_index()
    return out.sort_values("score", ascending=False).reset_index(drop=True)


def affected_text(countries: list, continents: Optional[list] = None) -> str:
    """Secteurs touchés : continent(s), et pays seulement s'il y en a moins de 10."""
    cs = sorted(set(c for c in countries if c))
    parts = []
    if continents:
        parts.append("Continent(s) : " + ", ".join(sorted(set(continents))))
    if cs and len(cs) < MAX_NAMED_COUNTRIES:
        parts.append("Pays : " + ", ".join(cs))
    elif cs:
        parts.append(f"{len(cs)} pays touchés")
    return " ; ".join(parts) or "Secteurs non identifiés."


RANKING_HELP = ("**Score de gravité par pays** : moyenne, sur les mailles du pays, de log2 de la période de retour (au moins 1 an). Plus la distribution des mailles est orientée "
                "vers les hautes périodes de retour, plus le score est élevé ; un pays est donc d'autant plus touché que beaucoup de mailles dépassent des événements rares.\n\n"
                "**Pourquoi un logarithme** : la période de retour T est l'inverse de la probabilité annuelle de dépassement (p = 1/T) ; elle varie de 2 à plus de 250 ans, de sorte qu'une "
                "moyenne brute serait dominée par quelques mailles extrêmes. Le log2 compte les « doublements » de rareté : passer de 10 à 20 ans pèse autant que de 100 à 200 ans.\n\n"
                "**Hypothèses** : toutes les mailles ont le même poids (maille ERA5-Land de 0,1°, sans pondération par la surface, l'exposition ou la valeur assurée) ; période de retour "
                "bornée à 1 an en bas. **Aucune référence publiée** pour ce score : c'est un choix de CatMap. Le tableau donne aussi la médiane, le maximum et la part des mailles à "
                "10 ans ou plus pour recouper le classement.\n\n"
                "La période de retour est celle de la loi des valeurs extrêmes (GEV) ajustée par moments L sur 1951-2025 (Hosking et al., 1985).")


def ee_region(p: "Perimeter", ee):
    """Région Earth Engine du périmètre : boîte (antiméridien admis par découpage en deux rectangles) ou union des pays (LSIB)."""
    err = p.validate()
    if err:
        raise ValueError(" ".join(err))
    if p.bbox is not None:
        s, w, n, e = p.bbox
        if w <= e:
            return ee.Geometry.Rectangle([w, s, e, n], None, False)
        return ee.Geometry.MultiPolygon([[[w, s], [180, s], [180, n], [w, n]], [[-180, s], [e, s], [e, n], [-180, n]]], None, False)
    fc = ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017").filter(ee.Filter.inList("country_na", list(p.countries)))
    return fc.geometry()
