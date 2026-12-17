"""Analyse globale : niveau de risque par bâtiment, par aléa et par période de retour, puis niveau « moyen ».

Principe (mêmes règles et mêmes formules pour tous les points, partout dans le monde) :

* **Approche A – classe d'aléa** : l'intensité de l'aléa à la période de retour T (colonnes produites par les autres onglets de « Risques
  climatiques ») est classée de 0 à 3 avec des seuils d'intensité fixes par aléa (type ThinkHazard!, GFDRR).
* **Approche B – classe de dommage** : l'intensité est convertie en taux de dommage par une courbe de vulnérabilité (JRC, Emanuel, lognormale
  sismique, Schmid ou table de l'utilisateur), puis classée de 0 à 3 avec les **mêmes seuils de taux pour tous les aléas**.
  La perte annuelle moyenne (PAM) s'obtient en intégrant le taux de dommage sur la fréquence 1/T.

Aucune connexion réseau : tout le calcul part de colonnes déjà présentes dans le fichier."""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from . import damage as dmg

LEVEL_LABELS = {0: "très faible", 1: "faible", 2: "moyen", 3: "élevé"}      # échelle à 4 niveaux de ThinkHazard! (GFDRR)
LEVEL_COLORS = {0: "#2e7d32", 1: "#fdd835", 2: "#fb8c00", 3: "#c62828"}
RATIO_EDGES_DEFAULT = (0.01, 0.05, 0.15)       # hypothèse CatMap (non sourcée) : taux de dommage délimitant les niveaux 1, 2, 3
RP_GRID_DEFAULT = (10, 50, 100, 200, 500)


@dataclass(frozen=True)
class Hazard:
    key: str
    label: str
    unit: str
    pattern: str                                  # expression régulière avec un groupe = période de retour (ou aucun si indépendant de T)
    edges: tuple                                  # seuils d'intensité des niveaux 1, 2, 3 (approche A)
    presets: dict = field(default_factory=dict)   # {nom du jeu de seuils: seuils} autres que le défaut (sources lues)
    curve_kind: str = "custom"                    # flood | gust | pga | hail | custom
    fixed: bool = False                           # True : indépendant de la période de retour
    prefer: tuple = ()                            # ordre de préférence des suffixes si plusieurs colonnes par T
    refs: tuple = ()                              # clés de références (catmap.references) citées dans l'infobulle des seuils
    note: str = ""


_TH_WIND = (26.0, 30.0, 36.0)
HAZARDS = {
    "debordement": Hazard("debordement", "Débordement", "m", r"^debordement_RP(\d+)_(croise|raw|hydro\w*)$", (0.2, 0.5, 1.0), {"ThinkHazard!": (0.2, 0.5, 1.0)},
                          "flood", prefer=("croise", "raw", "hydro"), refs=("thinkhazard",),
                          note="Hauteur d'eau (m). ThinkHazard! (crue) : 0,2 m puis 0,5 m ; le seuil de 1 m est un choix CatMap."),
    "submersion": Hazard("submersion", "Submersion marine", "m", r"^submersion_RP(\d+)_raw$", (0.2, 0.5, 1.0), {"ThinkHazard!": (0.2, 0.5, 1.0)}, "flood",
                         refs=("thinkhazard",), note="Hauteur d'eau (m). ThinkHazard! (crue côtière) : 0,2 m puis 0,5 m ; le seuil de 1 m est un choix CatMap."),
    "vent": Hazard("vent", "Vent (rafale)", "m/s", r"^vent_RP(\d+)_gust$", (20.0, 28.0, 35.0), {"ThinkHazard!": _TH_WIND, "Beaufort": (25.0, 29.0, 33.0)}, "gust",
                   refs=("thinkhazard", "beaufort"), note="Rafale (m/s). Défaut : classes des cartes CatMap. ThinkHazard! (cyclone) : 26, 30, 36 m/s. "
                   "Beaufort (Met Office) : tempête ≥ 25, tempête violente ≥ 29, ouragan ≥ 33 m/s (échelle définie sur le vent moyen, appliquée ici à la rafale)."),
    "tempete": Hazard("tempete", "Tempête (rafale)", "m/s", r"^tempete_RP(\d+)_gust$", (20.0, 28.0, 35.0), {"ThinkHazard!": _TH_WIND, "Beaufort": (25.0, 29.0, 33.0)}, "gust",
                      refs=("thinkhazard", "beaufort"), note="Rafale (m/s). Mêmes seuils que le vent."),
    "seisme": Hazard("seisme", "Séisme", "g", r"^seisme_RP(\d+)_pga$", (0.08, 0.16, 0.32), {"ThinkHazard!": (0.06, 0.10, 0.12)}, "pga", refs=("thinkhazard",),
                     note="PGA (g). Défaut : classes des cartes CatMap. ThinkHazard! : 0,06 / 0,08 / 0,10 / 0,12 g selon la période de retour (ici réinterprétés en seuils d'intensité)."),
    "grele": Hazard("grele", "Grêle", "événements/an", r"^grele_RP(\d+)_freq$", (0.05, 0.2, 0.5), {}, "hail", refs=("nccs_hail", "ehrensperger_hail"),
                    note="Fréquence annuelle de chute de grêle ≥ 5 cm (et non une taille) : seuils 0,05 / 0,2 / 0,5 par an, soit un événement tous les 20, 5 et 2 ans "
                         "(repère : en Suisse, des grêlons de 5 à 6 cm par km² sont attendus tous les 20 ans). Seuils de CatMap, pas de seuil publié en fréquence."),
    "pluie": Hazard("pluie", "Pluie extrême (24 h)", "mm", r"^pluie_d24h_RP(\d+)_mm$", (50.0, 100.0, 150.0), {}, "none",
                    note="Cumul de pluie sur 24 h (mm) par période de retour (ERA5-Land, ajustement GEV par moments L ; onglet Pluies). Seuils 50 / 100 / 150 mm par jour : choix CatMap, "
                         "non issus d'une source lue, à valider. Pas de fonction de dommage (approche B non appliquée)."),
    "stagnation": Hazard("stagnation", "Stagnation d'eau (ruissellement)", "m", r"^stagnation_d24h_RP(\d+)_hauteur_m$", (0.2, 0.5, 1.0), {"ThinkHazard!": (0.2, 0.5, 1.0)}, "flood",
                         refs=("thinkhazard",), note="Hauteur d'eau de ruissellement (m) à la fin d'une pluie de 24 h par période de retour (onglet Stagnation) : bilan de volume INDICATIF, "
                         "non validé, qui ne retient presque rien là où l'eau s'évacue librement. Seuils 0,2 / 0,5 m de ThinkHazard! (crue) ; 1 m : choix CatMap. Courbe de dommage de "
                         "crue appliquée par hypothèse (à lire avec prudence)."),
    "rga": Hazard("rga", "Retrait-gonflement des argiles", "classe", r"^rga_score_RP(\d+)$", (1.0, 2.0, 3.0), {}, "none",
                  note="Classe d'aléa RGA (0 à 3, plus bonus d'aggravants éventuel) : seuils = les classes elles-mêmes. Pas de fonction de dommage (approche B non appliquée)."),
    "ruissellement": Hazard("ruissellement", "Ruissellement", "classe", r"^(ruissellement_susc_classe)$", (2.0, 3.0, 4.0), {}, "none", fixed=True,
                            note="Classe de susceptibilité 1 à 5, indépendante de la période de retour. Pas de fonction de dommage (approche B non appliquée)."),
}


def default_edges(h: "Hazard", preset: Optional[str], n_classes: int = 4) -> tuple:
    """Seuils par défaut (``n_classes - 1`` valeurs). Avec 4 classes : le jeu choisi (ou le défaut) ; sinon, répartition linéaire entre le premier et le dernier
    seuil du jeu à 4 classes (hypothèse CatMap non sourcée, modifiable)."""
    base = h.presets.get(preset) if preset and preset in h.presets else h.edges
    if n_classes == 4:
        return tuple(base)
    return tuple(float(x) for x in np.linspace(base[0], base[-1], n_classes - 1))


def default_ratio_edges(n_classes: int = 4) -> tuple:
    return RATIO_EDGES_DEFAULT if n_classes == 4 else tuple(float(x) for x in np.linspace(RATIO_EDGES_DEFAULT[0], RATIO_EDGES_DEFAULT[-1], n_classes - 1))


_RAMP = ("#2e7d32", "#fdd835", "#fb8c00", "#c62828")


def level_color(lvl, n_classes: int = 4) -> str:
    """Couleur d'un niveau (0 à n_classes - 1), dégradé vert → rouge ; gris si absent."""
    if lvl is None or not np.isfinite(lvl):
        return "#9e9e9e"
    if n_classes == 4:
        return _RAMP[int(min(3, max(0, round(lvl))))]
    x = min(1.0, max(0.0, lvl / max(1, n_classes - 1))) * 3
    i = min(2, int(x))
    a, b = _RAMP[i], _RAMP[i + 1]
    f = x - i
    ca, cb = [int(a[k:k + 2], 16) for k in (1, 3, 5)], [int(b[k:k + 2], 16) for k in (1, 3, 5)]
    return "#" + "".join(f"{int(round(u + f * (v - u))):02x}" for u, v in zip(ca, cb))


def level_label(lvl, n_classes: int = 4) -> str:
    if n_classes == 4:
        return LEVEL_LABELS[int(min(3, max(0, round(lvl))))]
    return f"niveau {int(round(lvl))} / {n_classes - 1}"


def adopt_columns(base: pd.DataFrame, res: pd.DataFrame) -> list:
    """Copie dans ``base`` les colonnes d'aléa de ``res`` (même nombre de lignes, même ordre) absentes de ``base`` ou vides. Renvoie les noms touchés."""
    if len(res) != len(base):
        return []
    pats = [h.pattern for h in HAZARDS.values()]
    touched = []
    for c in res.columns:
        c = str(c)
        if any(re.match(p, c) for p in pats) or c.endswith("_statut"):
            if res[c].isna().all():
                continue
            if c not in base.columns or base[c].isna().all():
                base[c] = res[c].to_numpy()
                touched.append(c)
    return touched


def _pick(cols: list, h: Hazard) -> Optional[str]:
    """Une colonne par période de retour : préférence selon ``h.prefer`` (suffixe), sinon la première par ordre alphabétique."""
    if not cols:
        return None
    for suf in h.prefer:
        for c in cols:
            if re.search(r"_" + suf + r"\w*$", c):
                return c
    return sorted(cols)[0]


def detect(df: pd.DataFrame) -> dict:
    """``{clé d'aléa: {"rps": {T: colonne}, "fixed": colonne ou None}}`` pour les aléas dont des colonnes existent."""
    found: dict = {}
    for k, h in HAZARDS.items():
        by_rp: dict = {}
        fixed = None
        for c in df.columns:
            m = re.match(h.pattern, str(c))
            if not m:
                continue
            if h.fixed:
                fixed = str(c)
            else:
                by_rp.setdefault(int(m.group(1)), []).append(str(c))
        if h.fixed and fixed:
            found[k] = {"rps": {}, "fixed": fixed}
        elif by_rp:
            found[k] = {"rps": {t: _pick(cs, h) for t, cs in sorted(by_rp.items())}, "fixed": None}
    return found


def merge_columns(base: pd.DataFrame, extra: pd.DataFrame, lat_col: str, lon_col: str, extra_lat: str, extra_lon: str, decimals: int = 5) -> tuple[pd.DataFrame, list]:
    """Ajoute à ``base`` les colonnes d'aléa de ``extra`` absentes de ``base`` (jointure sur lat/lon arrondis). Renvoie (table, colonnes ajoutées)."""
    pats = [h.pattern for h in HAZARDS.values()]
    new = [str(c) for c in extra.columns if str(c) not in base.columns and any(re.match(p, str(c)) for p in pats)]
    if not new:
        return base, []
    k_b = base[lat_col].astype(float).round(decimals).astype(str) + "|" + base[lon_col].astype(float).round(decimals).astype(str)
    e = extra[new].copy()
    e["_k"] = extra[extra_lat].astype(float).round(decimals).astype(str) + "|" + extra[extra_lon].astype(float).round(decimals).astype(str)
    e = e.drop_duplicates("_k").set_index("_k")
    out = base.copy()
    for c in new:
        out[c] = k_b.map(e[c]).to_numpy()
    return out, new


# ───────────────────────────── niveaux ─────────────────────────────
def level_from_edges(values, edges) -> np.ndarray:
    """Niveau 0 à 3 : nombre de seuils atteints (``valeur ≥ seuil``) ; NaN reste NaN."""
    v = np.asarray(values, dtype=float)
    e = np.asarray(sorted(edges), dtype=float)
    lvl = np.zeros(v.shape, dtype=float)
    for t in e:
        lvl += (v >= t)
    return np.where(np.isfinite(v), lvl, np.nan)


def interp_rp(series_by_rp: dict, target: float) -> np.ndarray:
    """Valeur à la période de retour ``target`` : valeur exacte si disponible, sinon interpolation linéaire en ln(T) entre les deux périodes
    encadrantes ; **pas d'extrapolation** (NaN hors de l'intervalle des périodes disponibles)."""
    rps = sorted(series_by_rp)
    if not rps:
        return np.array([])
    n = len(series_by_rp[rps[0]])
    if target in series_by_rp:
        return np.asarray(series_by_rp[target], dtype=float)
    if target < rps[0] or target > rps[-1]:
        return np.full(n, np.nan)
    lo = max(r for r in rps if r < target)
    hi = min(r for r in rps if r > target)
    w = (np.log(target) - np.log(lo)) / (np.log(hi) - np.log(lo))
    a, b = np.asarray(series_by_rp[lo], float), np.asarray(series_by_rp[hi], float)
    return a + w * (b - a)


def aal(ratios_by_rp: dict) -> np.ndarray:
    """Perte annuelle moyenne (en part de la valeur) : intégrale du taux de dommage sur la probabilité annuelle 1/T, entre les périodes fournies
    (la queue au-delà de la plus longue période et le domaine des événements fréquents ne sont pas ajoutés : borne basse)."""
    rps = sorted(ratios_by_rp)
    if len(rps) < 2:
        return np.array([])
    p = np.array([1.0 / r for r in rps])[::-1]
    y = np.column_stack([np.asarray(ratios_by_rp[r], float) for r in rps][::-1])
    return np.trapezoid(y, p, axis=1) if hasattr(np, "trapezoid") else np.trapz(y, p, axis=1)


@dataclass
class Config:
    edges: dict = field(default_factory=dict)             # {clé: (s1, s2, s3)} approche A
    curves: dict = field(default_factory=dict)            # {clé: objet avec .at(x)} approche B
    ratio_edges: tuple = RATIO_EDGES_DEFAULT
    rps: tuple = RP_GRID_DEFAULT
    n_classes: int = 4


def analyse(df: pd.DataFrame, cfg: Config, hazards: Optional[list] = None) -> tuple[pd.DataFrame, dict]:
    """Calcule pour chaque aléa détecté et chaque période de retour de ``cfg.rps`` : l'intensité (interpolée), les niveaux A et B, le taux de dommage ;
    puis les niveaux moyen et maximal sur les aléas. Renvoie (table de nouvelles colonnes alignée sur ``df``, résumé)."""
    det = detect(df)
    keys = [k for k in (hazards or list(det)) if k in det]
    out = pd.DataFrame(index=df.index)
    lvl_a: dict = {}
    lvl_b: dict = {}
    summ = {"aleas": keys, "sans_courbe": [], "sans_seuil": [], "pam": {}}
    for k in keys:
        h, d = HAZARDS[k], det[k]
        edges = cfg.edges.get(k, default_edges(h, None, cfg.n_classes))
        curve = cfg.curves.get(k)
        if curve is None:
            summ["sans_courbe"].append(k)
        series = {t: pd.to_numeric(df[c], errors="coerce").to_numpy(float) for t, c in d["rps"].items()}
        ratios_native = {}
        if curve is not None:
            for t, v in series.items():
                ratios_native[t] = np.asarray(curve.at(v), dtype=float)
        if d["fixed"]:
            v_fixed = pd.to_numeric(df[d["fixed"]], errors="coerce").to_numpy(float)
        for T in cfg.rps:
            v = v_fixed if d["fixed"] else interp_rp(series, T)
            if v.size == 0:
                continue
            out[f"analyse_{k}_RP{T}_intensite"] = v
            la = level_from_edges(v, edges)
            out[f"analyse_{k}_RP{T}_niveau_A"] = la
            lvl_a.setdefault(T, {})[k] = la
            if curve is not None:
                r = np.asarray(curve.at(v), dtype=float)
                out[f"analyse_{k}_RP{T}_taux_dommage"] = r
                lb = level_from_edges(r, cfg.ratio_edges)
                out[f"analyse_{k}_RP{T}_niveau_B"] = lb
                lvl_b.setdefault(T, {})[k] = lb
        if len(ratios_native) >= 2:
            p = aal(ratios_native)
            out[f"analyse_{k}_PAM_taux"] = p
            summ["pam"][k] = float(np.nanmean(p))
    for T in cfg.rps:
        for tag, dic in (("A", lvl_a), ("B", lvl_b)):
            if T in dic and dic[T]:
                m = np.vstack(list(dic[T].values()))
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    out[f"analyse_moyen_RP{T}_niveau_{tag}"] = np.where(np.isfinite(m).any(axis=0), np.nanmean(np.where(np.isfinite(m), m, np.nan), axis=0), np.nan)
                    out[f"analyse_max_RP{T}_niveau_{tag}"] = np.where(np.isfinite(m).any(axis=0), np.nanmax(np.where(np.isfinite(m), m, -1), axis=0), np.nan)
    return out, summ


def radar_values(out: pd.DataFrame, keys: list, T: int, tag: str, row: Optional[int] = None) -> dict:
    """Niveau par aléa pour le radar : moyenne du portefeuille (``row=None``) ou valeur d'un bâtiment (position ``row``)."""
    res = {}
    for k in keys:
        c = f"analyse_{k}_RP{T}_niveau_{tag}"
        if c not in out.columns:
            res[k] = np.nan
            continue
        s = out[c]
        res[k] = float(s.mean(skipna=True)) if row is None else float(s.iloc[row])
    return res


def table_curve(x, ratio):
    """Courbe saisie par l'utilisateur (abscisses croissantes, taux 0 à 1)."""
    return dmg.Curve(x, ratio, "Table saisie")


def radar_values_mask(out: pd.DataFrame, keys: list, T: int, tag: str, mask) -> dict:
    """Niveau moyen par aléa sur un sous-ensemble de bâtiments (masque booléen) : un pays, un groupe."""
    m = np.asarray(mask, dtype=bool)
    res = {}
    for k in keys:
        c = f"analyse_{k}_RP{T}_niveau_{tag}"
        res[k] = float(out[c][m].mean(skipna=True)) if c in out.columns and m.any() else float("nan")
    return res
