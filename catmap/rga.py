"""Risque RGA (retrait-gonflement des argiles) : ajustement d'un score ordinal sur la carte d'exposition du BRGM, puis application à n'importe quel point du monde.

Données brutes : ``data/drought/rga_points.json`` (un point par ligne : argile OpenLandMap et SoilGrids, part d'arbres, pente, classe BRGM 0 à 3, niveaux de sécheresse par indice,
indicateur et période de retour). Rien n'est enregistré du modèle : il est réajusté (en quelques secondes) selon les choix de l'utilisateur.

Modèle : régression logistique ordinale (odds proportionnels) P(classe ≤ j) = σ(θj − Xβ), X = argile (%), sévérité de la sécheresse pour la période de retour choisie,
et (option) pente forte / arbre à proximité. Seuils : ceux de l'ajustement, ou ceux qui reproduisent les parts de chaque classe BRGM (« typologie »).
Validation : blocs spatiaux de 1° (5 plis) pour éviter qu'un point voisin d'un point d'apprentissage gonfle la qualité.
Option « ajout » : le score vaut classe + 0,2 (pente forte) + 0,3 (arbre) si la classe est > 0 ; classe 0 reste 0. Valeurs fixes (hypothèses CatMap).
Option « sans calibrage BRGM » : la susceptibilité est la classe d'argile par seuils (repères USDA ou calibrage).
Nomenclature : SUSCEPTIBILITÉ (argile, calée ou non sur le BRGM) × ALÉA (sécheresse : SSWI de niveau, classes modérée −1, sévère −1,5, extrême −2) = RISQUE RGA (minimum des deux),
puis facteurs aggravants (pente, arbre) en ajout. La susceptibilité est ajustée sur l'argile seule : la sécheresse ne se valide pas sur une carte de géologie.

NON testé en réel (réseau bloqué) : testé sur données synthétiques.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import drought as dg

POINTS_FILE = Path(__file__).resolve().parent.parent / "data" / "drought" / "rga_points.json"
POINTS_LEGACY = Path(__file__).resolve().parent.parent / "data" / "rga_points.json"      # ancien emplacement
NCLS = 4
BONUS = {"pente": 0.2, "arbre": 0.3}
DROUGHT_LEVEL_MODERATE = -1.0                     # SSWI ≤ −1 : sécheresse modérée (McKee et al., 1993 ; Vidal et al., 2010)
POINT_COLS = ["lat", "lon", "clay_ol", "clay_sg", "tree", "slope", "classe", "cell"]
CFG = {"depth": "deep", "k": 3, "pct": 20.0, "window": 12, "tree_radius_m": 15.0, "reference": "1951-2025"}
AGG_MODES = {"none": "Aucun", "add": "Ajout au niveau (+0,2 pente, +0,3 arbre)", "fit": "Dans l'ajustement (variables du modèle)"}
ALEA_THR = (-1.0, -1.5, -2.0)                     # SSWI de niveau : modérée, sévère, extrême (classes de McKee et al., 1993)
ALEA_LABELS = {0: "aucun", 1: "modéré", 2: "sévère", 3: "extrême"}
SUSC_MODES = {"fit": "Calibrée sur la carte du BRGM", "nofit": "Sans calibrage BRGM (seuils d'argile)"}
AGG_CHOICES = {"none": "Aucun", "slope": "Pente seule (+0,2)", "tree": "Arbres seuls (+0,3)", "both": "Pente et arbres (+0,2 et +0,3)"}
CUT_MODES = {"parts": "Proportions des classes BRGM", "fit": "Seuils de l'ajustement"}


# ───────────────────────────── fichier de points ─────────────────────────────
def drought_columns() -> list:
    return [dg.col(ind, idx, T) for ind in dg.INDICATORS for idx in dg.INDEXES for T in dg.rf.RETURN_PERIODS]


def save_points_bytes(df: pd.DataFrame) -> bytes:
    cols = [c for c in POINT_COLS + drought_columns() if c in df.columns]
    data = []
    for row in df[cols].itertuples(index=False):
        data.append([None if (isinstance(v, float) and not np.isfinite(v)) or v is None else (round(float(v), 4) if not isinstance(v, str) else v) for v in row])
    return json.dumps({"version": 1, "config": CFG, "columns": cols, "data": data}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def load_points_bytes(raw: bytes, name: str = "") -> tuple[pd.DataFrame, dict]:
    """Lit un rga_points.json ou un CSV de points (lat, lon, clay_ol, clay_sg, classe, éventuellement tree, slope). Message clair pour un autre fichier."""
    import io
    if name.lower().endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding="utf-8-sig")
        miss = [c for c in ("lat", "lon", "clay_ol", "clay_sg", "classe") if c not in df.columns]
        if miss:
            raise ValueError("colonnes manquantes dans le CSV : " + ", ".join(miss))
        for c in ("tree", "slope"):
            if c not in df:
                df[c] = np.nan
        for c in df.columns:
            if c != "cell":
                df[c] = pd.to_numeric(df[c], errors="coerce")
        return df, {}
    obj = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(obj, dict) or "data" not in obj or "columns" not in obj:
        if isinstance(obj, dict) and "sources" in obj:
            raise ValueError("ce fichier est la table des seuils d'argile (clay_calibration.json), qui ne contient pas les points. Il faut le fichier rga_points.json, "
                             "ou le CSV « clay_calibration_points.csv » de l'ancienne version.")
        raise ValueError("format non reconnu (attendu : rga_points.json ou CSV de points).")
    df = pd.DataFrame(obj["data"], columns=obj["columns"])
    for c in df.columns:
        if c != "cell":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df, obj.get("config", {})


def points_path() -> Path:
    """Fichier de points existant (data/drought/ d'abord, puis l'ancien emplacement) ; à défaut, le nouvel emplacement."""
    return POINTS_FILE if POINTS_FILE.exists() or not POINTS_LEGACY.exists() else POINTS_LEGACY


def load_points(path: Optional[Path] = None) -> tuple[Optional[pd.DataFrame], dict]:
    df, cfg, _ = load_points_diag(path)
    return df, cfg


def load_points_diag(path: Optional[Path] = None) -> tuple[Optional[pd.DataFrame], dict, str]:
    """Comme ``load_points`` mais renvoie aussi la raison d'un échec (fichier introuvable, vide, illisible) avec les chemins testés et la taille."""
    p = Path(path or points_path())
    tried = " ; ".join(str(x) for x in ([p] if path else [POINTS_FILE, POINTS_LEGACY]))
    try:
        raw = p.read_bytes()
    except OSError as e:
        return None, {}, f"fichier introuvable ou illisible ({type(e).__name__}) ; chemins testés : {tried}"
    if len(raw) < 200:
        head = raw[:120].decode("utf-8", "replace")
        return None, {}, f"fichier trop petit ({len(raw)} octets) : probablement un pointeur Git LFS ou un fichier vide ; début : {head!r}"
    try:
        df, cfg = load_points_bytes(raw)
    except Exception as e:                                      # noqa: BLE001 - le message est affiché à l'utilisateur
        return None, {}, f"fichier de {len(raw) / 1e6:.1f} Mo illisible ({type(e).__name__} : {str(e)[:160]})"
    return df, cfg, f"{p} ({len(raw) / 1e6:.1f} Mo)"


def dedupe(df: pd.DataFrame, decimals: int = 4) -> tuple[pd.DataFrame, int]:
    """Supprime les points en double (mêmes coordonnées arrondies) ; renvoie (table, nombre supprimé)."""
    k = list(zip(df["lat"].round(decimals), df["lon"].round(decimals)))
    keep = ~pd.Series(k, index=df.index).duplicated()
    return df[keep.to_numpy()].reset_index(drop=True), int((~keep).sum())


# ───────────────────────────── variables ─────────────────────────────
def severity(ind: str, v) -> np.ndarray:
    """Plus grand = plus sévère. Niveau : l'indice bas est sec → on change le signe ; intensité et variation sont déjà des grandeurs positives."""
    v = np.asarray(v, float)
    return -v if ind == "niveau" else v


def clay_values(df: pd.DataFrame, src: str, ol: str = "clay_ol", sg: str = "clay_sg") -> np.ndarray:
    a, b = pd.to_numeric(df[ol], errors="coerce").to_numpy(float), pd.to_numeric(df[sg], errors="coerce").to_numpy(float)
    return {"ol": a, "sg": b, "mean": (a + b) / 2.0}[src]


def design(df: pd.DataFrame, src: str, drought_col: Optional[str], ind: str, flags: bool, slope_thr: float, tree_share: float,
           tree: str = "tree", slope: str = "slope", ol: str = "clay_ol", sg: str = "clay_sg") -> tuple[np.ndarray, list]:
    cols, names = [clay_values(df, src, ol, sg)], ["argile (%)"]
    if drought_col:
        cols.append(severity(ind, pd.to_numeric(df[drought_col], errors="coerce")))
        names.append("sécheresse (sévérité)")
    if flags:
        cols.append((pd.to_numeric(df[slope], errors="coerce").to_numpy(float) >= slope_thr).astype(float))
        names.append("pente forte")
        cols.append((pd.to_numeric(df[tree], errors="coerce").to_numpy(float) >= tree_share).astype(float))
        names.append("arbre à proximité")
        for j in (-1, -2):                                   # NaN du seuil : indéfini, pas 0
            cols[j][~np.isfinite(pd.to_numeric(df[slope if j == -2 else tree], errors="coerce").to_numpy(float))] = np.nan
    return np.column_stack(cols), names


# ───────────────────────────── régression ordinale ─────────────────────────────
def _sig(x):
    return 0.5 * (1.0 + np.tanh(0.5 * np.clip(x, -60, 60)))


def _theta(par, p):
    b = par[p + 1:]
    return par[p] + np.concatenate([[0.0], np.cumsum(np.exp(b))])


def _nll_grad(par, X, y, K):
    n, p = X.shape
    beta, th = par[:p], _theta(par, p)
    eta = X @ beta
    up = np.where(y < K - 1, th[np.minimum(y, K - 2)] - eta, np.inf)
    lo = np.where(y > 0, th[np.maximum(y - 1, 0)] - eta, -np.inf)
    Fu = np.where(np.isinf(up), 1.0, _sig(np.where(np.isinf(up), 0, up)))
    Fl = np.where(np.isinf(lo), 0.0, _sig(np.where(np.isinf(lo), 0, lo)))
    fu = np.where(np.isinf(up), 0.0, Fu * (1 - Fu))
    fl = np.where(np.isinf(lo), 0.0, Fl * (1 - Fl))
    pr = np.maximum(Fu - Fl, 1e-12)
    nll = -np.sum(np.log(pr))
    g_eta = (fu - fl) / pr
    g = np.zeros_like(par)
    g[:p] = X.T @ g_eta                                        # d(nll)/dβ = Xᵀ (fu − fl) / p
    g_th = np.zeros(K - 1)
    for j in range(K - 1):                                     # θj intervient pour y = j (borne haute) et y = j+1 (borne basse)
        g_th[j] = -np.sum(fu[y == j] / pr[y == j]) + np.sum(fl[y == j + 1] / pr[y == j + 1])
    g[p] = g_th.sum()
    eb = np.exp(par[p + 1:])
    for m in range(K - 2):
        g[p + 1 + m] = eb[m] * g_th[m + 1:].sum()
    return nll, g


def ordinal_fit(X: np.ndarray, y: np.ndarray, K: int = NCLS, iters: int = 200) -> dict:
    """Ajuste β et les K−1 seuils (BFGS, gradient analytique). X doit être centré-réduit. Renvoie beta, theta, nll, convergence."""
    X = np.asarray(X, float)
    y = np.asarray(y, int)
    n, p = X.shape
    cum = np.cumsum(np.bincount(y, minlength=K))[:-1] / n
    cum = np.clip(cum, 1e-4, 1 - 1e-4)
    th0 = np.log(cum / (1 - cum))
    inc = np.maximum(np.diff(th0), 1e-3)
    par = np.concatenate([np.zeros(p), [th0[0]], np.log(inc)])
    f, g = _nll_grad(par, X, y, K)
    H = np.eye(len(par))
    ok = False
    for _ in range(iters):
        d = -H @ g
        if g @ d >= 0:
            H, d = np.eye(len(par)), -g
        t = 1.0
        while t > 1e-10:
            f2, g2 = _nll_grad(par + t * d, X, y, K)
            if np.isfinite(f2) and f2 <= f + 1e-4 * t * (g @ d):
                break
            t *= 0.5
        else:
            break
        s, yv = t * d, g2 - g
        par, f_old, f, g = par + s, f, f2, g2
        sy = s @ yv
        if sy > 1e-12:
            rho = 1.0 / sy
            I = np.eye(len(par))
            H = (I - rho * np.outer(s, yv)) @ H @ (I - rho * np.outer(yv, s)) + rho * np.outer(s, s)
        if np.linalg.norm(g, np.inf) < 1e-5 * max(1.0, n / 1000):
            ok = True
            break
    return {"beta": par[:p].copy(), "theta": _theta(par, p), "nll": float(f), "converge": bool(ok)}


def classes_from_score(s: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.asarray(cuts, float), s, side="right").astype(int)


def parts_cuts(s: np.ndarray, y: np.ndarray, K: int = NCLS) -> np.ndarray:
    """Seuils de score reproduisant les parts de chaque classe BRGM (quantiles appariés)."""
    share = np.cumsum(np.bincount(y, minlength=K))[:-1] / len(y)
    return np.quantile(s, share)


def fit_model(X: np.ndarray, y: np.ndarray, names: list, cut_mode: str = "parts") -> dict:
    """Modèle complet (moyennes, écarts-types, coefficients, seuils) prêt pour ``predict_class``."""
    mu, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
    sd[sd < 1e-9] = 1.0
    z = (X - mu) / sd
    r = ordinal_fit(z, y)
    s = z @ r["beta"]
    cuts = parts_cuts(s, y) if cut_mode == "parts" else r["theta"]
    return {"mu": mu, "sd": sd, "beta": r["beta"], "theta": r["theta"], "cuts": np.asarray(cuts, float), "names": list(names), "converge": r["converge"], "nll": r["nll"],
            "cut_mode": cut_mode}


def model_score(model: dict, X: np.ndarray) -> np.ndarray:
    return ((np.asarray(X, float) - model["mu"]) / model["sd"]) @ model["beta"]


def predict_class(model: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = model_score(model, X)
    c = classes_from_score(np.where(np.isfinite(s), s, 0.0), model["cuts"]).astype(float)
    c[~np.isfinite(s)] = np.nan
    return c, s


def add_bonus(cls: np.ndarray, slope_flag: np.ndarray, tree_flag: np.ndarray) -> np.ndarray:
    """Option « ajout » : classe + 0,2 (pente forte) + 0,3 (arbre) ; une classe 0 reste 0."""
    sc = np.asarray(cls, float) + BONUS["pente"] * np.nan_to_num(np.asarray(slope_flag, float)) + BONUS["arbre"] * np.nan_to_num(np.asarray(tree_flag, float))
    return np.where(np.asarray(cls, float) > 0, sc, np.asarray(cls, float))


def nofit_class(clay_cls: np.ndarray, sswi_level: np.ndarray) -> np.ndarray:
    """Sans calibrage BRGM : classe d'argile conservée seulement si le SSWI de niveau (période de retour choisie) atteint la sécheresse modérée (≤ −1), sinon 0."""
    c, v = np.asarray(clay_cls, float), np.asarray(sswi_level, float)
    return np.where(np.isfinite(c) & np.isfinite(v), np.where(v <= DROUGHT_LEVEL_MODERATE, c, 0.0), np.nan)


def alea_class(sswi_level) -> np.ndarray:
    """Classe d'aléa sécheresse (0 à 3) du SSWI de niveau : > −1 aucun ; ≤ −1 modéré ; ≤ −1,5 sévère ; ≤ −2 extrême."""
    v = np.asarray(sswi_level, float)
    c = (v <= ALEA_THR[0]).astype(float) + (v <= ALEA_THR[1]) + (v <= ALEA_THR[2])
    return np.where(np.isfinite(v), c, np.nan)


def susceptibility(df: pd.DataFrame, mode: str, rep: Optional[dict], src: str, clay_cls_col: Optional[str], ol: str = "clay_ol", sg: str = "clay_sg") -> np.ndarray:
    """Classe de susceptibilité (0 à 3) : « fit » = modèle ordinal sur l'argile seule, calé sur la carte du BRGM (``rep`` = rapport d'ajustement sans sécheresse) ;
    « nofit » = classe d'argile par seuils (colonne ``clay_cls_col``)."""
    if mode == "fit":
        if rep is None or "erreur" in rep:
            raise ValueError("pas d'ajustement de la susceptibilité : lancez « Ajuster la susceptibilité ».")
        X, _ = design(df, src, None, "niveau", False, 5.0, 0.1, ol=ol, sg=sg)
        return predict_class(rep["model"], X)[0]
    if not clay_cls_col or clay_cls_col not in df:
        raise ValueError("classe d'argile absente : calculez d'abord les caractéristiques du terrain.")
    return pd.to_numeric(df[clay_cls_col], errors="coerce").to_numpy(float)


def cross(susc, alea) -> np.ndarray:
    """Croisement susceptibilité × aléa : le plus faible des deux maillons (aucune sécheresse → 0 ; une susceptibilité faible plafonne le risque). Hypothèse CatMap."""
    s, a = np.asarray(susc, float), np.asarray(alea, float)
    return np.where(np.isfinite(s) & np.isfinite(a), np.minimum(s, a), np.nan)


def risk(df: pd.DataFrame, mode: str, rep: Optional[dict], src: str, clay_cls_col: Optional[str], level, aggr: str, slope, tree, slope_thr: float, tree_share: float,
         ol: str = "clay_ol", sg: str = "clay_sg") -> dict:
    """Susceptibilité, aléa, risque croisé et score avec aggravants (pente, arbre) ; ``level`` : SSWI de niveau (période de retour choisie ou valeur observée)."""
    su = susceptibility(df, mode, rep, src, clay_cls_col, ol, sg)
    al = alea_class(level)
    cl = cross(su, al)
    use_s, use_t = aggr in ("add", "both", "slope"), aggr in ("add", "both", "tree")
    sc = add_bonus(cl, (np.asarray(slope, float) >= slope_thr) & use_s, (np.asarray(tree, float) >= tree_share) & use_t) if (use_s or use_t) else cl
    return {"susceptibilite": su, "alea": al, "classe": cl, "score": sc}


# ───────────────────────────── qualité ─────────────────────────────
def _rank(x):
    return pd.Series(x).rank().to_numpy()


def metrics(y: np.ndarray, yh: np.ndarray, K: int = NCLS) -> dict:
    y, yh = np.asarray(y, int), np.asarray(yh, int)
    conf = np.zeros((K, K), int)
    np.add.at(conf, (y, yh), 1)
    w = (np.subtract.outer(np.arange(K), np.arange(K)) ** 2) / (K - 1) ** 2
    exp = np.outer(conf.sum(1), conf.sum(0)) / conf.sum()
    kappa = 1.0 - (w * conf).sum() / max((w * exp).sum(), 1e-12)
    rho = float(np.corrcoef(_rank(y), _rank(yh))[0, 1]) if len(set(yh)) > 1 else float("nan")
    return {"n": int(len(y)), "kappa": float(kappa), "exact": float(np.mean(y == yh)), "within1": float(np.mean(np.abs(y - yh) <= 1)), "spearman": rho, "confusion": conf,
            "parts_brgm": (np.bincount(y, minlength=K) / len(y)), "parts_modele": (np.bincount(yh, minlength=K) / len(y)), "biais": float(np.mean(yh - y))}


def block_folds(lat: np.ndarray, lon: np.ndarray, k: int = 5, seed: int = 0) -> np.ndarray:
    ib, jb = np.floor(lat).astype(int), np.floor(lon).astype(int)
    keys = pd.Series(list(zip(ib, jb)))
    u = keys.drop_duplicates().tolist()
    rng = np.random.default_rng(seed)
    perm = {b: int(f) for b, f in zip(u, rng.permutation(len(u)) % k)}
    return keys.map(perm).to_numpy()


def cross_validate(X: np.ndarray, y: np.ndarray, names: list, folds: np.ndarray, cut_mode: str) -> np.ndarray:
    out = np.full(len(y), -1)
    for f in np.unique(folds):
        te = folds == f
        if te.all() or len(np.unique(y[~te])) < NCLS:
            continue
        m = fit_model(X[~te], y[~te], names, cut_mode)
        out[te] = predict_class(m, X[te])[0].astype(int)
    return out


def fit_report(df: pd.DataFrame, src: str, drought_col: Optional[str], ind: str, aggr: str, cut_mode: str, slope_thr: float, tree_share: float) -> dict:
    """Ajuste le modèle sur toute la table, valide par blocs spatiaux, compare à un modèle « argile seule », et rédige le verdict."""
    X, names = design(df, src, drought_col, ind, aggr == "fit", slope_thr, tree_share)
    y = pd.to_numeric(df["classe"], errors="coerce").to_numpy(float)
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    if ok.sum() < 50:
        raise ValueError(f"seulement {int(ok.sum())} points complets (argile, sécheresse, classe BRGM) : ajustement impossible.")
    X, yi = X[ok], y[ok].astype(int)
    if len(np.unique(yi)) < NCLS:
        raise ValueError("les 4 classes BRGM (0 à 3) ne sont pas toutes présentes dans les points : ajoutez des points.")
    lat, lon = df["lat"].to_numpy(float)[ok], df["lon"].to_numpy(float)[ok]
    folds = block_folds(lat, lon)
    model = fit_model(X, yi, names, cut_mode)
    cls_in = predict_class(model, X)[0].astype(int)
    cls_cv = cross_validate(X, yi, names, folds, cut_mode)
    has = cls_cv >= 0
    X0, n0 = design(df, src, None, ind, False, slope_thr, tree_share)
    X0 = X0[ok]
    cv0 = cross_validate(X0, yi, n0, folds, cut_mode)
    rep = {"model": model, "names": names, "n": int(len(yi)), "src": src, "drought_col": drought_col, "in": metrics(yi, cls_in), "cv": metrics(yi[has], cls_cv[has]) if has.sum() > 50 else None,
           "cv_clay_only": metrics(yi[cv0 >= 0], cv0[cv0 >= 0]) if (cv0 >= 0).sum() > 50 else None, "ok": ok, "y": yi, "X": X, "score": model_score(model, X)}
    rep["verdict"] = verdict(rep)
    return rep


def kappa_label(k: float) -> str:
    return ("très bon" if k > 0.8 else "bon" if k > 0.6 else "modéré" if k > 0.4 else "passable" if k > 0.2 else "faible")


def verdict(rep: dict) -> list:
    """Lecture automatique du résultat (échelle de Landis et Koch pour le kappa pondéré)."""
    out = []
    cv, ins, m = rep["cv"], rep["in"], rep["model"]
    q = cv or ins
    out.append(f"Accord avec la carte BRGM (kappa pondéré, validation par blocs de 1°) : {q['kappa']:.2f} → {kappa_label(q['kappa'])}. "
               f"{100 * q['exact']:.0f} % des points dans la bonne classe, {100 * q['within1']:.0f} % à ± 1 classe.")
    if cv and ins["kappa"] - cv["kappa"] > 0.1:
        out.append(f"Sur-ajustement probable : kappa {ins['kappa']:.2f} sur les données d'apprentissage contre {cv['kappa']:.2f} en validation.")
    if rep["n"] < 500:
        out.append(f"Seulement {rep['n']} points : résultat peu stable.")
    if rep["drought_col"]:
        j = rep["names"].index("sécheresse (sévérité)")
        b = m["beta"][j]
        if b <= 0:
            out.append("Le coefficient de la sécheresse est négatif ou nul : à ces points, une sécheresse plus sévère ne va pas avec une classe BRGM plus forte.")
        c0 = rep["cv_clay_only"]
        if cv and c0:
            d = cv["kappa"] - c0["kappa"]
            out.append(("La sécheresse améliore l'accord" if d > 0.02 else "La sécheresse n'améliore pas l'accord de façon nette") + f" : kappa {cv['kappa']:.2f} contre {c0['kappa']:.2f} avec l'argile seule "
                       f"(écart {d:+.2f}). En France, la carte BRGM dépend surtout de la géologie ; l'effet de l'aléa climatique y est difficile à isoler.")
    pm, pb = q["parts_modele"], q["parts_brgm"]
    gap = np.abs(pm - pb).max()
    if gap > 0.05:
        out.append("Parts de classes différentes de celles du BRGM (écart maximal " + f"{100 * gap:.0f} points) : essayez les seuils « proportions des classes BRGM ».")
    conf = q["confusion"].astype(float)
    off = conf - np.diag(np.diag(conf))
    if off.sum() > 0:
        i, j = np.unravel_index(off.argmax(), off.shape)
        out.append(f"Confusion principale : classe BRGM {i} prédite {j} ({100 * off[i, j] / conf[i].sum():.0f} % des points de la classe {i}).")
    if not m["converge"]:
        out.append("L'optimisation n'a pas convergé : coefficients à prendre avec prudence.")
    return out


def fit_curve(rep: dict, bins: int = 14) -> dict:
    """Courbe d'ajustement : part de points BRGM ≥ 2 selon l'argile (observée par tranche) et probabilité du modèle pour trois niveaux de sécheresse (10e, 50e, 90e centile)."""
    X, y, m = rep["X"], rep["y"], rep["model"]
    cl = X[:, 0]
    edges = np.unique(np.quantile(cl, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(edges, cl, side="right") - 1, 0, len(edges) - 2)
    obs = [{"x": float(cl[idx == b].mean()), "y": float((y[idx == b] >= 2).mean()), "n": int((idx == b).sum())} for b in range(len(edges) - 1) if (idx == b).sum() > 0]
    xs = np.linspace(np.quantile(cl, 0.01), np.quantile(cl, 0.99), 60)
    curves = {}
    levels = {"": None}
    if X.shape[1] > 1 and "sécheresse (sévérité)" in rep["names"]:
        j = rep["names"].index("sécheresse (sévérité)")
        levels = {f"sécheresse {lab}": float(np.quantile(X[:, j], q)) for lab, q in (("faible (10e centile)", 0.1), ("médiane", 0.5), ("forte (90e centile)", 0.9))}
    for lab, dv in levels.items():
        Xs = np.tile(np.nanmedian(X, axis=0), (len(xs), 1))
        Xs[:, 0] = xs
        if dv is not None:
            Xs[:, rep["names"].index("sécheresse (sévérité)")] = dv
        z = (Xs - m["mu"]) / m["sd"]
        eta = z @ m["beta"]
        th2 = m["theta"][1]                                         # P(classe ≥ 2) = 1 − σ(θ2 − η) avec les seuils de l'ajustement
        curves[lab or "modèle"] = (1.0 - _sig(th2 - eta)).tolist()
    return {"obs": obs, "x": xs.tolist(), "curves": curves}


def apply_to_points(df: pd.DataFrame, rep: dict, ind: str, T: int, aggr: str, src: str, drought_col: Optional[str], slope_thr: float, tree_share: float,
                    tree: str, slope: str, ol: str, sg: str) -> pd.DataFrame:
    """Colonnes ``rga_classe_RP{T}`` et ``rga_score_RP{T}`` pour les points de l'utilisateur (aléa calculé avec les mêmes réglages que le fichier de points)."""
    X, _ = design(df, src, drought_col, ind, aggr == "fit", slope_thr, tree_share, tree=tree, slope=slope, ol=ol, sg=sg)
    cls, _ = predict_class(rep["model"], X)
    out = df.copy()
    out[f"rga_classe_RP{T}"] = cls
    if aggr == "add":
        sf = (pd.to_numeric(df[slope], errors="coerce").to_numpy(float) >= slope_thr).astype(float)
        tf = (pd.to_numeric(df[tree], errors="coerce").to_numpy(float) >= tree_share).astype(float)
        out[f"rga_score_RP{T}"] = add_bonus(cls, sf, tf)
    else:
        out[f"rga_score_RP{T}"] = cls
    return out
