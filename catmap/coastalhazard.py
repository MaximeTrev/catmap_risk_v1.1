"""Hauteur d'eau de submersion marine par point : cartes mondiales WRI Aqueduct Floods (v2, coastal), environ 1 km.

Fichiers : ``https://wri-projects.s3.amazonaws.com/AqueductFloodTool/download/v2/<nom>.tif``, avec
``inuncoast_<historical|rcp4p5|rcp8p5>_<nosub|wtsub>_<hist|2030|2050|2080>_rp<NNNN>_<0|…>.tif`` (profondeur en mètres ; ``wtsub`` = avec
subsidence, ``nosub`` = sans). Périodes de retour observées dans la liste ``tiffs.txt`` du dépôt GitHub nismod/aqueduct : 1,5 ; 2 ; 5 ; 10 ; 25 ;
50 ; 100 ; 250 ; 500 ; 1000 ans.

NON vérifié depuis l'environnement de développement (réseau bloqué) : la taille des fichiers, leur organisation (tuilée ou par bandes, codec) et
le suffixe exact des scénarios futurs (``_0``, ``_0_perc_05``, ``_0_perc_50``…). ``resolve_url`` essaie donc plusieurs noms et ``diagnose`` fournit
un tableau de contrôle. Seul l'historique (``hist``) a un nom confirmé par les exemples fournis par l'utilisateur.

Lecture : même moteur que ``floodhazard`` (téléchargement avec reprise et contrôle d'intégrité, lecture par segments avec ``tifffile``).
Convention : pour un point dans l'image, « aucune valeur » = 0 (aucune submersion modélisée) ; la résolution (~1 km) est grossière à l'échelle d'un
site, et un point à l'intérieur des terres vaut 0.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from . import floodhazard as fhz

BASE_URL = "https://wri-projects.s3.amazonaws.com/AqueductFloodTool/download/v2/"
RISK = "submersion"
RPS = (2, 5, 10, 25, 50, 100, 250, 500, 1000)
SCENARIOS = {"historical": "Historique", "rcp4p5": "RCP 4.5 (émissions modérées)", "rcp8p5": "RCP 8.5 (émissions élevées)"}
YEARS = {"historical": ("hist", "2030", "2050", "2080"), "rcp4p5": ("2030", "2050", "2080"), "rcp8p5": ("2030", "2050", "2080")}
SUBSIDENCE = {"nosub": "Sans subsidence", "wtsub": "Avec subsidence"}
DEFAULT_CACHE = fhz.DEFAULT_CACHE
TileError = fhz.TileError


def column_name(rp: int) -> str:
    """``AAA_BBB_CCC`` : aléa, scénario, variable (ex. ``submersion_RP100_raw``)."""
    return f"{RISK}_RP{int(rp)}_raw"


S3_HOST = "https://wri-projects.s3.amazonaws.com/"
S3_PREFIX = "AqueductFloodTool/download/v2/"


def candidate_names(scenario: str, sub: str, year: str, rp: int) -> list[str]:
    """Noms de fichier plausibles, dans l'ordre d'essai. Les suffixes réels (``_0``, ``_5``, ``_0_perc_50``…) ne sont pas confirmés : la liste est
    large, et ``list_remote_names`` interroge en priorité le listing public du dépôt."""
    base = f"inuncoast_{scenario}_{sub}_{year}_rp{int(rp):04d}"
    if scenario == "historical":
        return [f"{base}_0.tif", f"{base}_5.tif", f"{base}_0_perc_50.tif", f"{base}_0_perc_05.tif", f"{base}_0_perc_95.tif", f"{base}.tif"]
    return [f"{base}_0_perc_50.tif", f"{base}_0.tif", f"{base}_5.tif", f"{base}_0_perc_05.tif", f"{base}_0_perc_95.tif", f"{base}.tif"]


def list_remote_names(scenario: str, sub: str, year: str, rp: int, session=None) -> list[str]:
    """Noms réellement présents dans le dépôt S3 (listing XML public), pour le préfixe du scénario ; liste vide si le listing est indisponible.
    Ordre de préférence : médiane (``_perc_50``), puis ``_0``, puis les autres."""
    import re
    prefix = f"{S3_PREFIX}inuncoast_{scenario}_{sub}_{year}_rp{int(rp):04d}"
    try:
        r = fhz._http_get(session, S3_HOST, params={"prefix": prefix, "max-keys": "50"}, headers={"User-Agent": "CatMap"}, timeout=60)
        if r.status_code != 200:
            return []
        keys = re.findall(r"<Key>([^<]+\.tif)</Key>", r.text)
    except Exception:                                          # noqa: BLE001
        return []
    names = [k.rsplit("/", 1)[-1] for k in keys]
    pref = lambda n: (0 if "perc_50" in n else 1 if n.endswith("_0.tif") else 2, n)   # noqa: E731
    return sorted(names, key=pref)


def resolve_url(scenario: str, sub: str, year: str, rp: int, session=None) -> str:
    """Première URL qui répond (requête partielle d'1 octet) ; ``TileError`` si aucun nom n'existe."""
    tried = []
    listed = list_remote_names(scenario, sub, year, rp, session)
    for name in list(dict.fromkeys(listed + candidate_names(scenario, sub, year, rp))):
        url = BASE_URL + name
        try:
            r = fhz._http_get(session, url, stream=True, headers={"Range": "bytes=0-0", "User-Agent": "CatMap"}, timeout=60)
            code = r.status_code
            if code not in (200, 206) and not tried:             # corps de la première erreur : distingue clé absente / accès refusé / blocage réseau
                try:
                    body = str(getattr(r, "text", ""))[:160].replace("\n", " ")
                except Exception:                              # noqa: BLE001
                    body = ""
                tried.append(f"réponse du serveur à {url} : HTTP {code} « {body} »")
            try:
                r.close()
            except Exception:                                  # noqa: BLE001
                pass
        except Exception as e:                                 # noqa: BLE001
            tried.append(f"{name} ({type(e).__name__})")
            continue
        if code in (200, 206):
            return url
        tried.append(f"{name} (HTTP {code})")
    raise TileError("fichier introuvable : " + " ; ".join(tried))


def _extent(path: Path) -> Optional[tuple]:
    """Emprise du raster (ouest, sud, est, nord) en degrés, ou ``None`` si illisible."""
    try:
        import tifffile
        with tifffile.TiffFile(str(path)) as tf:
            page = tf.pages[0]
            x0, y0, sx, sy = fhz._georef(page)
            return (x0, y0 - sy * int(page.imagelength), x0 + sx * int(page.imagewidth), y0)
    except Exception:                                          # noqa: BLE001
        return None


def estimate_depths(df: pd.DataFrame, lat_col: str, lon_col: str, rps: list[int], scenario: str = "historical", sub: str = "nosub",
                    year: str = "hist", session=None, cache_dir: Path = DEFAULT_CACHE, max_mb: float = 900.0,
                    on_progress: Optional[Callable[[int, int], None]] = None) -> tuple[pd.DataFrame, dict]:
    """Ajoute ``submersion_RP<rp>_raw`` (m) et ``submersion_statut``. Une période de retour en échec n'arrête pas les autres."""
    rps = [r for r in rps if r in RPS]
    out = df.copy().reset_index(drop=True)
    lat = pd.to_numeric(out[lat_col], errors="coerce").to_numpy(float)
    lon = pd.to_numeric(out[lon_col], errors="coerce").to_numpy(float)
    valid = np.isfinite(lat) & np.isfinite(lon) & (abs(lat) <= 90) & (abs(lon) <= 180)
    idx = np.nonzero(valid)[0]
    cols = {column_name(rp): [None] * len(out) for rp in rps}
    problems: dict[str, str] = {}
    files: dict[str, str] = {}
    outside = np.zeros(len(out), bool)
    positives: dict[str, int] = {}
    for done, rp in enumerate(rps, start=1):
        name = column_name(rp)
        try:
            url = resolve_url(scenario, sub, year, rp, session)
            path = fhz.download_tile(url, cache_dir, session, max_mb=max_mb)
            files[name] = str(path)
            try:
                vals = fhz.sample_geotiff(path, lon[idx], lat[idx])
            except TileError:                                   # cache abîmé : un seul retéléchargement
                Path(path).unlink(missing_ok=True)
                path = fhz.download_tile(url, cache_dir, session, max_mb=max_mb)
                vals = fhz.sample_geotiff(path, lon[idx], lat[idx])
            ext = _extent(path)
            n_pos = 0
            for i, v in zip(idx, vals):
                if ext is not None and not (ext[0] <= lon[i] <= ext[2] and ext[1] <= lat[i] <= ext[3]):
                    outside[i] = True                           # hors de l'image : on ne met pas 0, la valeur reste vide
                    continue
                cols[name][i] = 0.0 if v is None or not math.isfinite(v) or v < 0 else round(float(v), 3)
                n_pos += cols[name][i] > 0
            positives[f"RP{rp}"] = int(n_pos)
        except TileError as e:
            problems[f"RP{rp}"] = str(e)
        if on_progress:
            on_progress(done, len(rps))
    for name, vals in cols.items():
        out[name] = vals
    status = []
    for i in range(len(out)):
        if not valid[i]:
            status.append("coordonnées invalides")
        elif outside[i]:
            status.append("hors du raster (hors de l'emprise de la carte)")
        elif problems and any(v is None for v in (cols[c][i] for c in cols)):
            status.append("partiel : " + " ; ".join(f"{k} {v}"[:120] for k, v in problems.items()))
        else:
            status.append("ok")
    out[f"{RISK}_statut"] = status
    summary = {"points": len(out), "invalides": int((~valid).sum()), "fichiers": len(rps), "fichiers_lus": files, "problemes": problems, "hors_raster": int(outside.sum()),
               "points_positifs": positives,
               "scenario": scenario, "sous_scenario": sub, "annee": year}
    return out, summary


def diagnose(scenario: str = "historical", sub: str = "nosub", year: str = "hist", rp: int = 100, session=None) -> list[dict]:
    """Tableau de contrôle : nom de fichier trouvé, taille, organisation (tuilé / bandes), codec."""
    rows = []
    try:
        url = resolve_url(scenario, sub, year, rp, session)
        rows.append({"étape": "nom de fichier", "résultat": "OK", "détail": url.rsplit("/", 1)[-1]})
    except TileError as e:
        return [{"étape": "nom de fichier", "résultat": "ÉCHEC", "détail": str(e)}]
    try:
        path = fhz.download_tile(url, DEFAULT_CACHE, session, max_mb=900)
        rows.append({"étape": "téléchargement", "résultat": "OK", "détail": f"{path.stat().st_size / 1e6:.1f} Mo"})
    except TileError as e:
        rows.append({"étape": "téléchargement", "résultat": "ÉCHEC", "détail": str(e)})
        return rows
    try:
        import tifffile
        with tifffile.TiffFile(str(path)) as tf:
            p = tf.pages[0]
            rows.append({"étape": "format", "résultat": "OK", "détail": f"{p.imagewidth}×{p.imagelength} px, "
                         f"{'tuilé' if p.is_tiled else 'par bandes'}, compression {p.compression.name}, type {p.dtype}"})
        ext = _extent(path)
        rows.append({"étape": "emprise", "résultat": "OK" if ext else "À CONTRÔLER",
                     "détail": "illisible" if ext is None else f"lon {ext[0]:.1f} à {ext[2]:.1f}, lat {ext[1]:.1f} à {ext[3]:.1f}"})
        checks = {"Venise (lagune)": (12.3155, 45.4408), "Rotterdam": (4.48, 51.92), "La Nouvelle-Orléans": (-90.07, 29.95),
                  "Paris (intérieur des terres)": (2.35, 48.85)}
        vals = fhz.sample_geotiff(path, [c[0] for c in checks.values()], [c[1] for c in checks.values()])
        rows.append({"étape": "points de contrôle", "résultat": "OK" if any(v for v in vals) else "À CONTRÔLER",
                     "détail": " ; ".join(f"{k} : {'aucune valeur' if v is None else v}" for k, v in zip(checks, vals))
                     + (" (aucune hauteur > 0 sur les côtes testées : lecture à vérifier)" if not any(v for v in vals[:3]) else "")})
    except Exception as e:                                      # noqa: BLE001
        rows.append({"étape": "lecture", "résultat": "ÉCHEC", "détail": f"{type(e).__name__}: {str(e)[:200]}"})
    return rows


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Earth Engine : collection WRI/Aqueduct_Flood_Hazard_Maps/V2, bande « inundation_depth » (m, environ 1 km). Remplace le téléchargement des fichiers
# S3 (supprimés). Authentification par compte de service ; identifiants fournis par l'appelant (secrets Streamlit), jamais écrits dans le code.
# NON testé en réel depuis l'environnement de développement (réseau bloqué) : les valeurs exactes des propriétés de la collection ne sont pas
# supposées, elles sont lues dans la collection puis comparées sans tenir compte du type (texte / nombre) ; ``diagnose_ee`` les affiche.
# ---------------------------------------------------------------------------------------------------------------------------------------------
EE_ASSET = "WRI/Aqueduct_Flood_Hazard_Maps/V2"
EE_BAND = "inundation_depth"
EE_PROPS = ("floodtype", "climatescenario", "subsidence", "year", "returnperiod", "projection")
EE_CHUNK = 400
_EE_STATE: dict = {}
_EE_IMAGES: dict = {}


def _ee():
    """Importe ``earthengine-api`` à la demande (point d'appui des tests)."""
    try:
        import ee                                               # noqa: PLC0415
    except ImportError as e:
        raise TileError("bibliothèque earthengine-api absente : ajoutez « earthengine-api » à requirements.txt puis « Reboot app »") from e
    return ee


def parse_account(raw) -> dict:
    """Compte de service sous forme de dict, de texte JSON ou de table TOML ; ``TileError`` si inutilisable."""
    if raw is None or raw == "":
        raise TileError("compte de service Earth Engine absent des secrets (EE_SERVICE_ACCOUNT)")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError as e:
            raise TileError("EE_SERVICE_ACCOUNT n'est pas un JSON valide") from e
    d = {str(k): v for k, v in dict(raw).items()}
    missing = [k for k in ("client_email", "private_key") if not d.get(k)]
    if missing:
        raise TileError("EE_SERVICE_ACCOUNT incomplet, champ(s) manquant(s) : " + ", ".join(missing))
    if "BEGIN PRIVATE KEY" not in str(d["private_key"]):
        raise TileError("private_key ne ressemble pas à une clé privée (« -----BEGIN PRIVATE KEY----- » attendu)")
    d["private_key"] = str(d["private_key"]).replace("\\n", "\n")  # \n littéral recopié du JSON -> vrai retour à la ligne
    return d


def init_ee(project: Optional[str], account) -> None:
    """Initialise Earth Engine une fois par couple (projet, compte) ; ``TileError`` avec un message exploitable en cas d'échec."""
    acc = parse_account(account)
    project = project or acc.get("project_id")
    if not project:
        raise TileError("identifiant de projet Earth Engine absent (secret EE_PROJECT)")
    key = (project, acc["client_email"])
    if _EE_STATE.get("key") == key:
        return
    ee = _ee()
    try:
        creds = ee.ServiceAccountCredentials(acc["client_email"], key_data=json.dumps(acc))
        ee.Initialize(creds, project=project)
    except Exception as e:                                      # noqa: BLE001
        raise TileError(f"initialisation Earth Engine impossible ({type(e).__name__}: {str(e)[:220]}). Contrôlez : API Earth Engine activée, "
                        "rôles Earth Engine Resource Writer + Service Usage Consumer sur le compte de service, projet enregistré pour Earth Engine.") from e
    _EE_STATE["key"] = key
    _EE_IMAGES.clear()


def _norm(v) -> str:
    try:
        f = float(v)
        if f == int(f):
            return str(int(f))
    except (TypeError, ValueError):
        pass
    return str(v).strip().lower()


def list_ee_images() -> list[dict]:
    """Propriétés de toutes les images de la collection (une requête, mise en cache)."""
    if "list" in _EE_IMAGES:
        return _EE_IMAGES["list"]
    ee = _ee()
    try:
        def props(im):
            return ee.Feature(None, ee.Dictionary.fromLists(list(EE_PROPS), [im.get(k) for k in EE_PROPS]).set("img_id", im.id()))
        info = ee.FeatureCollection(ee.ImageCollection(EE_ASSET).map(props)).getInfo()
    except Exception as e:                                      # noqa: BLE001
        raise TileError(f"lecture de la collection {EE_ASSET} impossible ({type(e).__name__}: {str(e)[:220]})") from e
    rows = [dict(f.get("properties", {})) for f in info.get("features", [])]
    _EE_IMAGES["list"] = rows
    return rows


def pick_image(rows: list[dict], scenario: str, sub: str, year: str, rp: int, projection: str = "50") -> Optional[dict]:
    """Image côtière correspondant aux sélecteurs (comparaison indépendante du type) ; ``None`` si absente. Pour l'historique, ni l'horizon
    ni le percentile ne sont imposés ; pour un scénario futur, le percentile (5, 50 ou 95) est imposé."""
    hits = []
    for r in rows:
        if "coast" not in _norm(r.get("floodtype")):
            continue
        if _norm(r.get("climatescenario")) != _norm(scenario) or _norm(r.get("subsidence")) != _norm(sub):
            continue
        if _norm(r.get("returnperiod")) != _norm(rp):
            continue
        if scenario != "historical":
            if _norm(r.get("year")) != _norm(year) or _norm(r.get("projection")) != _norm(projection):
                continue
        elif _norm(year) != "hist" and _norm(r.get("year")) != _norm(year):
            continue                                            # historique avec subsidence projetée : horizon explicite (2030, 2050, 2080)
        hits.append(r)
    if scenario == "historical" and _norm(year) == "hist":      # « historique » : l'horizon le plus ancien (1980 sans subsidence)
        hits.sort(key=lambda r: (float(_norm(r.get("year"))) if _norm(r.get("year")).isdigit() else 9999, str(r.get("img_id"))))
        return hits[0] if hits else None
    return sorted(hits, key=lambda r: str(r.get("img_id")))[0] if hits else None


def _describe_values(rows: list[dict]) -> str:
    out = []
    for k in EE_PROPS:
        vals = sorted({str(r.get(k)) for r in rows})
        out.append(f"{k} : {', '.join(vals[:12])}")
    return " ; ".join(out)


def asset_path(img_id: str) -> str:
    """Chemin complet de l'image : ``im.id()`` ne renvoie parfois que le nom court dans la collection."""
    img_id = str(img_id)
    return img_id if "/" in img_id else f"{EE_ASSET}/{img_id}"


def sample_ee(image_ids: dict[int, str], lon, lat, on_chunk: Optional[Callable[[], None]] = None, radius_km: float = 0.0) -> dict[int, list]:
    """Valeurs de ``inundation_depth`` aux points, par période de retour (``None`` = aucune valeur / masqué). Avec ``radius_km`` > 0, valeur
    maximale des pixels (≈ 1 km) touchés par un disque de ce rayon autour du point : lecture prudente, qui compense la grossièreté de la carte."""
    ee = _ee()
    names = [f"RP{rp}" for rp in image_ids]
    stack = ee.Image.cat([ee.Image(asset_path(i)).select(EE_BAND).rename(f"RP{rp}") for rp, i in image_ids.items()])
    reducer = (ee.Reducer.max() if radius_km > 0 else ee.Reducer.first()).forEach(names)
    out = {rp: [None] * len(lon) for rp in image_ids}
    for a in range(0, len(lon), EE_CHUNK):
        pts = [(j, ee.Geometry.Point([float(lon[j]), float(lat[j])])) for j in range(a, min(len(lon), a + EE_CHUNK))]
        if radius_km > 0:
            pts = [(j, g.buffer(float(radius_km) * 1000.0)) for j, g in pts]
        feats = [ee.Feature(g, {"k": int(j)}) for j, g in pts]
        try:
            res = stack.reduceRegions(collection=ee.FeatureCollection(feats), reducer=reducer, scale=1000).getInfo()
        except Exception as e:                                  # noqa: BLE001
            raise TileError(f"échantillonnage Earth Engine impossible ({type(e).__name__}: {str(e)[:220]})") from e
        for f in res.get("features", []):
            pr = f.get("properties", {})
            j = int(pr["k"])
            for rp in image_ids:
                v = pr.get(f"RP{rp}")
                out[rp][j] = None if v is None else float(v)
        if on_chunk:
            on_chunk()
    return out


def estimate_depths_ee(df: pd.DataFrame, lat_col: str, lon_col: str, rps: list[int], scenario: str = "historical", sub: str = "nosub",
                       year: str = "hist", projection: str = "50", ee_project: Optional[str] = None, ee_account=None,
                       radius_km: float = 0.0, on_progress: Optional[Callable[[int, int], None]] = None) -> tuple[pd.DataFrame, dict]:
    """Même sortie que ``estimate_depths`` (colonnes ``submersion_RP<rp>_raw`` en m et ``submersion_statut``), lecture via Earth Engine.
    Convention inchangée : aucune valeur = 0 (aucune submersion modélisée, point à l'intérieur des terres)."""
    rps = [r for r in rps if r in RPS]
    out = df.copy().reset_index(drop=True)
    lat = pd.to_numeric(out[lat_col], errors="coerce").to_numpy(float)
    lon = pd.to_numeric(out[lon_col], errors="coerce").to_numpy(float)
    valid = np.isfinite(lat) & np.isfinite(lon) & (abs(lat) <= 90) & (abs(lon) <= 180)
    idx = np.nonzero(valid)[0]
    cols = {column_name(rp): [None] * len(out) for rp in rps}
    problems: dict[str, str] = {}
    files: dict[str, str] = {}
    positives: dict[str, int] = {}
    init_ee(ee_project, ee_account)
    rows = list_ee_images()
    chosen: dict[int, str] = {}
    for rp in rps:
        im = pick_image(rows, scenario, sub, year, rp, projection)
        if im is None:
            problems[f"RP{rp}"] = f"image absente de la collection pour {scenario}/{sub}/{year}/RP{rp} (valeurs présentes : {_describe_values(rows)})"[:400]
        else:
            chosen[rp] = str(im["img_id"])
            files[column_name(rp)] = chosen[rp]
    if chosen and len(idx):
        n_chunks = -(-len(idx) // EE_CHUNK)
        state = {"n": 0}

        def tick():
            state["n"] += 1
            if on_progress:
                on_progress(state["n"], n_chunks)
        try:
            vals = sample_ee(chosen, lon[idx], lat[idx], tick, radius_km)
        except TileError as e:
            vals = {}
            for rp in chosen:
                problems[f"RP{rp}"] = str(e)
        for rp, arr in vals.items():
            name = column_name(rp)
            n_pos = 0
            for i, v in zip(idx, arr):
                cols[name][i] = 0.0 if v is None or not math.isfinite(v) or v < 0 else round(float(v), 3)
                n_pos += cols[name][i] > 0
            positives[f"RP{rp}"] = int(n_pos)
    for name, vals in cols.items():
        out[name] = vals
    status = []
    for i in range(len(out)):
        if not valid[i]:
            status.append("coordonnées invalides")
        elif problems and any(v is None for v in (cols[c][i] for c in cols)):
            status.append("partiel : " + " ; ".join(f"{k} {v}"[:120] for k, v in problems.items()))
        else:
            status.append("ok")
    out[f"{RISK}_statut"] = status
    summary = {"points": len(out), "invalides": int((~valid).sum()), "fichiers": len(rps), "fichiers_lus": files, "problemes": problems, "hors_raster": 0,
               "points_positifs": positives, "scenario": scenario, "sous_scenario": sub, "annee": year, "source": "Earth Engine", "rayon_km": radius_km}
    return out, summary


CELL_HALF_DEG = 1.0 / 240.0                                     # demi-côté d'un pixel de 30 secondes d'arc (≈ 928 m)


def flood_cells(img_id: str, lon, lat, radius_km: float = 5.0, chunk: int = 25,
                on_chunk: Optional[Callable[[int, int], None]] = None) -> list[tuple]:
    """Pixels inondés (hauteur > 0) dans un disque de ``radius_km`` autour de chaque point : liste de (longitude, latitude, hauteur en m) des centres
    de pixel, sans doublon entre points voisins. Sert uniquement à l'affichage."""
    ee = _ee()
    uniq = {}
    for lo, la in zip(lon, lat):
        if np.isfinite(lo) and np.isfinite(la):
            uniq[(round(float(lo), 4), round(float(la), 4))] = None
    pts = list(uniq)
    band = ee.Image(asset_path(img_id)).select(EE_BAND)
    img = band.addBands(ee.Image.pixelLonLat())
    cells: dict[tuple, float] = {}
    n_chunks = -(-len(pts) // chunk) if pts else 0
    for c, a in enumerate(range(0, len(pts), chunk), start=1):
        feats = [ee.Feature(ee.Geometry.Point([x, y]).buffer(float(radius_km) * 1000.0), {"k": a + i}) for i, (x, y) in enumerate(pts[a:a + chunk])]
        try:
            res = img.sampleRegions(collection=ee.FeatureCollection(feats), scale=band.projection().nominalScale(), geometries=False)
            res = res.filter(ee.Filter.gt(EE_BAND, 0)).getInfo()
        except Exception as e:                                  # noqa: BLE001
            raise TileError(f"lecture des pixels autour des points impossible ({type(e).__name__}: {str(e)[:220]})") from e
        for f in res.get("features", []):
            pr = f.get("properties", {})
            v, x, y = pr.get(EE_BAND), pr.get("longitude"), pr.get("latitude")
            if v is not None and x is not None and y is not None and float(v) > 0:
                cells[(round(float(x), 5), round(float(y), 5))] = round(float(v), 3)
        if on_chunk:
            on_chunk(c, n_chunks)
    return [(x, y, v) for (x, y), v in cells.items()]


def inspect_ee(img_id: str, points: dict[str, tuple], half_deg: float = 0.25) -> list[dict]:
    """Informations de contrôle sur l'image : bandes, résolution, et pour chaque lieu le maximum et le nombre de pixels renseignés dans une boîte
    autour du point (distingue « image vide » de « point mal placé »)."""
    ee = _ee()
    rows = []
    try:
        img = ee.Image(asset_path(img_id))
        bands = img.bandNames().getInfo()
        scale = img.select(EE_BAND).projection().nominalScale().getInfo()
        rows.append({"étape": "image : bandes", "résultat": "OK" if EE_BAND in bands else "ÉCHEC",
                     "détail": f"bandes {bands} ; résolution nominale {float(scale):.0f} m"})
        band = img.select(EE_BAND)
        red = ee.Reducer.max().combine(ee.Reducer.count(), sharedInputs=True)
        parts = []
        for k, (lon, lat) in points.items():
            box = ee.Geometry.Rectangle([lon - half_deg, lat - half_deg, lon + half_deg, lat + half_deg])
            st = band.reduceRegion(reducer=red, geometry=box, scale=1000, maxPixels=10_000_000).getInfo() or {}
            parts.append(f"{k} : max {st.get(EE_BAND + '_max')} m sur {st.get(EE_BAND + '_count')} px")
        rows.append({"étape": f"boîte ±{half_deg}° autour des points", "résultat": "OK", "détail": " ; ".join(parts)})
    except Exception as e:                                      # noqa: BLE001
        rows.append({"étape": "inspection de l'image", "résultat": "ÉCHEC", "détail": f"{type(e).__name__}: {str(e)[:200]}"})
    return rows


def diagnose_ee(ee_project: Optional[str], ee_account, scenario: str = "historical", sub: str = "nosub", year: str = "hist", rp: int = 100,
                projection: str = "50") -> list[dict]:
    """Tableau de contrôle : secrets, authentification, collection, image choisie, lecture sur des côtes connues."""
    rows = []
    try:
        acc = parse_account(ee_account)
        rows.append({"étape": "secrets", "résultat": "OK", "détail": f"projet {ee_project or acc.get('project_id')} ; compte {acc['client_email']}"})
    except TileError as e:
        return [{"étape": "secrets", "résultat": "ÉCHEC", "détail": str(e)}]
    try:
        init_ee(ee_project, ee_account)
        rows.append({"étape": "authentification", "résultat": "OK", "détail": "Earth Engine initialisé"})
    except TileError as e:
        return rows + [{"étape": "authentification", "résultat": "ÉCHEC", "détail": str(e)}]
    try:
        imgs = list_ee_images()
        rows.append({"étape": "collection", "résultat": "OK" if imgs else "ÉCHEC", "détail": f"{len(imgs)} image(s) ; " + _describe_values(imgs)})
        im = pick_image(imgs, scenario, sub, year, rp, projection)
        if im is None:
            return rows + [{"étape": "image", "résultat": "ÉCHEC", "détail": f"aucune image pour {scenario}/{sub}/{year}/RP{rp}"}]
        rows.append({"étape": "image", "résultat": "OK", "détail": str(im["img_id"])})
        checks = {"Venise (lagune)": (12.3155, 45.4408), "Rotterdam": (4.48, 51.92), "La Nouvelle-Orléans": (-90.07, 29.95),
                  "Paris (intérieur des terres)": (2.35, 48.85), "Delta du Gange (Bangladesh)": (90.4, 22.3),
                  "Delta du Mékong (Vietnam)": (105.8, 9.8)}
        vals = sample_ee({rp: str(im["img_id"])}, [c[0] for c in checks.values()], [c[1] for c in checks.values()])[rp]
        rows.append({"étape": "points de contrôle", "résultat": "OK" if any(v for v in vals) else "À CONTRÔLER",
                     "détail": " ; ".join(f"{k} : {'aucune valeur' if v is None else v}" for k, v in zip(checks, vals))})
        rows += inspect_ee(str(im["img_id"]), checks)
    except TileError as e:
        rows.append({"étape": "lecture", "résultat": "ÉCHEC", "détail": str(e)})
    return rows


# --------------------------------------------------------------------------- Aqueduct fluvial : écart futur − historique
EE_RIVER_PROPS = ("floodtype", "climatescenario", "year", "returnperiod", "model")
RIVER_MODELS = ("noresm1-m", "gfdl", "hadgem2", "ipsl")         # sous-chaînes des 4 modèles climatiques (le 5e « WATCH » est l'historique observé)


def list_ee_river_images() -> list[dict]:
    """Propriétés des images fluviales de la collection (une requête, mise en cache)."""
    if "river" in _EE_IMAGES:
        return _EE_IMAGES["river"]
    ee = _ee()
    try:
        def props(im):
            return ee.Feature(None, ee.Dictionary.fromLists(list(EE_RIVER_PROPS), [im.get(k) for k in EE_RIVER_PROPS]).set("img_id", im.id()))
        coll = ee.ImageCollection(EE_ASSET).filter(ee.Filter.eq("floodtype", "inunriver"))
        info = ee.FeatureCollection(coll.map(props)).getInfo()
    except Exception as e:                                      # noqa: BLE001
        raise TileError(f"lecture de la collection fluviale {EE_ASSET} impossible ({type(e).__name__}: {str(e)[:220]})") from e
    rows = [dict(f.get("properties", {})) for f in info.get("features", [])]
    _EE_IMAGES["river"] = rows
    return rows


def pick_river_image(rows: list[dict], scenario: str, year: str, rp: int, model: str) -> Optional[dict]:
    """Image fluviale (scénario, horizon, période de retour) du modèle dont le nom contient ``model`` ; ``None`` si absente. Pour l'historique,
    l'horizon n'est pas imposé (le plus ancien est retenu)."""
    hits = []
    for r in rows:
        if "river" not in _norm(r.get("floodtype")) or _norm(r.get("climatescenario")) != _norm(scenario):
            continue
        if _norm(r.get("returnperiod")) != _norm(rp) or _norm(model) not in _norm(r.get("model")):
            continue
        if scenario != "historical" and _norm(r.get("year")) != _norm(year):
            continue
        hits.append(r)
    hits.sort(key=lambda r: (float(_norm(r.get("year"))) if _norm(r.get("year")).isdigit() else 9999, str(r.get("img_id"))))
    return hits[0] if hits else None


def median_delta(deltas: list) -> np.ndarray:
    """Médiane, point par point, des écarts des modèles disponibles (NaN ignorés)."""
    a = np.vstack([np.asarray(d, dtype=float) for d in deltas])
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(a, axis=0)


def estimate_river_delta_ee(df: pd.DataFrame, lat_col: str, lon_col: str, rps: list[int], scenario: str, year: str, ee_project: Optional[str] = None,
                            ee_account=None, on_progress: Optional[Callable[[int, int], None]] = None) -> tuple[dict, dict]:
    """Écart de profondeur fluviale (m) futur − historique WRI Aqueduct à chaque période de retour, médiane des modèles climatiques disponibles
    (écart calculé modèle par modèle : image future − image historique du MÊME modèle ; à défaut d'historique du modèle, historique « WATCH »).
    Renvoie ({T: tableau d'écarts en m}, résumé). Aucune valeur = 0 (point hors zone modélisée)."""
    lat = pd.to_numeric(df[lat_col], errors="coerce").to_numpy(float)
    lon = pd.to_numeric(df[lon_col], errors="coerce").to_numpy(float)
    valid = np.isfinite(lat) & np.isfinite(lon) & (abs(lat) <= 90) & (abs(lon) <= 180)
    idx = np.nonzero(valid)[0]
    init_ee(ee_project, ee_account)
    rows = list_ee_river_images()
    keys: dict[int, str] = {}
    plan: dict[int, list] = {}                                   # {T: [(clé future, clé historique)]}
    problems: dict[str, str] = {}
    k = 0
    for rp in rps:
        for mod in RIVER_MODELS:
            fut = pick_river_image(rows, scenario, year, rp, mod)
            his = pick_river_image(rows, "historical", "hist", rp, mod) or pick_river_image(rows, "historical", "hist", rp, "watch")
            if fut is None or his is None:
                problems[f"RP{rp}/{mod}"] = "image absente"
                continue
            kf, kh = k, k + 1
            k += 2
            keys[kf], keys[kh] = str(fut["img_id"]), str(his["img_id"])
            plan.setdefault(rp, []).append((kf, kh))
    vals: dict = {}
    if keys and len(idx):
        n_chunks = -(-len(idx) // EE_CHUNK)
        state = {"n": 0}

        def tick():
            state["n"] += 1
            if on_progress:
                on_progress(state["n"], n_chunks)
        vals = sample_ee(keys, lon[idx], lat[idx], tick, 0.0)
    out: dict = {}
    for rp, pairs in plan.items():
        deltas = []
        for kf, kh in pairs:
            if kf not in vals or kh not in vals:
                continue
            full_f, full_h = np.zeros(len(df)), np.zeros(len(df))
            for i, a, b in zip(idx, vals[kf], vals[kh]):
                full_f[i] = a if a is not None and math.isfinite(a) and a > 0 else 0.0
                full_h[i] = b if b is not None and math.isfinite(b) and b > 0 else 0.0
            deltas.append(full_f - full_h)
        if deltas:
            out[rp] = median_delta(deltas)
    summary = {"points": len(df), "periodes": sorted(out), "modeles_par_periode": {rp: len(p) for rp, p in plan.items()}, "problemes": problems,
               "scenario": scenario, "annee": year, "source": "Earth Engine, WRI Aqueduct (fluvial)"}
    return out, summary
