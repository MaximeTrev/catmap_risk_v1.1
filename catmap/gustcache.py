"""Cache durable des GEV de rafale par maille ERA5 (0,25°) : paramètres ajustés sur l'historique complet, relus ensuite sans nouvelle série de 85 ans.

Stockage (interchangeable) : dépôt GitHub privé dédié (API « contents », jeton dans les secrets Streamlit ; dépôt DISTINCT de celui de l'application, sinon chaque
enregistrement redéploierait l'application) ou, à défaut, disque temporaire du serveur (perdu au redémarrage). Les mailles sont regroupées par tuile de 10° × 10° (un fichier
.npz par tuile) pour qu'un enregistrement ne réécrive qu'un petit fichier. Un fichier global précalculé (même format) peut aussi être lu depuis le dépôt de l'application.
Secrets : GUST_CACHE_REPO (« propriétaire/dépôt »), GUST_CACHE_TOKEN (jeton limité à ce dépôt), GUST_CACHE_BRANCH (facultatif, « main » par défaut). Jamais affichés.
NON testé en réel (réseau bloqué) : tests avec faux HTTP et faux stockage.
"""
from __future__ import annotations

import base64
import io
import math
import tempfile
import threading
from pathlib import Path
from typing import Optional

import numpy as np

TILE = 10
PREFIX = "gust"
FIELDS = ("loc", "alpha", "k", "n", "y0", "y1", "p98")
LOCAL_DIR = Path(tempfile.gettempdir()) / "catmap_gust_cache"
BASE_FILE = Path("data") / "gust" / "gust_gev.npz"


def tile_of(cell) -> str:
    la = int(math.floor(cell[0] / TILE) * TILE)
    lo = int(math.floor(cell[1] / TILE) * TILE)
    return f"{PREFIX}/t_{la:+03d}_{lo:+04d}.npz"


def encode(records: dict) -> bytes:
    cells = sorted(records)
    rows = []
    for c in cells:
        r = list(records[c])
        r += [float("nan")] * (7 - len(r))                           # anciennes mailles sans percentile 98
        rows.append([c[0], c[1]] + r)
    a = np.array(rows, dtype="float64").reshape(-1, 9)
    buf = io.BytesIO()
    np.savez_compressed(buf, lat=a[:, 0].astype("float32"), lon=a[:, 1].astype("float32"), loc=a[:, 2].astype("float32"), alpha=a[:, 3].astype("float32"),
                        k=a[:, 4].astype("float32"), n=a[:, 5].astype("int16"), y0=a[:, 6].astype("int16"), y1=a[:, 7].astype("int16"), p98=a[:, 8].astype("float32"))
    return buf.getvalue()


def decode(data: bytes) -> dict:
    z = np.load(io.BytesIO(data))
    out = {}
    has98 = "p98" in z.files
    for i in range(len(z["lat"])):
        out[(round(float(z["lat"][i]), 2), round(float(z["lon"][i]), 2))] = (float(z["loc"][i]), float(z["alpha"][i]), float(z["k"][i]),
                                                                            int(z["n"][i]), int(z["y0"][i]), int(z["y1"][i]), float(z["p98"][i]) if has98 else float("nan"))
    return out


class LocalStore:
    kind = "disque temporaire du serveur"
    persistent = False

    def __init__(self, root: Path = LOCAL_DIR):
        self.root = Path(root)

    def get(self, path: str) -> Optional[bytes]:
        p = self.root / path
        return p.read_bytes() if p.exists() else None

    def put(self, path: str, data: bytes, message: str = "") -> None:
        p = self.root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


class GitHubStore:
    persistent = True

    def __init__(self, repo: str, token: str, branch: str = "main", session=None):
        self.repo, self.branch = repo.strip(), (branch or "main").strip()
        self._token = token
        if session is None:
            import requests
            session = requests.Session()
        self.s = session
        self.kind = f"dépôt GitHub privé {self.repo}"

    def _url(self, path: str) -> str:
        return f"https://api.github.com/repos/{self.repo}/contents/{path}"

    def _h(self, raw: bool = False) -> dict:
        return {"Authorization": f"Bearer {self._token}", "X-GitHub-Api-Version": "2022-11-28",
                "Accept": "application/vnd.github.raw+json" if raw else "application/vnd.github+json"}

    def _err(self, r, what: str) -> str:
        msg = ""
        try:
            msg = str(r.json().get("message", ""))[:160]
        except Exception:                                            # noqa: BLE001
            pass
        return f"GitHub {what} : HTTP {r.status_code} {msg}".strip()

    def get(self, path: str) -> Optional[bytes]:
        r = self.s.get(self._url(path), headers=self._h(raw=True), params={"ref": self.branch}, timeout=30)
        if r.status_code == 404:
            return None
        if r.status_code != 200:
            raise RuntimeError(self._err(r, "lecture"))
        return r.content

    def put(self, path: str, data: bytes, message: str = "cache rafale") -> None:
        for attempt in range(2):
            sha = None
            m = self.s.get(self._url(path), headers=self._h(), params={"ref": self.branch}, timeout=30)
            if m.status_code == 200:
                sha = m.json().get("sha")
            elif m.status_code != 404:
                raise RuntimeError(self._err(m, "lecture des métadonnées"))
            body = {"message": message, "content": base64.b64encode(data).decode(), "branch": self.branch}
            if sha:
                body["sha"] = sha
            r = self.s.put(self._url(path), headers=self._h(), json=body, timeout=60)
            if r.status_code in (200, 201):
                return
            if r.status_code in (409, 422) and attempt == 0:          # version modifiée entre-temps : on relit le sha et on recommence
                continue
            raise RuntimeError(self._err(r, "écriture"))


class Cache:
    """Cache des GEV par maille : ``lookup`` / ``put`` / ``flush``. Les erreurs de stockage ne font jamais échouer le calcul (``last_error``)."""

    def __init__(self, store=None, base: Optional[dict] = None):
        self.store = store or LocalStore()
        self.base = base or {}
        self.tiles: dict = {}
        self.dirty: set = set()
        self.last_error: Optional[str] = None
        self.read_errors: set = set()                                # tuiles dont la lecture a échoué (≠ tuile absente)
        self.saved = 0
        self.lock = threading.RLock()                                # accès concurrents (calculs parallèles)

    def _tile(self, name: str) -> dict:
        if name not in self.tiles:
            try:
                raw = self.store.get(name)
            except Exception as e:                                   # noqa: BLE001
                self.last_error = f"{type(e).__name__}: {str(e)[:200]}"
                self.read_errors.add(name)
                return {}                                            # erreur de lecture : tuile NON mémorisée (nouvel essai au prochain appel), jamais confondue avec « absente »
            self.read_errors.discard(name)
            try:
                self.tiles[name] = decode(raw) if raw else {}
            except Exception as e:                                   # noqa: BLE001
                self.last_error = f"{type(e).__name__}: {str(e)[:200]}"
                self.read_errors.add(name)
                return {}
        return self.tiles[name]

    def lookup(self, cell) -> Optional[tuple]:
        with self.lock:
            rec = self._tile(tile_of(cell)).get(cell)
        return rec if rec is not None else self.base.get(cell)

    def check(self, cells) -> dict:
        """Contrôle SANS appel Copernicus : ``{"cache": [...], "absentes": [...], "erreur_lecture": [...]}`` (mailles trouvées / absentes du cache / dans une tuile illisible)."""
        out: dict = {"cache": [], "absentes": [], "erreur_lecture": []}
        for c in dict.fromkeys(cells):
            if c is None:
                continue
            if self.lookup(c) is not None:
                out["cache"].append(c)
            elif tile_of(c) in self.read_errors:
                out["erreur_lecture"].append(c)
            else:
                out["absentes"].append(c)
        return out

    def put(self, cell, loc: float, alpha: float, k: float, n: int, y0: int, y1: int, p98: float = float("nan")) -> None:
        name = tile_of(cell)
        with self.lock:
            t = self._tile(name)
            self.tiles.setdefault(name, t)                           # tuile illisible : on repart d'une tuile vide, fusionnée avec la version distante à l'enregistrement
            self.tiles[name][cell] = (float(loc), float(alpha), float(k), int(n), int(y0), int(y1), float(p98))
            self.dirty.add(name)

    def flush(self) -> int:
        """Enregistre les tuiles modifiées (fusionnées avec la version distante). Renvoie le nombre de tuiles écrites ; en cas d'erreur : ``last_error``, tuiles gardées."""
        with self.lock:
            return self._flush()

    def _flush(self) -> int:
        done = 0
        for name in sorted(self.dirty):
            try:
                raw = self.store.get(name)
                remote = decode(raw) if raw else {}
                remote.update(self.tiles.get(name, {}))
                self.store.put(name, encode(remote), f"cache rafale {name}")
                self.tiles[name] = remote
                self.dirty.discard(name)
                done += 1
            except Exception as e:                                   # noqa: BLE001
                self.last_error = f"{type(e).__name__}: {str(e)[:200]}"
        self.saved += done
        return done

    def selftest(self) -> str:
        try:
            self.store.put(f"{PREFIX}/_test.txt", b"ok", "test du cache rafale")
            ok = self.store.get(f"{PREFIX}/_test.txt") == b"ok"
            return f"écriture et relecture {'réussies' if ok else 'incohérentes'} ({self.store.kind})."
        except Exception as e:                                       # noqa: BLE001
            return f"échec ({self.store.kind}) : {type(e).__name__}: {str(e)[:200]}"

    @property
    def persistent(self) -> bool:
        return bool(getattr(self.store, "persistent", False))


def load_base(path: Path = BASE_FILE) -> dict:
    """Fichier global précalculé du dépôt de l'application (toutes mailles dans un seul .npz) ; vide s'il est absent."""
    p = Path(path)
    return decode(p.read_bytes()) if p.exists() else {}


def from_secrets(secrets: dict, env: Optional[dict] = None, session=None) -> Cache:
    env = env or {}

    def g(k):
        v = secrets.get(k) if hasattr(secrets, "get") else None
        return str(v or env.get(k) or "").strip()
    repo, token = g("GUST_CACHE_REPO"), g("GUST_CACHE_TOKEN")
    base = load_base()
    if repo and token:
        return Cache(GitHubStore(repo, token, g("GUST_CACHE_BRANCH") or "main", session), base)
    return Cache(LocalStore(), base)
