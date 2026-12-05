"""Calcul de la rafale aux points en arrière-plan, avec reprise automatique tant que des mailles restent « en attente » (file Copernicus pleine).

L'utilisateur lance une seule fois : un fil du serveur appelle ``eventgust.estimate`` sur les seuls points restants, attend entre deux tentatives, conserve les
résultats déjà obtenus et enregistre le cache aux paliers choisis. La page relit ``state()`` ; elle peut être rechargée sans perdre le calcul (tant que l'application
n'est pas redémarrée : au redémarrage, les mailles enregistrées dans le cache durable ne sont pas recalculées).
NON testé en réel (réseau bloqué) : tests avec ``estimate`` factice.
"""
from __future__ import annotations

import threading
import time
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from . import eventgust as eg

_LOCK = threading.Lock()
_STOP = threading.Event()
_JOB: dict = {"running": False, "lines": [], "out": None, "info": None, "done": 0, "total": 0, "started": None}
PENDING = "en attente"


def state() -> dict:
    with _LOCK:
        d = dict(_JOB)
        d["lines"] = list(_JOB["lines"])
        return d


def stop() -> None:
    _STOP.set()


def _log(t: str) -> None:
    with _LOCK:
        _JOB["lines"].append(f"[{time.strftime('%H:%M:%S')}] {t}")


def run(df: pd.DataFrame, lat_col: str, lon_col: str, sd: date, ed: date, client, cache, max_cells: int, budget_s: float, step: int,
        retry_wait_s: float = 90.0, max_total_s: float = 6 * 3600.0, estimate=None, sleep=None) -> Optional[pd.DataFrame]:
    """Boucle de reprise ; renvoie le tableau final (ou partiel si arrêt / délai dépassé)."""
    est = estimate or eg.estimate
    nap = sleep or (lambda s: _STOP.wait(s))
    t0 = time.time()
    res: Optional[pd.DataFrame] = None
    pos = list(range(len(df)))                                      # positions encore à traiter
    attempt = 0
    while pos and not _STOP.is_set():
        attempt += 1
        sub = df.iloc[pos]
        out, info = est(sub, lat_col, lon_col, sd, ed, client, max_cells, budget_s, on_progress=None, cache=cache, checkpoint_pct=step)
        out = out.reset_index(drop=True)
        if res is None:
            res = out.copy()
        else:
            for i, p in enumerate(pos):
                res.iloc[p] = out.iloc[i]
        stat = res["scenario_rafale_statut"].astype(str)
        pos = [i for i in range(len(res)) if stat.iloc[i].startswith(PENDING)]
        n_ok = int((stat == "ok").sum())
        with _LOCK:
            _JOB["out"], _JOB["info"] = res.copy(), info
            _JOB["done"] = len(res) - len(pos)
        _log(f"Tentative {attempt} : {info['terminees']} maille(s) traitée(s), {info['en_attente']} en attente, {info['echecs']} en échec ; {n_ok} points calculés sur {len(res)}.")
        if not pos:
            break
        if time.time() - t0 > max_total_s:
            _log("Durée maximale atteinte : arrêt (relancez pour continuer ; les mailles faites sont dans le cache).")
            break
        _log(f"File Copernicus saturée ou mailles restantes : nouvelle tentative dans {int(retry_wait_s)} s.")
        nap(retry_wait_s)
    if _STOP.is_set():
        _log("Arrêt demandé.")
    return res


def start(df: pd.DataFrame, lat_col: str, lon_col: str, sd: date, ed: date, client, cache, max_cells: int = 30, budget_s: float = 240.0, step: int = 10,
          retry_wait_s: float = 90.0, max_total_s: float = 6 * 3600.0) -> bool:
    """Lance le calcul en arrière-plan ; False si un calcul est déjà en cours."""
    with _LOCK:
        if _JOB["running"]:
            return False
        _JOB.update(running=True, lines=[], out=None, info=None, done=0, total=len(df), started=time.time())
    _STOP.clear()

    def work() -> None:
        try:
            _log(f"Démarrage : {len(df)} points.")
            run(df, lat_col, lon_col, sd, ed, client, cache, max_cells, budget_s, step, retry_wait_s, max_total_s)
            _log("Terminé.")
        except Exception as e:                                       # noqa: BLE001
            _log(f"Erreur : {type(e).__name__}: {str(e)[:300]}")
        finally:
            with _LOCK:
                _JOB["running"] = False

    threading.Thread(target=work, daemon=True).start()
    return True
