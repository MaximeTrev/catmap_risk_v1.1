"""Outils communs aux calculs d'arrière-plan qui interrogent le CDS : porte d'accès partagée à plafond appris, et compteur de débit en fichiers par minute.

Pourquoi : le CDS ne publie pas de plafond de requêtes simultanées par utilisateur (pages consultées : pas de chiffre) ; il répond « Maximum number queued requests … »
quand sa file est pleine pour le compte. La porte (``Gate``) est PARTAGÉE entre tous les calculs du même compte (vent, CMIP6, EURO-CORDEX…) : elle part du nombre de
requêtes simultanées demandé, le réduit dès qu'une file pleine est signalée (nouveau plafond = requêtes déjà acceptées), puis le remonte d'un cran après une série de succès.
Elle mesure aussi le débit (fichiers par minute) pour chaque niveau de parallélisme, afin de voir si plus de requêtes simultanées font réellement gagner du temps.
NON testé en réel (réseau bloqué) : tests avec des horloges et des fonctions factices.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable, Optional


class RateMeter:
    """Débit en fichiers (ou mailles) par minute : sur une fenêtre glissante et depuis le début."""

    def __init__(self, clock: Callable[[], float] = time.time, maxlen: int = 20000):
        self.clock = clock
        self.t0: Optional[float] = None
        self.n = 0
        self.stamps: deque = deque(maxlen=maxlen)

    def start(self) -> None:
        self.t0, self.n = self.clock(), 0
        self.stamps.clear()

    def add(self, k: int = 1) -> None:
        if self.t0 is None:
            self.start()
        now = self.clock()
        for _ in range(k):
            self.stamps.append(now)
        self.n += k

    def per_min(self, window_s: float = 300.0) -> float:
        """Débit sur les ``window_s`` dernières secondes (ou depuis le début si moins long)."""
        if self.t0 is None:
            return 0.0
        now = self.clock()
        span = min(window_s, max(1e-9, now - self.t0))
        cnt = sum(1 for s in self.stamps if now - s <= window_s)
        return 60.0 * cnt / span if span > 0 else 0.0

    def avg_per_min(self) -> float:
        if self.t0 is None:
            return 0.0
        return 60.0 * self.n / max(1e-9, self.clock() - self.t0)

    def eta_s(self, remaining: int) -> Optional[float]:
        r = self.per_min() or self.avg_per_min()
        return None if r <= 0 else 60.0 * remaining / r


class Gate:
    """Nombre maximal de requêtes CDS simultanées (tous calculs confondus), appris en direct."""

    def __init__(self, limit: int = 1, ceiling: int = 8, probe_after: int = 20, clock: Callable[[], float] = time.time):
        self.clock = clock
        self.cond = threading.Condition()
        self.ceiling = max(1, int(ceiling))
        self.limit = max(1, min(int(limit), self.ceiling))
        self.in_flight = 0
        self.probe_after = max(1, int(probe_after))
        self.streak = 0
        self.events: list = []                                    # (heure, texte) : réductions et remontées du plafond
        self.time_at: dict = {}                                   # {niveau: secondes passées à ce niveau}
        self.done_at: dict = {}                                   # {niveau: requêtes réussies à ce niveau}
        self._mark = clock()
        self.demands: dict = {}                                   # {nom de tâche: requêtes simultanées demandées}

    def register(self, name: str, workers: int) -> None:
        """Une tâche annonce son parallélisme : le plafond devient la SOMME des demandes des tâches actives (deux tâches à 3 → 6 au maximum)."""
        with self.cond:
            self._account()
            self.demands[name] = max(1, int(workers))
            new = max(1, sum(self.demands.values()))
            self.limit = max(1, min(new, self.limit + (new - self.ceiling)))
            self.ceiling = new
            self.cond.notify_all()

    def unregister(self, name: str) -> None:
        with self.cond:
            self._account()
            self.demands.pop(name, None)
            self.ceiling = max(1, sum(self.demands.values()))
            self.limit = max(1, min(self.limit, self.ceiling))
            self.cond.notify_all()

    def _account(self) -> None:
        now = self.clock()
        self.time_at[self.limit] = self.time_at.get(self.limit, 0.0) + (now - self._mark)
        self._mark = now

    def configure(self, workers: int, reset: bool = True) -> None:
        """Fixe le parallélisme demandé (plafond haut). ``reset`` : repart de ce niveau, en oubliant ce qui a été appris."""
        with self.cond:
            self._account()
            self.ceiling = max(1, int(workers))
            self.limit = self.ceiling if reset else max(1, min(self.limit, self.ceiling))
            self.streak = 0
            self.cond.notify_all()

    def acquire(self, stop: Optional[threading.Event] = None, poll_s: float = 1.0) -> bool:
        """Attend qu'une place soit libre ; False si ``stop`` est levé pendant l'attente."""
        with self.cond:
            while self.in_flight >= self.limit:
                if stop is not None and stop.is_set():
                    return False
                self.cond.wait(poll_s)
            self.in_flight += 1
            return True

    def release(self) -> None:
        with self.cond:
            self.in_flight = max(0, self.in_flight - 1)
            self.cond.notify_all()

    def queue_full(self) -> None:
        """À appeler (avant ``release``) quand le CDS signale sa file pleine : le plafond devient le nombre de requêtes déjà acceptées."""
        with self.cond:
            self._account()
            new = max(1, self.in_flight - 1)
            if new < self.limit:
                self.events.append((self.clock(), f"file CDS pleine : plafond {self.limit} → {new}"))
                self.limit = new
            self.streak = 0

    def success(self) -> None:
        with self.cond:
            self.done_at[self.limit] = self.done_at.get(self.limit, 0) + 1
            self.streak += 1
            if self.streak >= self.probe_after and self.limit < self.ceiling:
                self._account()
                self.events.append((self.clock(), f"série de succès : plafond {self.limit} → {self.limit + 1}"))
                self.limit += 1
                self.streak = 0
                self.cond.notify_all()

    def snapshot(self) -> dict:
        with self.cond:
            self._account()
            table = []
            for lv in sorted(set(self.time_at) | set(self.done_at)):
                mins = self.time_at.get(lv, 0.0) / 60.0
                n = self.done_at.get(lv, 0)
                table.append({"simultanees": lv, "fichiers": n, "minutes": round(mins, 1), "fichiers_par_min": round(n / mins, 2) if mins > 0.05 else None})
            return {"limit": self.limit, "ceiling": self.ceiling, "in_flight": self.in_flight, "table": table, "events": list(self.events[-10:])}


CDS_GATE = Gate()                                                  # une seule porte par compte CDS, partagée par tous les calculs


# --------------------------------------------------------------------------- tâches nommées (plusieurs calculs de fond en même temps)
MAX_ACTIVE_JOBS = 3


class Job:
    """Un calcul d'arrière-plan nommé : état, journal, arrêt, débit (fichiers/min). Un même nom ne tourne qu'une fois ; des noms différents tournent en parallèle
    (dans la limite de ``MAX_ACTIVE_JOBS``). Les requêtes CDS passent par la porte partagée ``CDS_GATE``."""

    def __init__(self, name: str, clock: Callable[[], float] = time.time):
        self.name = name
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.meter = RateMeter(clock=clock)
        self.clock = clock
        self.s: dict = {"running": False, "lines": [], "total": 0, "done": 0, "skipped": 0, "errors": 0, "started": None, "info": {}}

    def log(self, text: str) -> None:
        with self.lock:
            self.s["lines"].append(f"[{time.strftime('%H:%M:%S')}] {text}")
            del self.s["lines"][:-300]

    def progress(self, done: Optional[int] = None, skipped: Optional[int] = None, errors: Optional[int] = None, completed: int = 0) -> None:
        with self.lock:
            for k, v in (("done", done), ("skipped", skipped), ("errors", errors)):
                if v is not None:
                    self.s[k] = v
        if completed:
            self.meter.add(completed)

    def stop(self) -> None:
        self.stop_event.set()

    @property
    def stopping(self) -> bool:
        return self.stop_event.is_set()

    def state(self) -> dict:
        with self.lock:
            d = dict(self.s)
            d["lines"] = list(self.s["lines"])
        d["name"] = self.name
        d["rate_min"] = round(self.meter.per_min(), 2)
        d["rate_avg_min"] = round(self.meter.avg_per_min(), 2)
        d["eta_s"] = self.meter.eta_s(max(0, d["total"] - d["done"])) if d["running"] else None
        return d

    def start(self, fn: Callable[["Job"], None], total: int = 0, info: Optional[dict] = None) -> bool:
        """Lance ``fn(job)`` dans un fil. Refuse (False) si ce nom tourne déjà ou si trop de tâches sont actives."""
        with self.lock:
            if self.s["running"]:
                return False
        if sum(1 for j in list(REGISTRY.values()) if j is not self and j.s["running"]) >= MAX_ACTIVE_JOBS:
            return False
        with self.lock:
            self.s.update(running=True, lines=[], total=int(total), done=0, skipped=0, errors=0, started=self.clock(), info=dict(info or {}))
        self.stop_event.clear()
        self.meter.start()

        def work() -> None:
            try:
                fn(self)
            except Exception as e:                                       # noqa: BLE001
                self.log(f"Erreur : {type(e).__name__}: {str(e)[:300]}")
            finally:
                with self.lock:
                    self.s["running"] = False

        threading.Thread(target=work, daemon=True).start()
        return True


REGISTRY: dict = {}


def get_job(name: str) -> Job:
    if name not in REGISTRY:
        REGISTRY[name] = Job(name)
    return REGISTRY[name]


def all_states() -> list:
    return [j.state() for j in list(REGISTRY.values())]
