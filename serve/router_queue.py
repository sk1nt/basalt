"""Replica affinity, queue admission and swap scheduling under the router condition."""
from __future__ import annotations

import collections
import time

from serve.engine.errors import EngineDied, EngineStartError, EngineStuck, GpuBusy
from serve.util.console import tagged

WAITING, GRANTED, FAILED, LEFT = "waiting", "granted", "failed", "left"

POOL_SESSION_LIMIT = 1024
POOL_PREFIX_LIMIT = 16
POOL_SESSION_ACTIVE_S = 30.0   # window during which a pinned session counts as recently active on its replica
POOL_IDLE_RESET_S = 60.0       # quiet window after which anonymous spread cursor resets to GPU 0
THERMAL_OK, THERMAL_WARM, THERMAL_HOT, THERMAL_CRIT = "ok", "warm", "hot", "critical"
THERMAL_WARM_C = 78
THERMAL_WARM_CLEAR_C = 74
THERMAL_HOT_C = 82
THERMAL_HOT_CLEAR_C = 76
THERMAL_CRIT_C = 86
THERMAL_CRIT_HOLD_S = 5.0
THERMAL_BACKOFF_MIN_S = 1.5
THERMAL_BACKOFF_MAX_S = 5.0
THERMAL_HOLD_POLL_S = 1.0
POOL_PREFIX_CHARS = 4096


def prefix_length(prompt: str, previous: str) -> int:
    """Find the shared prefix, ignoring short incidental matches."""
    if prompt == previous:
        return len(prompt)
    low, high = 32, min(len(prompt), len(previous))
    if high < low or not previous.startswith(prompt[:low]):
        return 0
    while low < high:
        middle = (low + high + 1) // 2
        if previous.startswith(prompt[:middle]):
            low = middle
        else:
            high = middle - 1
    return low


class Turn:
    """A request's place: waiting in the queue, then granted until it leaves. A preload holds nothing once granted."""
    __slots__ = ("svc", "state", "error", "holds", "at", "replica", "generation", "forced", "session", "prefix")

    def __init__(self, svc, holds: bool = True, *, generation: bool = False, session: bytes | None = None, prefix: str = "",
                 forced: bool = False, at: float | None = None):
        self.svc, self.holds, self.state, self.error = svc, holds, WAITING, None
        self.at = time.time() if at is None else at
        self.replica, self.generation, self.session = svc, generation, session
        self.forced = forced
        self.prefix = prefix[:POOL_PREFIX_CHARS]


def load_failure(name: str, e: Exception) -> Exception:
    """The error a waiting request gets for a failed load: the kind the API maps to its status, naming the model."""
    text = f"{name} did not load: {e}"
    if isinstance(e, EngineStartError):
        return EngineStartError(text, e.log)
    return (type(e) if isinstance(e, (GpuBusy, EngineStuck)) else EngineDied)(text)


class RouterQueue:
    def _grant(self, turn: Turn) -> None:
        replicas = self.pools.get(turn.svc)
        if replicas and turn.generation:
            active = self.active_replicas(turn.svc)
            if not active:
                turn.state, turn.error = FAILED, GpuBusy("no active GPU replicas in pool")
                return
            now = time.monotonic()
            pool = list(active)
            active_set = set(pool)
            sessions = self.pool_sessions[turn.svc]
            seen = self.pool_session_seen[turn.svc]
            cutoff = now - POOL_SESSION_ACTIVE_S
            recent_by_replica = collections.Counter()
            for sk, rep in sessions.items():
                if seen.get(sk, 0.0) >= cutoff and rep in active_set:
                    recent_by_replica[rep] += 1
            if all(self.in_flight[r] == 0 and recent_by_replica[r] == 0 for r in pool):
                self.pool_session_cursors[turn.svc] = 0
            if (not turn.session and self.pool_spread
                    and all(self.in_flight[r] == 0 for r in pool)
                    and (not self.pool_last_anon_grant[turn.svc]
                         or now - self.pool_last_anon_grant[turn.svc] >= POOL_IDLE_RESET_S)):
                self.pool_anon_cursors[turn.svc] = 0
            preferred = sessions.get(turn.session) if turn.session else None
            if preferred is not None and preferred not in active_set:
                sessions.pop(turn.session, None)     # its replica left the pool: the session starts over
                seen.pop(turn.session, None)
                preferred = None
            new_session = bool(turn.session and preferred is None)
            if new_session:
                # Rotate a local sequence so unseen sessions alternate across equal active replicas.
                cursor = self.pool_session_cursors[turn.svc] % len(pool)
                candidates = pool[cursor:] + pool[:cursor]
            elif not turn.session and self.pool_spread:
                cursor = self.pool_anon_cursors[turn.svc] % len(pool)
                candidates = pool[cursor:] + pool[:cursor]
            else:
                candidates = pool
            # The least loaded replica: the coolest first (thermal rank), then one with a free slot, then one reading
            # no prompt (an engine reads one prompt at a time, so a turn sent to a reading card waits for that read
            # whatever slots are free), then by how full it is (requests over its slots) and recently active pinned
            # sessions over its slots, so a card with fewer slots ("max-running": "6,2") gets its share and not half;
            # ties go to the one with more slots.
            reading = {r: self._reading(r) for r in candidates}
            least = min(candidates, key=lambda r: (self._replica_thermal_rank(r, now),
                                                   self.in_flight[r] >= self._effective_slots(r), reading[r] > 0,
                                                   self.in_flight[r] / self._effective_slots(r),
                                                   recent_by_replica[r] / self._effective_slots(r),
                                                   -self._effective_slots(r)))
            if turn.prefix and not turn.session:
                def affinity(replica):
                    busy, eff = self.in_flight[replica], self._effective_slots(replica)
                    rank = self._replica_thermal_rank(replica, now)
                    load = busy / eff
                    idle = not reading[replica]
                    room = busy < eff
                    recent = recent_by_replica[replica] / eff
                    length = max((prefix_length(turn.prefix, p) for p in self.pool_prefixes[replica]), default=0)
                    return ((-rank, room, idle, -load, length, -recent, eff) if self.pool_spread
                            else (-rank, length, idle, -load, -recent, eff))

                best, candidate = max(((affinity(r), r) for r in candidates), key=lambda item: item[0])
                if self.pool_spread:
                    least = candidate
                elif best[1] and not (reading[candidate] and not reading[least]):
                    # a prompt head is a weak hint of where the K/V sits: it does not hold a turn behind a read
                    # while a card that reads nothing has room
                    preferred = candidate
            turn.replica = least
            if preferred is not None and self._affinity_takes(preferred, least, now, recent_by_replica):
                turn.replica = preferred
            if turn.session:
                if new_session:
                    self.pool_session_cursors[turn.svc] = (pool.index(turn.replica) + 1) % len(pool)
                sessions[turn.session] = turn.replica
                sessions.move_to_end(turn.session)
                seen[turn.session] = now
                if len(sessions) > POOL_SESSION_LIMIT:
                    evicted, _ = sessions.popitem(last=False)
                    seen.pop(evicted, None)
            else:
                if self.pool_spread:
                    self.pool_anon_cursors[turn.svc] = (pool.index(turn.replica) + 1) % len(pool)
                    self.pool_last_anon_grant[turn.svc] = now
                if turn.prefix:
                    recent = self.pool_prefixes[turn.replica]
                    if turn.prefix in recent:
                        recent.remove(turn.prefix)
                    recent.append(turn.prefix)
        if turn.generation and turn.holds:
            self.in_flight[turn.replica] += 1
            if turn.forced:
                self.forced_in_flight[turn.svc] += 1
        turn.state = GRANTED
        self.running += bool(turn.holds)
        self.busy[turn.svc] += bool(turn.holds)
        if turn.svc in self.active:
            self.active.move_to_end(turn.svc)          # the most recently used

    def _replica_gpu(self, r) -> int:
        return int(getattr(r, "gpu_index", 0) or 0)

    def _read_thermal_samples(self) -> dict[int, tuple[float | None, str]]:
        try:
            tel = getattr(self.shared, "telemetry", None)
            if tel is None:
                return {}
            gpus = tel.snapshot()["now"]["gpus"]
        except Exception:
            return {}
        return {g["index"]: (g.get("temp"), g.get("throttle") or "") for g in gpus
                if isinstance(g.get("index"), int)}

    def _thermal_backoff_s(self, gpu: int) -> float:
        temp = self.thermal_temp.get(gpu, THERMAL_WARM_C)
        frac = (temp - THERMAL_WARM_C) / (THERMAL_HOT_C - THERMAL_WARM_C)
        return min(THERMAL_BACKOFF_MAX_S, max(THERMAL_BACKOFF_MIN_S,
                                              THERMAL_BACKOFF_MIN_S + frac * (THERMAL_BACKOFF_MAX_S - THERMAL_BACKOFF_MIN_S)))

    def _thermal_update(self, samples: dict[int, tuple[float | None, str]], now: float | None = None) -> None:
        if now is None:
            now = time.monotonic()
        detaches = []
        wake = False
        with self.cv:
            for gpu, (temp, throttle) in samples.items():
                if temp is None:
                    continue
                thr = throttle or ""
                self.thermal_temp[gpu] = temp
                self.thermal_throttle[gpu] = thr
                prev = self.thermal_state.get(gpu, THERMAL_OK)
                hw_hot = "hardware thermal" in thr.lower()
                sw_warm = "thermal" in thr.lower()
                if temp >= THERMAL_CRIT_C:
                    since = self.thermal_crit_since.setdefault(gpu, now)
                    new = THERMAL_CRIT if now - since >= THERMAL_CRIT_HOLD_S else THERMAL_HOT
                else:
                    self.thermal_crit_since.pop(gpu, None)
                    if temp >= THERMAL_HOT_C or hw_hot or (prev in (THERMAL_HOT, THERMAL_CRIT) and temp > THERMAL_HOT_CLEAR_C):
                        new = THERMAL_HOT
                    elif temp >= THERMAL_WARM_C or sw_warm or (prev == THERMAL_WARM and temp > THERMAL_WARM_CLEAR_C):
                        new = THERMAL_WARM
                    else:
                        new = THERMAL_OK
                if new == THERMAL_OK:
                    self.thermal_backoff_until.pop(gpu, None)
                if new != prev:
                    self.thermal_state[gpu] = new
                    wake = True
                    print(tagged("thermal", f"GPU {gpu}: {prev} -> {new} ({temp:g} C)"), flush=True)
                if new == THERMAL_CRIT and prev != THERMAL_CRIT:
                    for svc in list(self.pools):
                        active = self.active_replicas(svc)
                        if len(active) > 1 and any(self._replica_gpu(r) == gpu for r in active):
                            key = (id(svc), gpu)
                            if key not in self._thermal_detaching:
                                self._thermal_detaching.add(key)
                                detaches.append((svc, gpu, key))
            if any(until <= now for until in self.thermal_backoff_until.values()):
                wake = True
            if wake:
                self.cv.notify_all()
                if self.queue:
                    self._start_worker()
        for svc, gpu, key in detaches:
            try:
                print(tagged("thermal", f"GPU {gpu}: critical sustained, auto-detaching from {svc.model}"), flush=True)
                self.pool_detach(svc, gpu, wait=False)
            except Exception as e:
                print(tagged("thermal", f"GPU {gpu}: auto-detach failed: {e}"), flush=True)
            finally:
                with self.cv:
                    self._thermal_detaching.discard(key)

    def _thermal_tick(self) -> None:
        self._thermal_update(self._read_thermal_samples())

    def _replica_thermal_blocked(self, r, now: float) -> bool:
        gpu = self._replica_gpu(r)
        st = self.thermal_state.get(gpu, THERMAL_OK)
        if st in (THERMAL_HOT, THERMAL_CRIT):
            return True
        if now < self.thermal_backoff_until.get(gpu, 0.0):
            return True
        if st == THERMAL_WARM and self.in_flight[r] >= 1:
            return True
        return False

    def _replica_thermal_rank(self, r, now: float) -> int:
        gpu = self._replica_gpu(r)
        st = self.thermal_state.get(gpu, THERMAL_OK)
        if st in (THERMAL_HOT, THERMAL_CRIT):
            return 3
        if now < self.thermal_backoff_until.get(gpu, 0.0) or (st == THERMAL_WARM and self.in_flight[r] >= 1):
            return 2
        if st == THERMAL_WARM:
            return 1
        return 0

    def _effective_slots(self, r) -> int:
        return 1 if self.thermal_state.get(self._replica_gpu(r), THERMAL_OK) == THERMAL_WARM else self._replica_slots(r)

    def _has_admittable_replica(self, svc, now: float) -> bool:
        if svc in self.pools:
            return any(not self._replica_thermal_blocked(r, now) for r in self.active_replicas(svc))
        return not self._replica_thermal_blocked(svc, now)

    def _next_thermal_wait_s(self) -> float | None:
        now = time.monotonic()
        if not any(t.generation and not self._held_back(t.svc) and not self._has_admittable_replica(t.svc, now)
                   for t in self.queue):
            return None
        waits = []
        for t in self.queue:
            if not (t.generation and not self._held_back(t.svc) and not self._has_admittable_replica(t.svc, now)):
                continue
            replicas = self.active_replicas(t.svc) if t.svc in self.pools else [t.svc]
            for r in replicas:
                delta = self.thermal_backoff_until.get(self._replica_gpu(r), 0.0) - now
                if delta > 0:
                    waits.append(delta)
        return max(0.05, min(min(waits, default=THERMAL_HOLD_POLL_S), THERMAL_HOLD_POLL_S))

    def _affinity_takes(self, preferred, least, now: float | None = None,
                        recent_by_replica: collections.Counter | None = None) -> bool:
        """Whether the replica a session or a prompt head prefers takes the turn from the least loaded one. It does
        while it has a free slot; once it is full the turn goes to a sibling with room, and only when every replica
        is full does the queue on the warm cache keep the turn. A turn is granted only while some replica has room
        (`_has_slot`), so it is never bound to a full card while another one idles."""
        if now is None:
            now = time.monotonic()
        pref_blocked = self._replica_thermal_blocked(preferred, now)
        least_blocked = self._replica_thermal_blocked(least, now)
        if pref_blocked and not least_blocked:
            return False
        # Migrate sticky turns off a warmer replica onto a cooler replica that has room.
        if (not least_blocked
                and self._replica_thermal_rank(preferred, now) > self._replica_thermal_rank(least, now)
                and self.in_flight[least] < self._effective_slots(least)):
            return False
        # Don't stack concurrent sessions onto a smaller-slot secondary replica (e.g. GPU 1 @ 2 slots)
        # while a larger primary replica (e.g. GPU 0 @ 6 slots) is completely idle.
        if (not least_blocked
                and self._effective_slots(preferred) < self._effective_slots(least)
                and self.in_flight[preferred] >= 1
                and self.in_flight[least] == 0):
            return False
        # Under --pool-spread, rebalance sticky sessions when one replica is carrying a
        # multi-request pileup while a sibling has room (e.g. a brief burst on GPU 0 pinned
        # all incoming subagents to GPU 1). Threshold >= 2 prevents ping-pong on balanced
        # 2+2 workloads and keeps solo sessions sticky for KV cache reuse. The slot guard
        # also protects asymmetric pools (e.g. "6,2"): a larger replica's share is not
        # eroded toward a smaller sibling that merely has room.
        if (self.pool_spread
                and not least_blocked
                and self._effective_slots(preferred) <= self._effective_slots(least)
                and self.in_flight[least] < self._effective_slots(least)):
            if self.in_flight[preferred] - self.in_flight[least] >= 2:
                return False
            if (recent_by_replica is not None
                    and self.in_flight[preferred] >= 1
                    and self.in_flight[preferred] >= self.in_flight[least]
                    and recent_by_replica[preferred] - recent_by_replica[least] >= 2):
                return False
        if self.in_flight[preferred] < self._effective_slots(preferred):
            return True
        return self.in_flight[least] >= self._effective_slots(least)

    @staticmethod
    def _reading(replica) -> int:
        """The requests on `replica` with no token yet: reading their prompt, or waiting for the engine's one read."""
        lock, live = getattr(replica, "status_lock", None), getattr(replica, "live_reqs", None)
        if lock is None or not isinstance(live, dict):
            return 0
        with lock:
            return sum(1 for st, _ in live.values() if st.get("busy") and st.get("first_token") is None)

    def _replica_slots(self, replica) -> int:
        """The slots a replica generates at once: its engine's count (while it starts, the one it will have); one
        when it says nothing."""
        engine = getattr(replica, "engine", None)
        slots = getattr(engine, "expected_slots", None) or getattr(engine, "batch", 0)
        return slots if isinstance(slots, int) and slots > 0 else 1

    def _has_slot(self, turn: Turn) -> bool:
        """Whether `turn` finds a free slot for it on its model: a generation needs one on some replica, anything else
        none. Pools, queue limits and forced calls wait here for a slot. Otherwise a request goes at once and
        waits for its slot in its model (the engine's own first-come admission). Caller holds the lock."""
        # A forced call can release its engine slot between thinking and the tool pass. Keep later generations
        # here too until the whole turn ends, so they cannot take that slot between passes.
        wait_here = (turn.svc in self.pools or self.max_queue or self.queue_timeout
                     or turn.forced or self.forced_in_flight[turn.svc])
        if not (turn.generation and turn.holds and wait_here):
            return True
        now = time.monotonic()
        replicas = self.active_replicas(turn.svc) if turn.svc in self.pools else self.replicas_for(turn.svc)
        return any(not self._replica_thermal_blocked(r, now) and self.in_flight[r] < self._effective_slots(r)
                   for r in replicas)

    def _grant_batch(self, svc) -> None:
        """The queued requests for `svc` go now, in order, while each finds a slot. Caller holds the lock."""
        for turn in [t for t in self.queue if t.svc is svc]:
            if not self._has_slot(turn):
                if svc in self.pools:
                    continue   # a non-generation turn needs no replica slot
                break
            if turn.generation and not self._has_admittable_replica(svc, time.monotonic()):
                continue
            self.queue.remove(turn)
            self._grant(turn)
        self.cv.notify_all()

    def _fail_batch(self, svc, error: Exception) -> None:
        for turn in [t for t in self.queue if t.svc is svc]:
            self.queue.remove(turn)
            turn.state, turn.error = FAILED, error
        self.cv.notify_all()

    def _next_swap(self):
        """(the model to load next, the loaded models it ends) once its swap may start, else None; the queued requests
        of loaded models that nothing holds back go first. Caller holds the lock."""
        for svc in dict.fromkeys(t.svc for t in self.queue):
            if not self._held_back(svc) and (any(not t.generation for t in self.queue if t.svc is svc)
                                             or self._has_admittable_replica(svc, time.monotonic())):
                self._grant_batch(svc)
        head = next((t.svc for t in self.queue if t.svc not in self.active), None)
        if head is None or self._unloading:
            return None
        victims = self._victims(head)
        return None if any(self.busy[v] or self._pool_busy_ops(v) for v in victims) else (head, victims)

    def _run(self) -> None:
        while True:
            with self.cv:
                while True:
                    if self.stopping:
                        return
                    step = self._next_swap()
                    if step is not None:
                        break
                    self.cv.wait(self._next_thermal_wait_s())
                head, victims = step
                self.swap = {"svc": head, "from": ", ".join(v.model for v in victims) or None, "victims": victims,
                             "phase": "unloading" if victims else "loading", "since": time.time()}
                waiting = len(self.queue)
            failure = self._swap(victims[0] if victims else None, head, waiting, victims[1:])
            with self.cv:
                if failure is None:
                    self.active[head] = None
                    self.swaps += 1
                    self.errors.pop(id(head), None)
                    self._grant_batch(head)
                else:
                    self.errors[id(head)] = str(failure)
                    self._fail_batch(head, load_failure(head.model, failure))
                self.swap = None
                self.cv.notify_all()
