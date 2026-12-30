"""Multi-replica pool routing behind one server."""
from __future__ import annotations

import hashlib
import threading
import time
from unittest import mock

import json
import time
import unittest
from unittest.mock import Mock

from serve.adapted import AdaptedService
from serve.engine.errors import EngineDied, GpuBusy
from serve.router import Router
from serve.service import Service
from serve.tests.test_router import Base, SwapEngine


from serve.router_pool import REPLICA_DETACHED


class PoolRouting(Base):
    def make_router(self):
        primary = self.svcs["A"]
        second = SwapEngine(primary.tok, "A replica", self.events, reply="Think.</think>GPU one.")
        self.engines["A replica"] = second
        replica = Service(second, primary.tok, primary.template, model_name="A")
        primary.gpu_index, replica.gpu_index = 0, 1
        primary.gpu_indices, replica.gpu_indices = [0], [1]
        replica.share_model_state(primary)
        return Router(list(self.svcs.values()), pools={primary: [primary, replica]})

    def test_cache_clear_reaches_the_replica_still_loaded_after_idle_unload(self):
        primary = self.svcs["A"]
        self.router.current = primary
        replicas = self.router.pools[primary]
        figures = dict(conversations=3, ram_mib=12, disk_conversations=2, disk_mib=40)
        for idle, live in (replicas, replicas[::-1]):
            with self.subTest(idle=idle.gpu_index):
                idle.engine.restart()
                live.engine.restart()
                idle.last_request_at = time.time() - 120
                self.assertEqual(self.router.unload(idle, idle_for=60), "unloaded")
                live.engine.clear_cache = Mock(return_value=figures)
                status, raw = self.post("/v1/cache/clear", {})
                self.assertEqual(status, 200)
                live.engine.clear_cache.assert_called_once_with()
                body = json.loads(raw)
                self.assertEqual({k: body[k] for k in figures}, figures)
                rows = body["models"]
                self.assertEqual(rows[live.gpu_index], {"model": "A", "status": "ok", **figures})
                self.assertEqual(rows[idle.gpu_index]["status"], "error")
                self.assertIn("not loaded", rows[idle.gpu_index]["error"])

    def test_cache_clear_keeps_the_primary_error_only_if_no_replica_answers(self):
        first, second = self.router.pools[self.svcs["A"]]
        self.router.current = first
        first.engine.restart()
        second.engine.restart()
        first.engine.clear_cache = Mock(side_effect=TimeoutError("late"))
        second.engine.clear_cache = Mock(side_effect=EngineDied("ended"))
        status, raw = self.post("/v1/cache/clear", {})
        self.assertEqual((status, json.loads(raw)["error"]["message"]), (504, "late"))
        second.engine.clear_cache.assert_called_once_with()

        second.engine.clear_cache = Mock(return_value=dict(conversations=0, ram_mib=0, disk_conversations=0, disk_mib=0))
        status, raw = self.post("/v1/cache/clear", {})
        self.assertEqual(status, 200)
        rows = json.loads(raw)["models"]
        self.assertEqual(rows[0], {"model": "A", "status": "error", "error": "late"})
        self.assertEqual(rows[1]["status"], "ok")

    def test_external_wake_keeps_idle_replica_unloaded(self):
        idle, held = self.router.pools[self.svcs["A"]]
        self.router.current = idle
        for replica in (idle, held):
            replica.engine.restart()
            replica.engine.can_sleep = lambda: True
        idle.last_request_at = time.time() - 120
        self.assertEqual(self.router.unload(idle, idle_for=60), "unloaded")
        idle.engine.restart = Mock(side_effect=GpuBusy("the idle replica's GPU is occupied"))
        held.engine.sleep = lambda **_: setattr(held.engine, "asleep", True)
        held.engine.discard = held.engine.unload
        held.engine.wake = Mock(side_effect=lambda **_: setattr(held.engine, "asleep", False))

        status, raw = self.post("/sleep", {})
        self.assertEqual((status, json.loads(raw)), (200, {"status": "asleep"}))
        self.assertTrue(held.external_sleep)
        self.assertFalse(idle.external_sleep)
        for _ in range(2):
            status, raw = self.post("/wake", {})
            self.assertEqual((status, json.loads(raw)), (200, {"status": "awake"}))
        held.engine.wake.assert_called_once()

        self.assertEqual(self.post("/sleep", {})[0], 200)
        held.engine.unload()                            # the externally held engine can need a reload
        self.assertTrue(held.external_sleep)
        status, raw = self.post("/wake", {})
        self.assertEqual((status, json.loads(raw)), (200, {"status": "awake"}))
        self.assertTrue(held.loaded())
        self.assertFalse(held.external_sleep)
        self.assertIsNone(self.router.external_sleep)
        self.assertFalse(idle.loaded())
        idle.engine.restart.assert_not_called()

    def test_external_wake_reports_a_fully_idle_unloaded_pool(self):
        primary = self.svcs["A"]
        self.router.current = primary
        for replica in self.router.pools[primary]:
            replica.engine.restart()
            replica.last_request_at = time.time() - 120
            self.assertEqual(self.router.unload(replica, idle_for=60), "unloaded")
        status, raw = self.post("/wake", {})
        self.assertEqual((status, json.loads(raw)), (503, {"status": "not loaded"}))
        self.assertTrue(all(not r.loaded() for r in self.router.pools[primary]))

    def test_pool_monitor_includes_both_replicas_slots(self):
        primary = self.svcs["A"]
        first, second = self.router.pools[primary]
        for replica in (first, second):
            replica.engine.batch = 2
            replica.engine.up = True
            replica.engine.queue_depth = lambda: 0
            replica.engine.slot_view = lambda: None
        self.router.current = primary
        snap = self.router.metrics(primary, include_slots=True)
        self.assertEqual(snap["live"]["slots"], {"total": 4, "active": 0, "queue_depth": 0})
        self.assertEqual([r["slots"] for r in snap["replicas"]], [{"total": 2, "active": 0, "queue_depth": 0}] * 2)
        self.assertEqual([r["id"] for r in snap["slots"]], [0, 1, 2, 3])
        self.assertEqual(self.get("/slots")[1], snap["slots"])
        self.assertEqual(self.get("/props?model=A")[1]["total_slots"], 4)
        self.assertEqual(len(self.router.telemetry_extra()["slot_tok_s"]), 4)
        self.assertNotIn("slots", self.router.metrics(primary))

        adapter = AdaptedService(primary, "Style", "tone", {})
        self.router.adapted.append(adapter)
        status, metrics, _ = self.get("/metrics?model=Style")
        self.assertEqual(status, 200)
        self.assertEqual(metrics["engine"]["model"], "Style")
        self.assertEqual(metrics["live"]["slots"]["total"], self.get("/props?model=Style")[1]["total_slots"])
        self.assertEqual([r["gpu"] for r in metrics["replicas"]], [0, 1])
        self.assertEqual(self.router.metrics(adapter, include_slots=True)["slots"], snap["slots"])

        # A stopped primary has no rows. The live replica keeps its own pair of display numbers.
        first.engine.up = False
        snap = self.router.metrics(primary, include_slots=True)
        self.assertEqual([r["id"] for r in snap["slots"]], [2, 3])
        self.assertEqual(self.router.slot_rows(adapter), snap["slots"])
        self.assertEqual(self.get("/slots")[1], snap["slots"])

    def test_pool_concurrency_and_swap(self):
        replies = {}
        self.engines["A"].release.clear()
        self.engines["A replica"].release.clear()
        first = self.chat_later("A", replies, "first")
        self.wait_until(lambda: self.engines["A"].generating == 1)
        second = self.chat_later("A", replies, "second", session_id="independent-chat")
        self.wait_until(lambda: self.engines["A replica"].generating == 1)
        status, models, _ = self.get("/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual([row["id"] for row in models["data"]], ["A", "B"])
        status, metrics, _ = self.get("/metrics?model=A")
        self.assertEqual(status, 200)
        self.assertEqual([r["gpu"] for r in metrics["replicas"]], [0, 1])
        self.assertEqual(metrics["live"]["slots"], {"total": 2, "active": 2, "queue_depth": 0})
        self.assertEqual([r["slots"]["active"] for r in metrics["replicas"]], [1, 1])
        other = self.chat_later("B", replies, "other")
        self.wait_until(lambda: self.queued() == ["B"])
        self.assertEqual(self.post("/v1/unload", {"model": "A"})[0], 409)
        self.engines["A"].release.set()
        first.join(10)
        self.assertEqual(self.queued(), ["B"])
        self.engines["A replica"].release.set()
        second.join(10)
        other.join(10)
        self.assertEqual([replies[k][0] for k in ("first", "second", "other")], [200, 200, 200])
        self.assertEqual(json.loads(replies["second"][1])["model"], "A")
        self.assertIn("GPU one.", replies["second"][1])
        self.assertEqual(self.order(), [("start", "A"), ("start", "A replica"),
                                        ("end", "A"), ("end", "A replica"), ("start", "B")])
        metrics = self.get("/metrics?model=A")[1]
        self.assertEqual(metrics["totals"]["requests"], 2)
        self.assertEqual({(r["gpu"], r["slot"]) for r in metrics["requests"]}, {(0, 0), (1, 1)})

    def test_full_pool_allows_non_generation_while_generations_wait_in_order(self):
        primary = self.svcs["A"]
        self.router.max_queue = 2
        first = self.router.join(primary, generation=True)
        self.assertTrue(self.router.wait(first, 5))
        second = self.router.join(primary, generation=True)
        self.assertTrue(self.router.wait(second, 5))
        queued = self.router.join(primary, generation=True)
        other = self.router.join(primary)
        self.assertTrue(self.router.wait(other, 5))
        self.router.leave(other)
        later = self.router.join(primary, generation=True)
        self.assertEqual(self.queued(), ["A", "A"])
        self.router.leave(second)
        self.assertTrue(self.router.wait(queued, 5))
        self.assertIs(queued.replica, second.replica)
        self.assertEqual(self.queued(), ["A"])
        self.router.leave(first)
        self.assertTrue(self.router.wait(later, 5))
        for turn in (queued, later):
            self.router.leave(turn)

    def test_session_follows_its_replica_and_spreads_when_full(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]

        def join(session=None):
            turn = self.router.join(primary, generation=True, session=session)
            self.assertTrue(self.router.wait(turn, 5))
            return turn

        busy = join()
        first = join("conversation")
        self.assertIs(first.replica, replica)   # the primary is busy, the replica idle: the session starts there
        self.router.leave(busy)
        spread = join("conversation")
        self.assertIs(spread.replica, primary)  # the replica is full and the primary idle: the turn spreads
        queued = self.router.join(primary, generation=True, session="conversation")
        self.assertFalse(self.router.wait(queued, 0.2))  # both full: the turn waits unbound, on neither card
        self.router.leave(spread)
        self.assertTrue(self.router.wait(queued, 5))
        self.assertIs(queued.replica, primary)  # the warm card frees first: the session goes back to its cache
        later = self.router.join(primary, generation=True, session="conversation")
        self.assertFalse(self.router.wait(later, 0.2))
        self.router.leave(first)
        self.assertTrue(self.router.wait(later, 5))
        self.assertIs(later.replica, replica)   # the other card frees first: the turn takes it, not the warm queue
        for turn in (queued, later):
            self.router.leave(turn)
        followup = join("conversation")
        self.assertIs(followup.replica, replica)  # idle again: the session stays where it last ran
        self.router.leave(followup)

    def test_serial_new_sessions_alternate_idle_replicas(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]

        def visit(session, expected):
            turn = self.router.join(primary, generation=True, session=session)
            self.assertTrue(self.router.wait(turn, 5))
            self.assertIs(turn.replica, expected)
            self.router.leave(turn)

        for session, expected in (
            ("s1", primary),
            ("s2", replica),
            ("s1", primary),   # sticky follow-up must not advance the cursor
            ("s3", primary),
            ("s2", replica),   # sticky follow-up must not advance the cursor
            ("s4", replica),
        ):
            visit(session, expected)

    def test_anonymous_followup_uses_longest_prompt_prefix(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]

        def join(prefix):
            turn = self.router.join(primary, generation=True, prefix=prefix)
            self.assertTrue(self.router.wait(turn, 5))
            return turn

        shared = "System prompt shared by multiple conversations. "
        primary.engine.batch = replica.engine.batch = 3    # room for all four turns below
        other = join(shared + "Explain the surface of Venus.")
        busy = join("Unrelated question about an operating system.")
        self.assertIs(busy.replica, replica)
        more = join("What is the average depth of the Pacific?")
        self.assertIs(more.replica, primary)
        first = join(shared + "Explain the rings of Saturn.")
        # A replica with room keeps the shared prefix's turn though its sibling is less busy.
        self.assertIs(first.replica, primary)
        for turn in (other, busy, more, first):
            self.router.leave(turn)
        primary.engine.batch = replica.engine.batch = 0    # one slot each again
        # A full primary with an idle sibling spreads the turn instead of stacking the queue.
        other = join("Independent question about coral reefs.")
        first = join(shared + "Explain the rings of Saturn.")
        self.assertIs(first.replica, replica)  # the primary is full and the replica idle: the turn spreads
        seed = self.router.join(primary, generation=True, prefix=shared + "Explain the rings of Saturn. How old are they?")
        self.assertFalse(self.router.wait(seed, 0.2))  # both full: the turn waits unbound, on neither card
        self.router.leave(other)
        self.assertTrue(self.router.wait(seed, 5))
        self.assertIs(seed.replica, primary)  # the primary frees: the turn takes it
        for turn in (first, seed):
            self.router.leave(turn)
        followup = join(shared + "Explain the rings of Saturn. How old are they? How do we know?")
        self.assertIs(followup.replica, primary)  # idle again: the prefix stays with the replica that grew it
        self.router.leave(followup)

    def test_pool_spread_balances_prefix_matches_and_keeps_session_routing(self):
        self.router.pool_spread = True
        primary, replica = self.router.pools[self.svcs["A"]]
        primary.engine.batch = replica.engine.batch = 2

        def join(prefix="", session=None):
            turn = self.router.join(primary, generation=True, prefix=prefix, session=session)
            self.assertTrue(self.router.wait(turn, 5))
            return turn

        shared = "A long shared system prompt for several independent conversations. "
        independent = "A different conversation with its own long prefix."
        warm = join(shared + "original")
        self.router.leave(warm)
        turns = [join(shared + "followup") for _ in range(4)]
        self.assertEqual([turn.replica for turn in turns], [primary, replica, primary, replica])
        for turn in turns:
            self.router.leave(turn)

        busy = join(shared + "original, continued")
        seed = join(independent)
        self.assertIs(seed.replica, replica)
        self.router.leave(busy)
        self.router.leave(seed)

        # Both replicas are idle; the longer prefix on the second card wins.
        warm = join(independent + " Continued.")
        self.assertIs(warm.replica, replica)
        named = join(session="existing-session")
        self.assertIs(named.replica, primary)
        self.router.leave(warm)
        followup = join(session="existing-session")
        self.assertIs(followup.replica, primary)
        self.router.leave(named)
        self.router.leave(followup)

    def test_turn_avoids_a_replica_reading_a_prompt(self):
        primary, replica = self.router.pools[self.svcs["A"]]
        primary.engine.batch = replica.engine.batch = 2

        def join(session=None, prefix=""):
            turn = self.router.join(primary, generation=True, session=session, prefix=prefix)
            self.assertTrue(self.router.wait(turn, 5))
            return turn

        def reading(service, on):
            with service.status_lock:
                if on:
                    service.live_reqs[0] = ({"busy": True, "first_token": None}, None)
                else:
                    service.live_reqs.pop(0, None)

        named = join(session="conversation")
        self.assertIs(named.replica, primary)
        seed = join(prefix="A long system prompt. First question.")
        self.assertIs(seed.replica, replica)
        reading(primary, True)
        fresh = join()
        self.assertIs(fresh.replica, replica)  # equal load, the primary reads a prompt: the other card takes it
        self.router.leave(fresh)
        followup = join(session="conversation")
        self.assertIs(followup.replica, primary)  # a session keeps its card while that card reads
        self.router.leave(followup)
        reading(primary, False)
        reading(replica, True)
        hinted = join(prefix="A long system prompt. First question. Second question.")
        self.assertIs(hinted.replica, primary)  # a prompt head does not hold a turn behind a read
        self.router.leave(hinted)
        reading(replica, False)
        self.router.leave(seed)
        self.router.leave(named)

    def test_replica_with_room_keeps_its_requests(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        primary.engine.batch, replica.engine.batch = 3, 3   # replicas that serve three requests at once

        def join(session):
            turn = self.router.join(primary, generation=True, session=session)
            self.assertTrue(self.router.wait(turn, 5))
            return turn

        first = join("conversation")
        self.assertIs(first.replica, primary)
        second = join("conversation")
        self.assertIs(second.replica, primary)   # one slot taken, two free: the warm replica keeps the session
        third = join("conversation")
        self.assertIs(third.replica, primary)    # two taken, one free: still the warm replica
        fourth = join("conversation")
        self.assertIs(fourth.replica, replica)   # full now and the sibling idle: the turn spreads
        for turn in (first, second, third, fourth):
            self.router.leave(turn)

    def test_uneven_replicas_fill_by_share(self):
        # "max-running": "4,2": the replicas fill by how full they are, not by request count, so the smaller one
        # takes a third of the work and not half
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        primary.engine.batch, replica.engine.batch = 4, 2
        turns = []
        for _ in range(6):
            turn = self.router.join(primary, generation=True)
            self.assertTrue(self.router.wait(turn, 5))
            turns.append(turn)
        landed = [t.replica for t in turns]
        self.assertEqual(landed.count(primary), 4)
        self.assertEqual(landed.count(replica), 2)
        self.assertIs(landed[0], primary)        # both idle: the tie goes to the one with more slots
        for turn in turns:
            self.router.leave(turn)

    def test_idle_pool_resets_to_gpu0_first(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]

        def visit(t, session=None):
            with mock.patch("time.monotonic", return_value=t):
                turn = self.router.join(primary, generation=True, session=session)
                self.assertTrue(self.router.wait(turn, 5))
                replica_chosen = turn.replica
                self.router.leave(turn)
            return replica_chosen

        self.assertIs(visit(10.0, "s1"), primary)
        self.assertEqual(self.router.pool_session_cursors[primary], 1)
        self.assertIs(visit(200.0), primary)  # anonymous request after expiry
        self.assertIs(visit(200.0, "s2"), primary)

    def test_new_session_prefers_replica_with_fewer_active_sessions(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]

        def visit(t, session):
            with mock.patch("time.monotonic", return_value=t):
                turn = self.router.join(primary, generation=True, session=session)
                self.assertTrue(self.router.wait(turn, 5))
                replica_chosen = turn.replica
                self.router.leave(turn)
            return replica_chosen

        self.assertIs(visit(10.0, "s1"), primary)
        self.assertIs(visit(25.0, "s2"), replica)
        self.router.pool_session_cursors[primary] = 1
        self.assertIs(visit(45.0, "s3"), primary)  # s1 expired (35s > 30s), s2 still active (20s < 30s)

    def test_secondary_busy_spills_sticky_session_to_idle_primary(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        primary.engine.batch = 6
        replica.engine.batch = 2

        def join(session=None):
            turn = self.router.join(primary, generation=True, session=session)
            self.assertTrue(self.router.wait(turn, 5))
            return turn

        # Pin s1 and s2 onto the replica directly (session keys are hashed in join()).
        def pin(session):
            key = hashlib.blake2b(session.encode(), digest_size=16).digest()
            self.router.pool_sessions[primary][key] = replica
            self.router.pool_session_seen[primary][key] = time.monotonic()
        pin("s1")
        pin("s2")

        solo = join("s1")
        self.assertIs(solo.replica, replica)  # solo follow-up stays on the replica
        self.router.leave(solo)

        busy = join("s1")
        self.assertIs(busy.replica, replica)
        self.assertEqual(self.router.in_flight[replica], 1)
        self.assertEqual(self.router.in_flight[primary], 0)
        spilled = join("s2")
        self.assertIs(spilled.replica, primary)
        self.assertIs(self.router.pool_sessions[primary][hashlib.blake2b("s2".encode(), digest_size=16).digest()], primary)
        self.router.leave(busy)
        self.router.leave(spilled)

    def test_thermal_warm_migrates_sticky_session_to_cool_replica(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]

        def join(session):
            turn = self.router.join(primary, generation=True, session=session)
            self.assertTrue(self.router.wait(turn, 5))
            return turn

        # Pin s1 onto the replica (GPU 1) directly (session keys are hashed in join()).
        key = hashlib.blake2b("s1".encode(), digest_size=16).digest()
        self.router.pool_sessions[primary][key] = replica
        self.router.pool_session_seen[primary][key] = time.monotonic()
        self.assertEqual(self.router.in_flight[replica], 0)
        self.assertEqual(self.router.in_flight[primary], 0)
        self.assertEqual(self.router.thermal_backoff_until, {})
        with mock.patch("time.monotonic", return_value=100.0):
            self.router._thermal_update({0: (40, ""), 1: (79, "")}, now=100.0)
            turn = self.router.join(primary, generation=True, session="s1")
            self.assertTrue(self.router.wait(turn, 5))
            self.assertIs(turn.replica, primary)
            self.router.leave(turn)

    def test_leave_refreshes_session_activity_timestamp(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        with mock.patch("time.monotonic", return_value=0.0):
            turn = self.router.join(primary, generation=True, session="s1")
            self.assertTrue(self.router.wait(turn, 5))
            self.assertIs(turn.replica, primary)
        with mock.patch("time.monotonic", return_value=200.0):
            self.router.leave(turn)
        with mock.patch("time.monotonic", return_value=210.0):
            other = self.router.join(primary, generation=True, session="s2")
            self.assertTrue(self.router.wait(other, 5))
            self.assertIs(other.replica, replica)  # s1 still active on primary via leave refresh
            self.router.leave(other)

    def test_pool_spread_anonymous_round_robin_and_idle_reset(self):
        self.router.pool_spread = True
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        primary.engine.batch = replica.engine.batch = 2

        def anon(t, prefix):
            with mock.patch("time.monotonic", return_value=t):
                turn = self.router.join(primary, generation=True, prefix=prefix)
                self.assertTrue(self.router.wait(turn, 5))
                chosen = turn.replica
                self.router.leave(turn)
            return chosen

        landed = [anon(t, f"{word} unique prompt {t}") for t, word in
                  ((10.0, "alpha"), (11.0, "beta"), (12.0, "gamma"), (13.0, "delta"))]
        self.assertEqual(landed, [primary, replica, primary, replica])
        self.assertIs(anon(14.0, "epsilon unique prompt 14.0"), primary)
        self.assertEqual(self.router.pool_anon_cursors[primary], 1)
        self.assertIs(anon(100.0, "zeta unique prompt 100"), primary)  # idle >= POOL_IDLE_RESET_S resets

    def test_pool_spread_rebalances_four_sessions_pinned_to_one_gpu(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        self.router.pool_spread = True
        primary.engine.batch = replica.engine.batch = 4

        def pin(session):
            key = hashlib.blake2b(session.encode(), digest_size=16).digest()
            self.router.pool_sessions[primary][key] = replica
            self.router.pool_session_seen[primary][key] = time.monotonic()

        def join(session):
            turn = self.router.join(primary, generation=True, session=session)
            self.assertTrue(self.router.wait(turn, 5))
            return turn

        for session in ("s1", "s2", "s3", "s4"):
            pin(session)
        turns = [join(session) for session in ("s1", "s2", "s3", "s4")]
        landed = [t.replica for t in turns]
        self.assertEqual(landed.count(primary), 2)
        self.assertEqual(landed.count(replica), 2)
        pinned = self.router.pool_sessions[primary]
        self.assertEqual(sum(1 for rep in pinned.values() if rep is primary), 2)
        self.assertEqual(sum(1 for rep in pinned.values() if rep is replica), 2)
        for turn in turns:
            self.router.leave(turn)

        # No ping-pong once balanced 2+2: a session on primary with the replica idle stays sticky
        # (recent diff 0 < 2 and in_flight diff 1 < 2).
        s_on_primary = [session for session, turn in zip(("s1", "s2", "s3", "s4"), turns)
                        if turn.replica is primary]
        self.assertEqual(len(s_on_primary), 2)
        first = join(s_on_primary[0])
        self.assertIs(first.replica, primary)
        self.assertEqual(self.router.in_flight[primary], 1)
        self.assertEqual(self.router.in_flight[replica], 0)
        second = join(s_on_primary[1])
        self.assertIs(second.replica, primary)
        self.router.leave(first)
        self.router.leave(second)

    def test_pool_spread_rebalances_two_sessions_pinned_to_one_gpu_while_sibling_idle(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        self.router.pool_spread = True
        primary.engine.batch = replica.engine.batch = 4

        def pin(session):
            key = hashlib.blake2b(session.encode(), digest_size=16).digest()
            self.router.pool_sessions[primary][key] = replica
            self.router.pool_session_seen[primary][key] = time.monotonic()

        def join(session):
            turn = self.router.join(primary, generation=True, session=session)
            self.assertTrue(self.router.wait(turn, 5))
            return turn

        pin("s1")
        pin("s2")
        solo = join("s1")
        self.assertIs(solo.replica, replica)   # solo stays sticky for KV cache reuse
        self.assertEqual(self.router.in_flight[replica], 1)
        self.assertEqual(self.router.in_flight[primary], 0)
        spilled = join("s2")
        self.assertIs(spilled.replica, primary)  # pileup: recent diff 2 >= 2 while primary is idle
        self.router.leave(solo)
        self.router.leave(spilled)

        # A single solo session pinned to the replica stays sticky across sequential joins
        # while primary is idle (recent diff 1 < 2, in_flight diff 0 < 2).
        key = hashlib.blake2b("solo".encode(), digest_size=16).digest()
        self.router.pool_sessions[primary][key] = replica
        self.router.pool_session_seen[primary][key] = time.monotonic()
        for _ in range(3):
            solo = join("solo")
            self.assertIs(solo.replica, replica)
            self.assertEqual(self.router.in_flight[replica], 1)
            self.assertEqual(self.router.in_flight[primary], 0)
            self.router.leave(solo)

    def test_pool_spread_rebalances_shared_session_pileup(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        self.router.pool_spread = True
        primary.engine.batch = replica.engine.batch = 4

        def join():
            turn = self.router.join(primary, generation=True, session="shared")
            self.assertTrue(self.router.wait(turn, 5))
            return turn

        turns = [join() for _ in range(4)]
        landed = [t.replica for t in turns]
        self.assertEqual(landed.count(primary), 2)
        self.assertEqual(landed.count(replica), 2)
        for turn in turns:
            self.router.leave(turn)

    def test_pool_spread_preserves_asymmetric_6_2_share(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        self.router.pool_spread = True
        primary.engine.batch = 6
        replica.engine.batch = 2

        def pin(session, rep):
            key = hashlib.blake2b(session.encode(), digest_size=16).digest()
            self.router.pool_sessions[primary][key] = rep
            self.router.pool_session_seen[primary][key] = time.monotonic()

        for session in ("p1", "p2", "p3", "p4", "p5", "p6"):
            pin(session, primary)
        for session in ("r1", "r2"):
            pin(session, replica)

        def join(session):
            turn = self.router.join(primary, generation=True, session=session)
            self.assertTrue(self.router.wait(turn, 5))
            return turn

        first = join("p1")
        self.assertIs(first.replica, primary)
        self.assertEqual((self.router.in_flight[primary], self.router.in_flight[replica]), (1, 0))

        # p2 and p3 pile onto the larger replica while the smaller sibling sits idle: the
        # spread guard must not erode the 6:2 share (sequentially that spill lands 5:3,
        # concurrently 4:4).
        turns, granted = {}, []

        def pile(session):
            turn = self.router.join(primary, generation=True, session=session)
            granted.append(self.router.wait(turn, 5))
            turns[session] = turn

        threads = [threading.Thread(target=pile, args=(s,), daemon=True) for s in ("p2", "p3")]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        self.assertEqual(sorted(turns), ["p2", "p3"])
        self.assertTrue(all(granted))
        self.assertIs(turns["p2"].replica, primary)
        self.assertIs(turns["p3"].replica, primary)
        pinned = self.router.pool_sessions[primary]
        self.assertEqual(sum(1 for rep in pinned.values() if rep is primary), 6)
        self.assertEqual(sum(1 for rep in pinned.values() if rep is replica), 2)
        for turn in (first, turns["p2"], turns["p3"]):
            self.router.leave(turn)

    def test_thermal_warm_steers_away_and_adds_small_backoff(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        self.router._thermal_update({0: (79.0, ""), 1: (50.0, "")}, now=1000.0)
        turn = self.router.join(primary, generation=True, prefix="warm unique 1")
        self.assertTrue(self.router.wait(turn, 5))
        self.assertIs(turn.replica, replica)
        self.router.leave(turn)
        self.router._thermal_update({0: (79.0, ""), 1: (79.0, "")}, now=1001.0)
        turn = self.router.join(primary, generation=True, prefix="warm unique 2")
        self.assertTrue(self.router.wait(turn, 5))
        self.assertIs(turn.replica, primary)
        before = time.monotonic()
        self.router.leave(turn)
        after = time.monotonic()
        self.assertGreaterEqual(self.router.thermal_backoff_until[0], before + 1.5)
        self.assertLessEqual(self.router.thermal_backoff_until[0], after + 5.0)
        turn = self.router.join(primary, generation=True, prefix="warm unique 3")
        self.assertTrue(self.router.wait(turn, 5))
        self.assertIs(turn.replica, replica)
        self.router.leave(turn)

    def test_thermal_hot_pauses_and_resumes_with_hysteresis(self):
        primary = self.svcs["A"]
        self.router._thermal_update({0: (83.0, ""), 1: (83.0, "")}, now=1000.0)
        turn = self.router.join(primary, generation=True, prefix="hot unique 1")
        self.assertEqual(turn.state, "waiting")
        self.router._thermal_update({0: (78.0, ""), 1: (78.0, "")}, now=1001.0)
        self.assertEqual(self.router.thermal_state[0], "hot")
        self.assertEqual(turn.state, "waiting")
        self.router._thermal_update({0: (76.0, ""), 1: (76.0, "")}, now=1002.0)
        self.assertEqual(self.router.thermal_state[0], "ok")
        self.assertTrue(self.router.wait(turn, 5))
        self.router.leave(turn)

    def test_thermal_hot_spills_sticky_session_to_cool_replica(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        turn = self.router.join(primary, generation=True, session="s1")
        self.assertTrue(self.router.wait(turn, 5))
        self.assertIs(turn.replica, primary)
        self.router.leave(turn)
        self.router._thermal_update({0: (83.0, ""), 1: (50.0, "")}, now=1000.0)
        turn = self.router.join(primary, generation=True, session="s1")
        self.assertTrue(self.router.wait(turn, 5))
        self.assertIs(turn.replica, replica)
        self.router.leave(turn)

    def test_thermal_critical_auto_detaches_with_healthy_sibling(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        with mock.patch.object(self.router, "pool_detach") as detach:
            self.router._thermal_update({0: (50.0, ""), 1: (87.0, "")}, now=1000.0)
            self.assertEqual(self.router.thermal_state[1], "hot")
            detach.assert_not_called()
            self.router._thermal_update({0: (50.0, ""), 1: (87.0, "")}, now=1005.0)
            self.assertEqual(self.router.thermal_state[1], "critical")
            detach.assert_called_once_with(primary, 1, wait=False)
            detach.reset_mock()
            self.router.replica_state[primary] = REPLICA_DETACHED
            self.router._thermal_update({1: (87.0, "")}, now=2000.0)
            self.router._thermal_update({1: (87.0, "")}, now=2005.0)
            self.assertEqual(self.router.thermal_state[1], "critical")
            detach.assert_not_called()

    def test_pool_status_reports_thermal_fields(self):
        primary = self.svcs["A"]
        self.router._thermal_update({0: (79.0, ""), 1: (50.0, "")}, now=1000.0)
        self.router.thermal_backoff_until[0] = time.monotonic() + 2.0
        row = self.router.pool_status(primary)["replicas"][0]
        self.assertEqual(row["temp_c"], 79.0)
        self.assertEqual(row["thermal_state"], "warm")
        self.assertGreater(row["backoff_s"], 0)
        self.assertLessEqual(row["backoff_s"], 2.0)

    def test_thermal_75c_stays_ok_for_power_guard(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        replica.engine.batch = 2
        self.router._thermal_update({0: (50.0, ""), 1: (75.0, "")}, now=1000.0)
        self.assertEqual(self.router.thermal_state.get(1, "ok"), "ok")
        self.assertEqual(self.router._effective_slots(replica), replica.engine.batch)

    def test_uneven_pool_6_2_shifts_75pct_load_to_gpu0(self):
        self.router.pool_spread = True
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]
        primary.engine.batch, replica.engine.batch = 6, 2
        # Concurrent anonymous requests fill by slot share.
        turns = []
        for i in range(8):
            turn = self.router.join(primary, generation=True, prefix=f"unique prompt {i} " * 4)
            self.assertTrue(self.router.wait(turn, 5))
            turns.append(turn)
        landed = [t.replica for t in turns]
        self.assertIs(landed[0], primary)
        self.assertEqual(landed.count(primary), 6)
        self.assertEqual(landed.count(replica), 2)
        for turn in turns:
            self.router.leave(turn)
        # Serial new sessions after an idle gap also split 6/2, first on GPU 0.
        def visit(session):
            with mock.patch("time.monotonic", return_value=1000.0):
                turn = self.router.join(primary, generation=True, session=session)
                self.assertTrue(self.router.wait(turn, 5))
                chosen = turn.replica
                self.router.leave(turn)
            return chosen

        landed = [visit(f"s{i}") for i in range(1, 9)]
        self.assertIs(landed[0], primary)
        self.assertEqual(landed.count(primary), 6)
        self.assertEqual(landed.count(replica), 2)

    def test_detached_replica_session_restarts_and_purges_seen(self):
        primary = self.svcs["A"]
        replica = self.router.pools[primary][1]

        def visit(session):
            turn = self.router.join(primary, generation=True, session=session)
            self.assertTrue(self.router.wait(turn, 5))
            chosen = turn.replica
            self.router.leave(turn)
            return chosen

        self.assertIs(visit("s1"), primary)
        self.assertIs(visit("s2"), replica)
        sessions = self.router.pool_sessions[primary]
        seen = self.router.pool_session_seen[primary]
        # Detach first, while s2's pin on replica still exists: rejoining exercises the
        # preferred-not-in-active restart branch, not a fresh (already-purged) session.
        s2_key = next(k for k, v in sessions.items() if v is replica)
        self.router.replica_state[replica] = REPLICA_DETACHED
        self.assertIs(visit("s2"), primary)
        self.assertIs(sessions[s2_key], primary)  # pin restarted on the remaining replica
        self.assertIn(s2_key, seen)
        self.router.replica_state[replica] = "active"
        # Re-pin a session on replica, then purge and check both dicts.
        self.assertIs(visit("s3"), replica)
        replica_key = next(k for k, v in sessions.items() if v is replica)
        self.router._purge_affinity(primary, replica)
        self.assertNotIn(replica_key, sessions)
        self.assertNotIn(replica_key, seen)
        self.assertEqual(len(sessions), 2)
        # Eviction at POOL_SESSION_LIMIT drops the evicted key from seen too.
        sessions.clear()
        seen.clear()
        with mock.patch("serve.router_queue.POOL_SESSION_LIMIT", 2):
            visit("e1")
            visit("e2")
            evicted = next(iter(sessions))
            visit("e3")
        self.assertNotIn(evicted, sessions)
        self.assertNotIn(evicted, seen)
        self.assertEqual(len(sessions), 2)


    def test_partial_load_is_released_and_retried(self):
        self.engines["A replica"].fail = "replica failed"
        status, body = self.chat("A")
        self.assertEqual(status, 503)
        self.assertIn("replica failed", body)
        self.assertFalse(self.engines["A"].alive())
        self.engines["A replica"].fail = None
        self.assertEqual(self.chat("A")[0], 200)
        self.wait_until(lambda: not self.router.busy[self.svcs["A"]])    # the reply is out before the request leaves
        self.assertEqual(self.post("/v1/unload", {"model": "A"})[0], 200)
        self.assertFalse(any(self.engines[name].alive() for name in ("A", "A replica")))

    def test_adapter_metrics_after_primary_detach_come_from_the_surviving_replica(self):
        primary = self.svcs["A"]
        first, second = self.router.pools[primary]
        first.engine.info = {"ctx_marker": 0}
        second.engine.up = True
        second.engine.batch = 2
        second.engine.queue_depth = lambda: 0
        second.engine.slot_view = lambda: None
        second.engine.info = {"ctx_marker": 1}
        adapter = AdaptedService(primary, "Style", "tone", {})
        self.router.adapted.append(adapter)
        self.assertEqual(self.router.pool_detach(primary, 0)["status"], "detached")
        status, metrics, _ = self.get("/metrics?model=Style")
        self.assertEqual(status, 200)
        self.assertEqual(metrics["engine"]["model"], "Style")
        self.assertEqual(metrics["engine"]["ctx_marker"], 1)      # the GPU 1 replica's engine, not the detached one
        self.assertEqual([row["gpu"] for row in metrics["replicas"]], [1])

    def test_dialect_rebind_updates_format_kwargs(self):
        import io
        import threading
        from serve.handler_chat import ChatRoutes

        class _D:
            def __init__(self, key):
                self.key = key
            openai_to_messages = staticmethod(lambda req: ([], [], {}))
            def format_kwargs(self, fmt):
                return {self.key: True}

        class _FakeSvc:
            def __init__(self):
                self.engine = Mock(info={})
                self.dialect = _D("old_fmt")
                self.monitor = Mock()
                self.monitor.capture = lambda g, kind: g
                self.prepare_kw = None
            chat_tools = Service.chat_tools
            def require_grammar(self, fmt):
                pass
            def require_more_samplers(self, req):
                pass
            def grammar_for(self, *a, **kw):
                return None
            def reasoning_budget(self, req):
                return 0
            def load(self):
                pass
            def prepare(self, *a, **kw):
                self.prepare_kw = a[2]
                return [1], False, 16

        class _H(ChatRoutes):
            def __init__(self, svc):
                self.svc, self.wfile = svc, io.BytesIO()
                self.headers, self.command, self.path = {}, "POST", "/v1/chat/completions"
                self.live = None
            def _explicit_grammar(self, req, g, tools=None):
                return g
            def _open_live(self, *a, **kw):
                pass
            def _take_turn(self, *a, **kw):                      # the turn binds a replica of another dialect
                self.svc.dialect = _D("new_fmt")
            def _image_access(self):
                return None
            def _sse(self):
                pass
            def _client_cancel(self):
                return threading.Event()
            def _session_id(self, req):
                return None
            def _pin_session(self):
                return False
            def _session_date_kw(self, kw, req, session, *, pin: bool = True):
                return kw, (lambda: None)
            def _json(self, code, body):
                pass

        svc = _FakeSvc()
        h = _H(svc)
        with mock.patch("serve.handler_chat.openai_chunks", side_effect=lambda *a, **kw: (_ for _ in ())), \
                mock.patch("serve.handler_chat.openai_collect", return_value={}):
            h._openai({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64,
                       "response_format": {"type": "json_object"}})
        self.assertNotIn("old_fmt", svc.prepare_kw)              # the pre-rebind dialect's key is gone
        self.assertTrue(svc.prepare_kw["new_fmt"])               # the bound dialect's key is passed


if __name__ == "__main__":
    unittest.main()
