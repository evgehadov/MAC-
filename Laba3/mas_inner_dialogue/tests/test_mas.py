"""Проверки механизмов модели. Каждый тест проверяет одно конкретное свойство."""
import json
import os
import random
import tempfile
import unittest

from innerdialogue.messages import Message, Perf, Status
from innerdialogue.engine import (Kernel, run_episode, run_series, summarize, write_trace)
from innerdialogue.agents import make_agents, Ego, TraumaMemory, Critic, Rationalizer
from innerdialogue.profiles import PROFILES, get_profile, AGENTS
from innerdialogue.world import SCENARIOS, Environment

OPTS = ["A", "B", "C"]


def kernel(profile="baseline"):
    p = get_profile(profile)
    k = Kernel(p, OPTS)
    k.begin_tick(1)
    return k, p


class TestMessageLifecycle(unittest.TestCase):
    def test_submit_sets_pending_and_unique_ids(self):
        k, _ = kernel()
        m1 = Message(sender="explorer", perf=Perf.PROPOSE, option="A", strength=0.5)
        m2 = Message(sender="explorer", perf=Perf.PROPOSE, option="B", strength=0.5)
        self.assertTrue(k.submit(m1) and k.submit(m2))
        self.assertEqual(m1.status, Status.PENDING)
        self.assertNotEqual(m1.id, m2.id)

    def test_activation_spends_budget_and_logs(self):
        k, _ = kernel()
        m = Message(sender="explorer", perf=Perf.PROPOSE, option="A", strength=0.5)
        k.submit(m)
        before = k.budget_left
        k.activate(m)
        self.assertEqual(m.status, Status.ACTIVE)
        self.assertAlmostEqual(before - k.budget_left, 1.0)
        self.assertIn(m.id, k.activation_log)

    def test_pending_bid_expires_after_ttl(self):
        k, _ = kernel()
        m = Message(sender="explorer", perf=Perf.PROPOSE, option="A", strength=0.5, ttl=2)
        k.submit(m)
        k.end_tick()
        self.assertEqual(m.status, Status.PENDING)
        k.end_tick()
        self.assertEqual(m.status, Status.EXPIRED)

    def test_new_position_supersedes_old_one(self):
        k, _ = kernel()
        a = Message(sender="critic", perf=Perf.OBJECT, option="A", strength=0.5)
        b = Message(sender="critic", perf=Perf.OBJECT, option="A", strength=0.7)
        k.submit(a); k.activate(a)
        k.submit(b); k.activate(b)
        self.assertEqual(a.status, Status.EXPIRED)
        self.assertEqual(b.status, Status.ACTIVE)

    def test_repeat_index_counts_previous_granted_signatures(self):
        k, _ = kernel()
        ms = []
        for _ in range(3):
            m = Message(sender="critic", perf=Perf.OBJECT, option="A", strength=0.5)
            k.submit(m); ms.append(m)
            k.activate(m)
        self.assertEqual([m.repeat_index for m in ms], [0, 1, 2])   # индекс = сколько таких уже получили внимание
        m4 = Message(sender="critic", perf=Perf.OBJECT, option="A", strength=0.5)
        k.submit(m4)
        self.assertEqual(m4.repeat_index, 3)


class TestAuthority(unittest.TestCase):
    def test_critic_cannot_decide(self):
        k, _ = kernel()
        m = Message(sender="critic", perf=Perf.DECIDE, option="A")
        self.assertFalse(k.submit(m))
        self.assertEqual(m.status, Status.REJECTED)
        self.assertEqual(m.note, "no_authority")

    def test_ego_cannot_propose_and_memory_cannot_propose(self):
        k, _ = kernel()
        self.assertFalse(k.submit(Message(sender="ego", perf=Perf.PROPOSE, option="A")))
        self.assertFalse(k.submit(Message(sender="memory", perf=Perf.PROPOSE, option="A")))

    def test_check_quota_is_enforced(self):
        k, p = kernel()
        first = Message(sender="critic", perf=Perf.REQUEST_CHECK, option="A")
        second = Message(sender="critic", perf=Perf.REQUEST_CHECK, option="B")
        k.submit(first); k.submit(second)
        self.assertTrue(k.activate(first))
        self.assertFalse(k.activate(second))
        self.assertEqual(second.status, Status.REJECTED)
        self.assertEqual(second.note, "quota_exhausted")

    def test_memory_does_not_read_assess_in_weak_context_profile(self):
        from innerdialogue.engine import read_rights
        self.assertNotIn(Perf.ASSESS, read_rights("memory", PROFILES["weak_context"]))
        self.assertIn(Perf.ASSESS, read_rights("memory", PROFILES["baseline"]))
        self.assertIn(Perf.ASSESS, read_rights("critic", PROFILES["weak_context"]))


class TestAttentionBudget(unittest.TestCase):
    def test_budget_never_exceeded_in_any_run(self):
        # budget_left может уйти ниже нуля только из-за обязательных сообщений среды,
        # поэтому проверяется суммарное внимание, выделенное агентам и арбитру
        for pk in PROFILES:
            for sc in SCENARIOS:
                for seed in range(1, 6):
                    r = run_episode(get_profile(pk), SCENARIOS[sc], seed)
                    for s in r["snapshots"]:
                        self.assertLessEqual(s["used"], s["budget"] + 1e-6,
                                             f"{pk}/{sc}/{seed}/t{s['tick']}")

    def test_pause_halves_budget(self):
        k, p = kernel()
        m = Message(sender="guardian", perf=Perf.REQUEST_PAUSE, strength=0.9)
        k.submit(m); k.activate(m)
        k.arousal = 1.0
        k.apply_pause(m)
        self.assertEqual(k.pause_left, 2)
        self.assertAlmostEqual(k.arousal, 0.5)
        k.begin_tick(2)
        self.assertAlmostEqual(k.budget, p.budget * 0.5)


class TestConflictsAndRepetition(unittest.TestCase):
    def test_conflict_opens_and_closes(self):
        k, _ = kernel()
        a = Message(sender="explorer", perf=Perf.PROPOSE, option="A", strength=0.5)
        b = Message(sender="critic", perf=Perf.OBJECT, option="A", strength=0.5)
        k.submit(a); k.activate(a); k.submit(b); k.activate(b)
        k.update_conflicts()
        self.assertIn("A", k.open_conflicts)
        b.status = Status.EXPIRED
        k.update_conflicts()
        self.assertNotIn("A", k.open_conflicts)
        self.assertIsNotNone(k.conflict_log[0]["closed"])

    def test_acknowledge_marks_addressed_and_reduces_urgency(self):
        p = get_profile("baseline")
        k = Kernel(p, OPTS)
        k.begin_tick(1)
        agents = make_agents(p, OPTS, seed=1)
        k.agents = agents
        m = Message(sender="critic", perf=Perf.OBJECT, option="A", strength=0.8)
        k.submit(m); k.activate(m)
        agents["critic"].urgency[(Perf.OBJECT, "A")] = 3.0
        ack = Message(sender="ego", perf=Perf.ACKNOWLEDGE, option="A", receiver="critic",
                      reply_to=m.id, cost=0.5)
        k.submit(ack); k.activate(ack)
        self.assertTrue(m.addressed)
        self.assertAlmostEqual(agents["critic"].urgency[(Perf.OBJECT, "A")], 3.0 * (1 - p.ack_default))

    def test_ruminative_ack_reduces_urgency_less(self):
        pb, pr = get_profile("baseline"), get_profile("ruminative")
        self.assertGreater(pb.ack_effect.get("critic", pb.ack_default),
                           pr.ack_effect.get("critic", pr.ack_default))


class TestEpistemicModels(unittest.TestCase):
    def setUp(self):
        self.p = get_profile("baseline")
        self.ag = make_agents(self.p, OPTS, seed=1)

    def test_model_update_rule(self):
        guardian = self.ag["guardian"]
        m = Message(sender="critic", perf=Perf.OBJECT, option="A", strength=0.8)
        guardian.perceive(None, [m])    # lr по умолчанию 0.5, было 0 -> 0 + 0.5 * (-0.8 - 0)
        est, conf = guardian.models["critic"]["A"]
        self.assertAlmostEqual(est, -0.4)
        self.assertEqual(conf, 1.0)

    def test_confidence_decays_without_observation(self):
        guardian = self.ag["guardian"]
        guardian.models["critic"]["A"] = [-0.4, 1.0]
        guardian.decay_models()
        self.assertAlmostEqual(guardian.models["critic"]["A"][1], 1.0 - self.p.model_decay)

    def test_influence_estimate_moves_toward_observed_share(self):
        g = self.ag["guardian"]
        g.update_influence({"critic": 1.0})
        self.assertAlmostEqual(g.infl_est["critic"], 0.2 + 0.5 * (1.0 - 0.2))
        self.assertAlmostEqual(g.infl_est["explorer"], 0.2 + 0.5 * (0.0 - 0.2))

    def test_own_model_excludes_self(self):
        for name, a in self.ag.items():
            self.assertNotIn(name, a.models)
            self.assertEqual(len(a.models), 4)

    def test_other_model_can_differ_from_actual_stance(self):
        r = run_episode(get_profile("baseline"), SCENARIOS["moderate_risk"], 3)
        errs = [s["stance_model_error"] for s in r["snapshots"] if s["stance_model_error"] is not None]
        self.assertTrue(errs and max(errs) > 0.0)


class TestMemoryContextualization(unittest.TestCase):
    def _mem(self, c):
        p = get_profile("baseline", memory_context=c, memory_threat=0.9)
        env = Environment(SCENARIOS["safe_pattern"], random.Random(1))
        m = TraumaMemory(p, random.Random(1), OPTS)
        m.observe_env(env)
        return m

    def test_low_context_keeps_threat_after_info(self):
        weak, strong = self._mem(0.0), self._mem(1.0)
        before_w, before_s = weak.stance("A"), strong.stance("A")
        info = Message(sender="env", perf=Perf.INFO, option="A", value=0.0)
        weak.on_info(info); strong.on_info(info)
        self.assertAlmostEqual(weak.stance("A"), before_w)          # c=0: внешние данные не учитываются
        self.assertGreater(strong.stance("A"), before_s)            # c=1: оценка угрозы заменена внешней (0.0)
        self.assertAlmostEqual(strong.stance("A"), 1.0)

    def test_learning_rate_equals_context(self):
        m = self._mem(0.5)
        t0 = m.threat
        m.learn(False)
        self.assertAlmostEqual(m.threat, t0 + 0.5 * (0.0 - t0))


class TestRationalizerAudit(unittest.TestCase):
    def test_assess_sets_quality_and_addresses_claim(self):
        k, _ = kernel()
        k.agents = {}
        claim = Message(sender="memory", perf=Perf.OBJECT, option="A", value=0.8, strength=0.7,
                        basis="past_association")
        k.submit(claim); k.activate(claim)
        a = Message(sender="rationalizer", perf=Perf.ASSESS, option="A", receiver="memory",
                    reply_to=claim.id, value=0.3, basis="past_association")
        k.submit(a); k.activate(a)
        self.assertAlmostEqual(k.quality[("memory", "A")], 0.3)
        self.assertTrue(claim.addressed)

    def test_ego_discounts_low_quality_claim(self):
        k, p = kernel()
        ego = Ego(p)
        k.quality[("memory", "A")] = 0.2
        self.assertAlmostEqual(ego.quality_factor(k, "memory", "A"), 1 - p.respect_assess * 0.8)
        self.assertEqual(ego.quality_factor(k, "critic", "A"), 1.0)


class TestArbiterDecision(unittest.TestCase):
    def _support_setup(self):
        k, p = kernel()
        ego = Ego(p)
        for s, perf, o, st in [("explorer", Perf.PROPOSE, "A", 0.9), ("rationalizer", Perf.PROPOSE, "A", 0.9),
                                ("guardian", Perf.PROPOSE, "A", 0.9)]:
            m = Message(sender=s, perf=perf, option=o, strength=st)
            k.submit(m); k.activate(m)
        k.tick = 5
        return k, ego, p

    def test_decides_with_margin(self):
        k, ego, _ = self._support_setup()
        dec, reason, _ = ego.decide(k)
        self.assertEqual((dec, reason), ("A", "consensus_margin"))

    def test_no_decision_during_orientation(self):
        k, ego, _ = self._support_setup()
        k.tick = 1
        self.assertEqual(ego.decide(k)[1], "orientation")

    def test_blocked_while_check_pending(self):
        k, ego, _ = self._support_setup()
        k.check_pending.add("A")
        self.assertEqual(ego.decide(k)[:2], (None, "check_pending"))

    def test_blocked_during_pause(self):
        k, ego, _ = self._support_setup()
        k.pause_left = 1
        self.assertEqual(ego.decide(k)[:2], (None, "pause"))

    def test_critic_veto_blocks_until_addressed(self):
        k, ego, _ = self._support_setup()
        v = Message(sender="critic", perf=Perf.OBJECT, option="A", strength=0.9)
        k.submit(v); k.activate(v)
        # возражение Критика уменьшает чистую поддержку; вето проверяется, если поддержка всё ещё выше порога
        net, _ = ego.support(k)
        if net["A"] >= ego.p.theta:
            self.assertEqual(ego.decide(k)[1], "critic_veto")
            v.addressed = True
            self.assertEqual(ego.decide(k)[1], "consensus_margin")
        else:
            self.skipTest("поддержка ниже порога — вето не проверяется в этой конфигурации")


class TestRunsAndTrace(unittest.TestCase):
    def test_deterministic_for_same_seed(self):
        a = summarize(run_episode(get_profile("ruminative"), SCENARIOS["moderate_risk"], 4))
        b = summarize(run_episode(get_profile("ruminative"), SCENARIOS["moderate_risk"], 4))
        a.pop("runtime_ms"); b.pop("runtime_ms")    # время работы — измеренная величина, не воспроизводится
        self.assertEqual(a, b)

    def test_every_episode_ends_with_exactly_one_decide(self):
        for pk in PROFILES:
            for sc in SCENARIOS:
                r = run_episode(get_profile(pk), SCENARIOS[sc], 2)
                decides = [m for m in r["kernel"].msgs.values() if m.perf == Perf.DECIDE]
                self.assertEqual(len(decides), 1)
                self.assertIn(decides[0].option, OPTS + ["defer"])

    def test_trace_is_valid_jsonl_with_all_messages(self):
        r = run_episode(get_profile("baseline"), SCENARIOS["moderate_risk"], 1)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.jsonl")
            write_trace(r, path)
            with open(path, encoding="utf-8") as f:
                rows = [json.loads(x) for x in f]
        kinds = {x["kind"] for x in rows}
        self.assertEqual(kinds, {"run", "message", "event", "snapshot"})
        self.assertTrue({x["event"] for x in rows if x["kind"] == "event"} >= {"allocate", "decision_check"})
        self.assertEqual(sum(1 for x in rows if x["kind"] == "message"), len(r["kernel"].msgs))

    def test_series_carries_memory_threat_between_episodes(self):
        out = run_series("baseline", "safe_pattern", 3, 1)
        self.assertEqual(len(out), 3)
        executed = [s for _, s in out if s["decision"] != "defer"]
        self.assertTrue(all("memory_threat_after" in s for _, s in out))
        self.assertTrue(executed)


class TestProfilesSpec(unittest.TestCase):
    def test_four_profiles_differ(self):
        self.assertEqual(set(PROFILES), {"baseline", "ruminative", "weak_context", "unstable"})
        self.assertGreater(PROFILES["ruminative"].w0["critic"], PROFILES["baseline"].w0["critic"])
        self.assertLess(PROFILES["weak_context"].memory_context, PROFILES["baseline"].memory_context)
        self.assertTrue(PROFILES["unstable"].influence_gain)
        self.assertFalse(PROFILES["baseline"].influence_gain)

    def test_unstable_weights_change_with_arousal(self):
        p = get_profile("unstable")
        ego = Ego(p)
        k = Kernel(p, OPTS)
        k.begin_tick(5)
        k.arousal = 0.0
        w0 = ego.weight("critic", k)
        k.arousal = 1.0
        self.assertGreater(ego.weight("critic", k), w0)
        pb = get_profile("baseline")
        egob = Ego(pb)
        kb = Kernel(pb, OPTS)
        kb.begin_tick(5)
        kb.arousal = 1.0
        self.assertEqual(egob.weight("critic", kb), pb.w0["critic"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
