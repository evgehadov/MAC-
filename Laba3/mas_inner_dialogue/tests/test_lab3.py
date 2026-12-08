"""Проверки механизмов лабораторной работы №3: репутация, нормы и санкции, переговоры и арбитраж."""
import csv
import math
import os
import unittest

from innerdialogue.messages import Message, Perf, Status
from innerdialogue.engine import Kernel, run_episode, summarize3, run_series3
from innerdialogue.agents import Ego, make_agents
from innerdialogue.lab3 import (CONDITIONS, Lab3Params, Monitor, Reputation, SeriesState, negotiate)
from innerdialogue.profiles import AGENTS, PROFILES, get_profile
from innerdialogue.world import SCENARIOS

OPTS = ["A", "B", "C"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def kernel(profile="baseline"):
    p = get_profile(profile)
    k = Kernel(p, OPTS)
    k.begin_tick(1)
    return k, p


def position(k, sender, perf, option, value=0.5, stance=0.5, strength=0.5):
    m = Message(sender=sender, perf=perf, option=option, value=value, strength=strength, stance=stance)
    k.submit(m)
    k.activate(m)
    return m


class FakeAgent:
    """Агент с заданными оценками вариантов: для проверки протокола переговоров."""
    def __init__(self, u):
        self.u = u

    def stance(self, o):
        return self.u[o]


def fake_agents(table):
    return {a: FakeAgent(table[a]) for a in AGENTS}


class TestReputation(unittest.TestCase):
    def test_initial_and_beta_formula(self):
        r = Reputation()
        self.assertEqual(r.E("critic"), 0.5)
        self.assertEqual(r.factor("critic"), 1.0)
        r.r["critic"], r.s["critic"] = 3, 1
        self.assertAlmostEqual(r.E("critic"), 4 / 6)
        self.assertAlmostEqual(r.factor("critic"), 8 / 6)

    def test_forgetting(self):
        r = Reputation(gamma=0.5)
        r.r["memory"], r.s["memory"] = 4, 2
        r.end_episode()
        self.assertEqual((r.r["memory"], r.s["memory"]), (2.0, 1.0))

    def test_claim_check_uses_only_risk_comparable_agents_and_tolerance(self):
        k, _ = kernel()
        r = Reputation()
        position(k, "critic", Perf.OBJECT, "A", value=0.55)         # |0.55-0.30| = 0.25 > 0.2: не подтверждено
        position(k, "memory", Perf.OBJECT, "A", value=0.40)         # 0.10 <= 0.2: подтверждено
        position(k, "guardian", Perf.OBJECT, "A", value=0.90)       # нагрузка, не риск: не проверяется
        position(k, "explorer", Perf.PROPOSE, "A", value=0.90)      # польза: не проверяется
        r.check_claims(k, "A", 0.30, 0.2)
        self.assertEqual((r.r["critic"], r.s["critic"]), (0, 1))
        self.assertEqual((r.r["memory"], r.s["memory"]), (1, 0))
        for a in ("guardian", "explorer", "rationalizer"):
            self.assertEqual((r.r[a], r.s[a]), (0, 0))

    def test_outcome_update(self):
        k, _ = kernel()
        position(k, "critic", Perf.OBJECT, "A")
        position(k, "explorer", Perf.PROPOSE, "A")
        r = Reputation()
        r.update_outcome(k, "A", outcome_bad=True)       # предостерегал Критик — он прав
        self.assertEqual((r.r["critic"], r.s["critic"], r.r["explorer"], r.s["explorer"]), (1, 0, 0, 1))
        r2 = Reputation()
        r2.update_outcome(k, "A", outcome_bad=False)     # исход хороший — прав Исследователь
        self.assertEqual((r2.r["critic"], r2.s["critic"], r2.r["explorer"], r2.s["explorer"]), (0, 1, 1, 0))

    def test_reputation_scales_weight_and_veto_access(self):
        k, p = kernel()
        ego = Ego(p)
        base = ego.weight("critic", k)
        k.rep_factor = {"critic": 0.5}
        self.assertAlmostEqual(ego.weight("critic", k), base * 0.5)
        # вето: при запрете доступа возражение Критика решение не блокирует
        for s, o in (("explorer", "A"), ("rationalizer", "A"), ("guardian", "A")):
            position(k, s, Perf.PROPOSE, o, strength=0.9)
        position(k, "critic", Perf.OBJECT, "A", strength=0.9)
        k.tick = 5
        k.rep_factor = {}
        self.assertEqual(ego.decide(k)[1], "critic_veto")
        k.veto_allowed = False
        self.assertEqual(ego.decide(k)[1], "consensus_margin")


class TestNormsAndSanctions(unittest.TestCase):
    def test_repeat_without_new_grounds_is_detected_only_below_eps(self):
        k, p = kernel()
        mon = Monitor(Lab3Params(), norms_on=False, rep=None)
        m1 = position(k, "critic", Perf.OBJECT, "A", stance=-0.5)
        mon.on_grants(k, [m1])
        m2 = position(k, "critic", Perf.OBJECT, "A", stance=-0.55)     # изменение 0,05 < 0,15
        mon.on_grants(k, [m2])
        self.assertEqual(mon.repeat_viol, 1)
        m3 = position(k, "critic", Perf.OBJECT, "A", stance=-0.9)       # новое основание: изменение 0,35
        mon.on_grants(k, [m3])
        self.assertEqual(mon.repeat_viol, 1)

    def test_measurement_without_sanctions(self):
        k, _ = kernel()
        mon = Monitor(Lab3Params(), norms_on=False, rep=None)
        for st in (-0.5, -0.5):
            mon.on_grants(k, [position(k, "critic", Perf.OBJECT, "A", stance=st)])
        self.assertEqual(mon.repeat_viol, 1)
        self.assertEqual(mon.sanctions, 0)
        self.assertEqual(k.sanction, {})

    def test_sanction_reduces_weight_for_limited_time(self):
        k, p = kernel()
        ego = Ego(p)
        base = ego.weight("critic", k)
        mon = Monitor(Lab3Params(), norms_on=True, rep=None)
        for st in (-0.5, -0.5):
            mon.on_grants(k, [position(k, "critic", Perf.OBJECT, "A", stance=st)])
        self.assertEqual(mon.sanctions, 1)
        self.assertAlmostEqual(ego.weight("critic", k), base * 0.5)    # такт 1: санкция действует
        k.tick = 3
        self.assertAlmostEqual(ego.weight("critic", k), base * 0.5)    # до такта 1+2 включительно
        k.tick = 4
        self.assertAlmostEqual(ego.weight("critic", k), base)          # истекла

    def test_dominance_window_and_minimum_total(self):
        k, _ = kernel()
        mon = Monitor(Lab3Params(), norms_on=False, rep=None)
        mk = lambda s: Message(sender=s, perf=Perf.JUSTIFY, cost=1.0)
        mon.on_grants(k, [mk("critic"), mk("critic"), mk("critic")])        # всего 3 < 5: не проверяется
        self.assertEqual(mon.dominance_viol, 0)
        mon.on_grants(k, [mk("critic"), mk("guardian")])                    # всего 5; Критик 4/5 = 0,8 > 0,4
        self.assertEqual(mon.dominance_viol, 1)

    def test_even_attention_is_not_a_violation(self):
        k, _ = kernel()
        mon = Monitor(Lab3Params(), norms_on=False, rep=None)
        mk = lambda s: Message(sender=s, perf=Perf.JUSTIFY, cost=1.0)
        mon.on_grants(k, [mk(a) for a in AGENTS])
        mon.on_grants(k, [mk(a) for a in AGENTS])
        self.assertEqual(mon.dominance_viol, 0)

    def test_reputational_sanction_only_with_reputation(self):
        k, _ = kernel()
        rep = Reputation()
        mon = Monitor(Lab3Params(), norms_on=True, rep=rep)
        for st in (-0.5, -0.5):
            mon.on_grants(k, [position(k, "critic", Perf.OBJECT, "A", stance=st)])
        self.assertEqual(rep.s["critic"], 1)
        self.assertEqual(k.rep_factor["critic"], rep.factor("critic"))


class TestNegotiation(unittest.TestCase):
    P = Lab3Params()

    def run_neg(self, table, profile="baseline"):
        k, p = kernel(profile)
        ego = Ego(p)
        res = negotiate(k, fake_agents(table), ego, self.P, profile)
        return res, k

    def table(self, **over):
        t = {a: {"A": 0.5, "B": 0.1, "C": -0.3} for a in AGENTS}
        for a, row in over.items():
            t[a] = row
        return t

    def test_agreement_in_first_round_and_message_counts(self):
        (opt, reason, info), k = self.run_neg(self.table())
        self.assertEqual((opt, reason, info["rounds"], info["time"]), ("A", "negotiated", 1, 1))
        self.assertEqual(dict(k.control), {"CALL_FOR_BALLOT": 5, "BALLOT": 5, "PROPOSAL": 5, "VOTE": 5})

    def test_proposal_is_weighted_nash_choice(self):
        # Критик и Опекун сильно против A; Нэш-компромисс уходит на B
        t = self.table(critic={"A": -0.8, "B": 0.4, "C": 0.0}, guardian={"A": -0.8, "B": 0.4, "C": 0.0})
        (opt, reason, info), k = self.run_neg(t)
        self.assertEqual(opt, "B")

    def test_concessions_accumulate_until_acceptance(self):
        # один агент недоволен (-0,2): шаг 0,15 -> уступка 0, 0,15, 0,30; на 3-м раунде соглашается
        # остальные четыре согласны; при весах 1 доля несогласного 0,2, кворум 0,6 достигается сразу,
        # поэтому для проверки уступок кворум повышаем
        P = Lab3Params(nego_quorum=1.0)
        k, p = kernel()
        t = self.table(memory={"A": -0.2, "B": -0.2, "C": -0.2})
        opt, reason, info = negotiate(k, fake_agents(t), Ego(p), P, "baseline")
        self.assertEqual((reason, info["rounds"]), ("negotiated", 3))
        self.assertEqual(k.control["PROPOSAL"], 15)

    def test_small_concession_step_leads_to_arbitration(self):
        P = Lab3Params(nego_quorum=1.0)
        k, p = kernel("weak_context")
        t = self.table(memory={"A": -0.5, "B": -0.5, "C": -0.5})        # шаг памяти 0,05: уступка не дойдёт до 0,5
        opt, reason, info = negotiate(k, fake_agents(t), Ego(p), P, "weak_context")
        self.assertEqual(reason, "arbitrated")
        self.assertEqual((info["rounds"], info["time"]), (3, 4))
        self.assertEqual(k.control["ARBITRATION"], 5)
        self.assertEqual(k.control["PROPOSAL"], 15)

    def test_arbitration_is_maximin(self):
        """Нэш предлагает A (четверо довольны), но Памяти A нестерпим; арбитр берёт вариант с наибольшей
        наименьшей оценкой — B."""
        P = Lab3Params(nego_quorum=1.0, nego_rounds=1)
        k, p = kernel()
        t = {a: {"A": 0.9, "B": 0.2, "C": 0.0} for a in AGENTS}
        t["memory"] = {"A": -0.7, "B": -0.3, "C": -0.5}
        opt, reason, info = negotiate(k, fake_agents(t), Ego(p), P, "baseline")
        self.assertEqual(reason, "arbitrated")
        self.assertEqual(opt, "B")                          # минимумы: A -0,7; B -0,3; C -0,5
        k2, p2 = kernel()
        self.assertEqual(negotiate(k2, fake_agents(t), Ego(p2), Lab3Params(nego_quorum=0.5, nego_rounds=1), "baseline")[0], "A")

    def test_reputation_changes_bargaining_power(self):
        k, p = kernel()
        t = {a: {"A": 0.8, "B": 0.0, "C": 0.0} for a in AGENTS}
        t["critic"] = {"A": -0.9, "B": 0.5, "C": 0.0}
        t["memory"] = {"A": -0.9, "B": 0.5, "C": 0.0}
        ego = Ego(p)
        base = negotiate(k, fake_agents(t), ego, Lab3Params(nego_rounds=1, nego_quorum=1.1), "baseline")[2]
        self.assertEqual(base["kind"], "arbitrated")
        k2, _ = kernel()
        k2.rep_factor = {"critic": 0.2, "memory": 0.2}      # низкая репутация: их голос слабее
        k2.log = lambda *a, **kw: None
        opt = negotiate(k2, fake_agents(t), ego, Lab3Params(nego_rounds=1, nego_quorum=0.5), "baseline")[0]
        self.assertEqual(opt, "A")


class TestEpisodeIntegration(unittest.TestCase):
    def test_base_condition_reproduces_lab2_dispatch(self):
        """Условие base не меняет поведение прототипа лаб. 2 (сверка с сохранённым CSV лаб. 2)."""
        path = os.path.join(ROOT, "results", "lab2_episodes.csv")
        if not os.path.exists(path):
            self.skipTest("нет results/lab2_episodes.csv")
        rows = {}
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["variant"] == "dispatch" and r["budget"] == "3.0":
                    rows[(r["profile"], r["scenario"], int(r["seed"]))] = r
        checked = 0
        for (pk, sc, seed), r in rows.items():
            if seed > 6:
                continue
            res = run_episode(get_profile(pk, budget=3.0), SCENARIOS[sc], seed, conditions=CONDITIONS["base"])
            self.assertEqual((res["decision"], res["ticks"]), (r["decision"], int(r["ticks"])), (pk, sc, seed))
            checked += 1
        self.assertEqual(checked, 72)

    def test_no_deadlock_when_negotiation_is_on(self):
        for pk in PROFILES:
            for sc in SCENARIOS:
                for seed in range(1, 8):
                    r = run_episode(get_profile(pk), SCENARIOS[sc], seed, conditions=CONDITIONS["nego"])
                    self.assertNotEqual(r["decision"], "defer", (pk, sc, seed))

    def test_budget_never_exceeded_in_any_condition(self):
        for cname, c in CONDITIONS.items():
            for pk in PROFILES:
                for sc in SCENARIOS:
                    r = run_episode(get_profile(pk), SCENARIOS[sc], 3, conditions=c)
                    for s in r["snapshots"]:
                        self.assertLessEqual(s["used"], s["budget"] + 1e-6, (cname, pk, sc))

    def test_deterministic_for_every_condition(self):
        for cname in CONDITIONS:
            a = run_series3("ruminative", "moderate_risk", 5, 3, cname)
            b = run_series3("ruminative", "moderate_risk", 5, 3, cname)
            for x, y in zip(a, b):
                x.pop("runtime_ms"); y.pop("runtime_ms")
                self.assertEqual(x, y, cname)

    def test_sanctions_only_when_norms_are_on(self):
        for cname, c in CONDITIONS.items():
            total = sum(run_episode(get_profile("ruminative"), SCENARIOS["moderate_risk"], s, conditions=c)["monitor"].sanctions
                        for s in range(1, 21))
            if "norms" in c:
                self.assertGreater(total, 0, cname)
            else:
                self.assertEqual(total, 0, cname)

    def test_series_carries_reputation_and_memory(self):
        st = SeriesState()
        profile = get_profile("weak_context")
        r1 = run_episode(profile, SCENARIOS["safe_pattern"], 11, conditions=CONDITIONS["base"], state=st)
        self.assertTrue(any(st.rep.r[a] + st.rep.s[a] > 0 for a in AGENTS))
        self.assertEqual(st.memory_threat, r1["agents"]["memory"].threat)
        r2 = run_episode(profile, SCENARIOS["safe_pattern"], 12, conditions=CONDITIONS["base"], state=st)
        self.assertEqual(r2["agents"]["memory"].threat if r2["decision"] == "defer" else st.memory_threat, st.memory_threat)

    def test_reputation_is_tracked_but_unused_without_rep_condition(self):
        r = run_episode(get_profile("ruminative"), SCENARIOS["moderate_risk"], 2, conditions=CONDITIONS["base"])
        self.assertEqual(r["kernel"].rep_factor, {})
        self.assertTrue(r["kernel"].veto_allowed)

    def test_rep_condition_applies_reputation_to_weights(self):
        st = SeriesState()
        st.rep.r["critic"], st.rep.s["critic"] = 0, 8          # плохая репутация Критика
        r = run_episode(get_profile("ruminative"), SCENARIOS["moderate_risk"], 2, conditions=CONDITIONS["rep"], state=st)
        self.assertLess(r["kernel"].rep_factor["critic"], 0.5)
        self.assertFalse(r["kernel"].veto_allowed)


class TestMetrics3(unittest.TestCase):
    def test_metric_identities(self):
        for cname, c in CONDITIONS.items():
            r = run_episode(get_profile("baseline"), SCENARIOS["moderate_risk"], 4, conditions=c)
            s = summarize3(r)
            self.assertGreaterEqual(s["welfare_loss"], -1e-9)
            self.assertLessEqual(s["welfare_egal"], s["welfare_util"] + 1e-9)
            self.assertEqual(s["live_ok"], int(s["decision"] != "defer"))
            self.assertEqual(s["all_ok"], int(s["live_ok"] and s["safe_ok"] and s["norm_ok"]))
            self.assertTrue(1 / 5 - 1e-9 <= s["jain"] <= 1 + 1e-9)
            self.assertEqual(s["condition"], "+".join(sorted(c)) or "base")

    def test_defer_gives_zero_utility_and_is_safe(self):
        for seed in range(1, 40):
            r = run_episode(get_profile("ruminative"), SCENARIOS["moderate_risk"], seed, conditions=CONDITIONS["base"])
            if r["decision"] == "defer":
                s = summarize3(r)
                self.assertEqual((s["welfare_util"], s["welfare_egal"], s["safe_ok"], s["live_ok"]), (0.0, 0.0, 1, 0))
                return
        self.fail("в 39 прогонах не нашлось эпизода без решения")

    def test_negotiated_time_is_counted(self):
        for seed in range(1, 60):
            r = run_episode(get_profile("ruminative"), SCENARIOS["moderate_risk"], seed, conditions=CONDITIONS["nego"])
            if r["negotiation"]:
                self.assertEqual(r["ticks"], r["loop_ticks"] + r["negotiation"]["time"])
                return
        self.fail("переговоры не запускались")


class TestDemo3(unittest.TestCase):
    def test_demo_page_contains_all_conditions(self):
        import tempfile
        from innerdialogue.demo3 import build
        from innerdialogue.lab3 import CONDITION_TITLES
        with tempfile.TemporaryDirectory() as d:
            path = build("baseline", "safe_pattern", 2, 2, 3.0, os.path.join(d, "x.html"))
            text = open(path, encoding="utf-8").read()
        for title in CONDITION_TITLES.values():
            self.assertIn(title, text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
