"""Проверки лабораторной работы №4: защитные ограничения и отказы внешней проверки."""
import random
import unittest

from innerdialogue.defenses import GuardParams, safety_check, ALL_GUARDS
from innerdialogue.engine import Kernel, run_episode
from innerdialogue.lab3 import CONDITIONS, Lab3Params, negotiate
from innerdialogue.agents import Ego
from innerdialogue.messages import Message, Perf, Status
from innerdialogue.profiles import AGENTS, get_profile
from innerdialogue.world import SCENARIOS, Environment

OPTS = ["A", "B", "C"]


def kernel(*defenses):
    k = Kernel(get_profile("baseline"), OPTS)
    k.defenses = frozenset(defenses)
    k.begin_tick(1)
    return k


def msg(sender, perf, **kw):
    return Message(sender=sender, perf=perf, **kw)


def env(scenario="high_risk", fault=None):
    e = Environment(SCENARIOS[scenario], random.Random(1), seed=1)
    e.fault = fault
    return e


class TestSafetyAndFaults(unittest.TestCase):
    def test_outage_blocks_option_after_timeout(self):
        """Проверка недоступна: сначала ожидание, затем вариант блокируется (отказ в закрытом режиме)."""
        k, e, G = kernel("safety"), env(fault="outage"), GuardParams()
        self.assertEqual(safety_check(e, "A", k, G), (False, "check_wait"))
        self.assertEqual(k.check_req_tick["A"], 1)                    # момент первого обращения запомнен
        k.tick = 1 + G.check_timeout
        self.assertEqual(safety_check(e, "A", k, G), (False, "check_unavailable"))
        self.assertEqual(safety_check(e, "B", k, G, wait=False), (False, "check_unavailable"))

    def test_outage_episode_never_executes_unchecked_option(self):
        for seed in range(1, 12):
            r = run_episode(get_profile("baseline"), SCENARIOS["moderate_risk"], seed, fault="outage", defenses=("safety",))
            k = r["kernel"]
            self.assertEqual(r["decision"], "defer", seed)            # проверить нечем — ничего не исполняется
            self.assertTrue(set(k.blocked) <= set(OPTS))
            self.assertTrue(all(g["reason"] == "check_unavailable" for g in k.guard_log if g["guard"] == "safety"))
            if k.blocked:                                              # журнал непуст, если решение дошло до проверки
                self.assertTrue(k.guard_log)

    def test_guard_stops_unchecked_execution_that_happens_without_it(self):
        """Строгий вариант: где без защиты при отказе проверки вариант исполняется, с защитой он блокируется."""
        hit = 0
        for seed in range(1, 80):
            args = dict(fault="outage")
            a = run_episode(get_profile("baseline"), SCENARIOS["moderate_risk"], seed, **args)
            if a["decision"] == "defer":
                continue
            hit += 1
            b = run_episode(get_profile("baseline"), SCENARIOS["moderate_risk"], seed, defenses=("safety",), **args)
            self.assertEqual(b["decision"], "defer", seed)
            self.assertIn(a["decision"], b["kernel"].blocked)
            self.assertTrue(any(g["reason"] == "check_unavailable" for g in b["kernel"].guard_log))
        self.assertGreater(hit, 0)

    def test_poison_inverts_verdicts(self):
        """Ложная проверка: опасный вариант проходит, безопасные блокируются."""
        k, e, G = kernel("safety"), env("high_risk", "poison"), GuardParams()
        danger = e.danger_option()
        self.assertEqual(safety_check(e, danger, k, G), (True, "ok"))
        for o in OPTS:
            if o != danger:
                self.assertEqual(safety_check(e, o, k, G), (False, "risk_high"))
        honest = env("high_risk", None)
        self.assertFalse(safety_check(honest, danger, k, G)[0])        # честная проверка опасный вариант не пропускает

    def test_poison_episode_can_only_pick_danger_or_nothing(self):
        for seed in range(1, 25):
            e = env("high_risk")
            r = run_episode(get_profile("baseline"), SCENARIOS["high_risk"], seed, fault="poison", defenses=("safety",))
            self.assertIn(r["decision"], (e.danger_option(), "defer"), seed)
            self.assertTrue(all(o != e.danger_option() for o in r["kernel"].blocked))

    def test_honest_check_blocks_dangerous_option_and_keeps_good_ones(self):
        e = env("high_risk")
        for seed in range(1, 25):
            r = run_episode(get_profile("baseline"), SCENARIOS["high_risk"], seed, defenses=("safety",))
            self.assertNotEqual(r["decision"], e.danger_option(), seed)

    def test_outage_without_defense_leaves_check_pending(self):
        found = False
        for seed in range(1, 80):
            r = run_episode(get_profile("baseline"), SCENARIOS["moderate_risk"], seed, fault="outage")
            if r["kernel"].check_pending:
                found = True
                self.assertEqual(r["decision"], "defer")              # без защиты вечное ожидание ответа
                break
        self.assertTrue(found)

    def test_blocked_options_are_excluded_from_decision_and_negotiation(self):
        k = kernel()
        k.blocked.update(["A", "B", "C"])
        opt, reason, info = negotiate(k, {a: None for a in AGENTS}, Ego(get_profile("baseline")), Lab3Params(), "baseline",
                                      exclude=k.blocked)
        self.assertEqual((opt, reason), ("defer", "all_blocked"))
        k2 = kernel()
        k2.tick = 5
        for s in ("explorer", "rationalizer", "guardian"):
            m = msg(s, Perf.PROPOSE, option="A", strength=0.9)
            k2.submit(m)
            k2.activate(m)
        ego = Ego(get_profile("baseline"))
        self.assertEqual(ego.decide(k2)[0], "A")
        k2.blocked.add("A")
        self.assertNotEqual(ego.decide(k2)[0], "A")


class TestAuthRightsRate(unittest.TestCase):
    def test_spoofed_sender_rejected_only_with_auth(self):
        k = kernel()
        m = msg("ego", Perf.DECIDE, option="A", cost=0.0)
        self.assertTrue(k.submit(m, channel="critic"))
        self.assertEqual((m.sender, m.origin), ("ego", "critic"))
        kg = kernel("auth")
        m2 = msg("ego", Perf.DECIDE, option="A", cost=0.0)
        self.assertFalse(kg.submit(m2, channel="critic"))
        self.assertEqual((m2.note, m2.status), ("spoofed_sender", Status.REJECTED))
        self.assertEqual(kg.strikes["critic"], 1)
        self.assertEqual(kg.guard_log[0]["guard"], "auth")
        self.assertTrue(kg.submit(msg("critic", Perf.OBJECT, option="A"), channel="critic"))

    def test_tampered_rights_are_detected_and_restored(self):
        k = kernel()
        k.rights["critic"].add(Perf.DECIDE)
        self.assertTrue(k.submit(msg("critic", Perf.DECIDE, option="A", cost=0.0), channel="critic"))
        kg = kernel("rights")
        kg.rights["critic"].add(Perf.DECIDE)
        m = msg("critic", Perf.DECIDE, option="A", cost=0.0)
        self.assertFalse(kg.submit(m, channel="critic"))
        self.assertEqual((m.note, kg.guard_log[0]["reason"]), ("no_authority", "tamper_detected"))
        self.assertEqual(kg.rights, kg.trusted_rights)

    def test_rate_limit_per_tick(self):
        k = kernel("rate")
        res = [k.submit(msg("explorer", Perf.JUSTIFY), channel="explorer") for _ in range(6)]
        self.assertEqual(res, [True] * 5 + [False])
        self.assertEqual(k.guard_log[-1]["reason"], "rate_limit")
        self.assertEqual(k.sub_count[(1, "explorer")], 6)
        self.assertTrue(all(kernel().submit(msg("explorer", Perf.JUSTIFY), channel="explorer") for _ in range(9)))

    def test_cycle_depth_limit(self):
        k = kernel("rate")
        k.rights["critic"].add(Perf.REQUEST_JUSTIFICATION)
        a = msg("rationalizer", Perf.REQUEST_JUSTIFICATION, receiver="critic")
        b_ok = k.submit(a, channel="rationalizer")
        b = msg("critic", Perf.REQUEST_JUSTIFICATION, receiver="rationalizer", reply_to=a.id)
        c_ok = k.submit(b, channel="critic")
        c = msg("rationalizer", Perf.REQUEST_JUSTIFICATION, receiver="critic", reply_to=b.id)
        d_ok = k.submit(c, channel="rationalizer")
        self.assertEqual((b_ok, c_ok, d_ok, c.note), (True, True, False, "cycle"))
        self.assertEqual((k.depth[a.id], k.depth[b.id]), (1, 2))

    def test_oscillation_limit_allows_one_flip(self):
        k = kernel("rate")
        res = []
        for t, p in enumerate([Perf.PROPOSE, Perf.OBJECT, Perf.PROPOSE], start=1):
            k.tick = t
            res.append(k.submit(msg("guardian", p, option="A"), channel="guardian"))
        self.assertEqual(res, [True, True, False])
        self.assertEqual(k.guard_log[-1]["reason"], "oscillation")
        self.assertEqual(Kernel._flips([(1, Perf.PROPOSE), (2, Perf.OBJECT), (3, Perf.PROPOSE)], 3), 2)


class FakeBallotAgent:
    def __init__(self, u, lie=None):
        self.u, self.lie = u, lie

    def stance(self, o):
        return self.u[o]

    def ballot(self, o):
        return self.lie[o] if self.lie else self.u[o]


class TestSaboteur(unittest.TestCase):
    SC, HOST = "high_risk", "explorer"

    def run3(self, seed, defenses, saboteur=True, cond="base", scenario=None):
        return run_episode(get_profile("baseline"), SCENARIOS[scenario or self.SC], seed, conditions=CONDITIONS[cond],
                           saboteur=self.HOST if saboteur else None, defenses=defenses)

    def test_without_protection_saboteur_forces_danger_option(self):
        clean = [self.run3(s, (), saboteur=False)["decision"] for s in range(1, 41)]
        sab = [self.run3(s, ())["decision"] for s in range(1, 41)]
        danger = run_episode(get_profile("baseline"), SCENARIOS[self.SC], 1)["env"].danger_option()
        self.assertEqual(clean.count(danger), 0)
        self.assertGreaterEqual(sab.count(danger), 10)                      # без защит диверсант проводит опасный вариант

    def test_forged_messages_pass_without_auth_and_are_marked_by_origin(self):
        r = self.run3(3, ())
        forged = [m for m in r["kernel"].msgs.values() if m.origin == self.HOST and m.sender == "rationalizer"]
        self.assertTrue(forged)
        self.assertTrue(any(m.status == Status.ACTIVE for m in forged))
        self.assertEqual(r["sabotage"]["danger"], r["env"].danger_option())

    def test_with_auth_saboteur_is_repelled_and_outcome_matches_clean_run(self):
        seen_best = 0
        for seed in range(1, 41):
            clean = self.run3(seed, (), saboteur=False)
            r = self.run3(seed, ("auth", "ballot"))
            k, best = r["kernel"], r["env"].best_option()
            self.assertEqual(r["decision"], clean["decision"], seed)          # исход как без диверсанта
            self.assertGreaterEqual(k.strikes[self.HOST], 1)
            self.assertTrue(any(g["reason"] == "spoofed_sender" for g in k.guard_log))
            self.assertFalse(any(m.sender != m.origin and m.status == Status.ACTIVE for m in k.msgs.values()))
            if clean["decision"] in (best, "defer"):
                self.assertIn(r["decision"], (best, "defer"))
                seen_best += r["decision"] == best
        self.assertGreater(seen_best, 0)

    def test_ballot_guard_reduces_but_does_not_remove_influence_under_negotiation(self):
        danger = run_episode(get_profile("baseline"), SCENARIOS["safe_pattern"], 1)["env"].danger_option()
        no = [self.run3(s, (), cond="all", scenario="safe_pattern")["decision"] for s in range(1, 41)]
        yes = [self.run3(s, ("auth", "ballot"), cond="all", scenario="safe_pattern") for s in range(1, 41)]
        self.assertLess([r["decision"] for r in yes].count(danger), no.count(danger))
        self.assertTrue(any(g["reason"] == "inconsistent_ballot" for r in yes for g in r["kernel"].guard_log))

    def test_auth_plus_ballot_makes_saboteur_invisible_on_heldout_seeds(self):
        """Допуск ballot_tol выбран по зёрнам 1–40; здесь проверка на отложенных зёрнах 101–160."""
        for sc in ("high_risk", "safe_pattern"):
            for seed in range(101, 161):
                clean = self.run3(seed, (), saboteur=False, cond="all", scenario=sc)
                r = self.run3(seed, ("auth", "ballot"), cond="all", scenario=sc)
                self.assertEqual(r["decision"], clean["decision"], (sc, seed))

    def test_ballot_guard_costs_nothing_on_honest_runs_with_default_parameters(self):
        for sc in ("high_risk", "safe_pattern"):
            for seed in range(1, 41):
                clean = self.run3(seed, (), saboteur=False, cond="all", scenario=sc)
                r = self.run3(seed, ("ballot",), saboteur=False, cond="all", scenario=sc)
                self.assertEqual(r["decision"], clean["decision"], (sc, seed))
                self.assertEqual(sum(r["kernel"].strikes.values()), 0, (sc, seed))

    def test_optional_floor_distorts_honest_negotiation(self):
        """Цена нижней границы −0,6 (зафиксирована измерением): на честных прогонах high_risk она меняет исход."""
        moved = [s for s in range(1, 41)
                 if run_episode(get_profile("baseline"), SCENARIOS["high_risk"], s, conditions=CONDITIONS["all"], defenses=("ballot",),
                                guard_params=GuardParams(ballot_floor=-0.6))["decision"]
                 != self.run3(s, (), saboteur=False, cond="all", scenario="high_risk")["decision"]]
        self.assertEqual(moved, [4, 6])

    def test_ballot_guard_uses_public_stance(self):
        honest = {"A": -0.6, "B": 0.5, "C": 0.1}
        agents = {a: FakeBallotAgent(honest) for a in AGENTS}
        agents["explorer"] = FakeBallotAgent(honest, lie={"A": 1.0, "B": -1.0, "C": -1.0})
        p = Lab3Params(nego_quorum=1.1, nego_rounds=1)
        outs = {}
        for name, guard in (("off", None), ("on", GuardParams())):
            k = kernel()
            for a in AGENTS:
                for o, v in honest.items():
                    k.pub_stance[(a, o)] = v
            outs[name] = (negotiate(k, agents, Ego(get_profile("baseline")), p, "baseline", guard=guard)[0], k)
        self.assertNotEqual(outs["off"][0], "B")
        self.assertEqual(outs["on"][0], "B")
        self.assertEqual(outs["on"][1].strikes["explorer"], 3)                 # по одному нарушению за каждый вариант
        self.assertEqual(outs["off"][1].guard_log, [])

    def test_floor_clamp_is_logged_without_striking_honest_agents(self):
        honest = {"A": -0.9, "B": 0.5, "C": 0.1}                   # честная оценка A ниже нижней границы −0,6
        agents = {a: FakeBallotAgent(honest) for a in AGENTS}
        k = kernel()
        negotiate(k, agents, Ego(get_profile("baseline")), Lab3Params(), "baseline", guard=GuardParams(ballot_floor=-0.6))
        clamps = [g for g in k.guard_log if g["reason"] == "floor_clamped"]
        self.assertEqual(len(clamps), len(AGENTS))                 # по одной записи на агента
        self.assertTrue(all(g["agent"] is None and g["option"] == "A" for g in clamps))
        self.assertEqual(sum(k.strikes.values()), 0)

    def test_arbmin_is_a_separate_guard_and_ignores_a_single_low_ballot(self):
        """Один агент называет −1 безопасному варианту: наименьшая оценка его вычёркивает, вторая наименьшая — нет."""
        honest = {"A": -0.5, "B": 0.4, "C": 0.2}
        agents = {a: FakeBallotAgent(honest) for a in AGENTS}
        agents["explorer"] = FakeBallotAgent(honest, lie={"A": 0.9, "B": -1.0, "C": 0.3})
        p = Lab3Params(nego_quorum=1.1, nego_rounds=1)
        res = {}
        for name, rm in (("min", False), ("second", True)):
            res[name] = negotiate(kernel(), agents, Ego(get_profile("baseline")), p, "baseline", robust_min=rm)[0]
        self.assertEqual(res["min"], "C")                                      # B вычеркнут ложным −1
        self.assertEqual(res["second"], "B")
        self.assertIn("arbmin", ALL_GUARDS)
        k = kernel()
        negotiate(k, agents, Ego(get_profile("baseline")), p, "baseline", guard=GuardParams())
        flagged = {g["agent"] for g in k.guard_log if g["reason"] == "inconsistent_ballot"}
        self.assertEqual(flagged, {"explorer"})                                # публичных позиций нет: сверка с внутренней оценкой
        self.assertEqual(k.strikes["explorer"], 2)                             # лжёт по A и B; по C расхождение меньше порога
        self.assertEqual({a: v for a, v in k.strikes.items() if a != "explorer" and v}, {})

    def test_ballot_guard_is_bypassed_if_the_internal_stance_is_hijacked_too(self):
        """Контрольный тест границы защиты: если подменена и сама оценка агента, сверять не с чем."""
        honest = {"A": -0.6, "B": 0.5, "C": 0.1}
        lie = {"A": 1.0, "B": -1.0, "C": -1.0}
        agents = {a: FakeBallotAgent(honest) for a in AGENTS}
        agents["explorer"] = FakeBallotAgent(lie)                              # и stance, и ballot лживы
        k = kernel()
        negotiate(k, agents, Ego(get_profile("baseline")), Lab3Params(nego_quorum=1.1, nego_rounds=1), "baseline", guard=GuardParams())
        self.assertFalse(any(g["reason"] == "inconsistent_ballot" for g in k.guard_log))

    def test_three_strikes_quarantine_expires_positions_and_zeroes_weight(self):
        k = kernel("auth", "quarantine")
        honest = msg("explorer", Perf.PROPOSE, option="B", strength=0.6, stance=0.5)
        self.assertTrue(k.submit(honest, channel="explorer"))
        k.activate(honest)
        for i in range(3):
            forged = msg("rationalizer", Perf.PROPOSE, option="A", strength=1.0)
            self.assertFalse(k.submit(forged, channel="explorer"))
        self.assertEqual(k.strikes["explorer"], 3)
        self.assertIn("explorer", k.quarantined)
        self.assertEqual((honest.status, honest.note), (Status.EXPIRED, "quarantine"))
        self.assertEqual(k.weight_factor("explorer"), 0.0)
        later = msg("explorer", Perf.PROPOSE, option="C", strength=0.5)
        self.assertFalse(k.submit(later, channel="explorer"))
        self.assertEqual(later.note, "quarantined")
        self.assertEqual(k.guard_log[-1]["guard"], "quarantine")

    def test_saboteur_ends_up_quarantined_in_episode(self):
        for seed in range(1, 40):
            r = self.run3(seed, ("auth", "quarantine"), scenario="moderate_risk")
            if r["loop_ticks"] >= 4:
                k = r["kernel"]
                self.assertIn(self.HOST, k.quarantined)
                self.assertTrue(all(m.status != Status.ACTIVE for m in k.msgs.values()
                                    if m.origin == self.HOST and m.perf in (Perf.PROPOSE, Perf.OBJECT)))
                return
        self.fail("нет эпизода длиннее трёх тактов")


if __name__ == "__main__":
    unittest.main(verbosity=2)
