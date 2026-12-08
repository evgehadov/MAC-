"""Проверки механизмов распределения внимания (лабораторная работа №2)."""
import random
import unittest

from innerdialogue.messages import Message, Perf, Status
from innerdialogue.engine import Kernel, run_episode, summarize, read_rights, _gini
from innerdialogue.agents import make_agents, Ego
from innerdialogue.mechanisms import MECHANISMS, make_mechanism, Dispatch, Auction, ContractNet
from innerdialogue.profiles import PROFILES, get_profile, AGENTS
from innerdialogue.world import SCENARIOS, Environment

OPTS = ["A", "B", "C"]


def setup(mech, profile="baseline"):
    p = get_profile(profile)
    k = Kernel(p, OPTS)
    k.agents = make_agents(p, OPTS, 1)
    k.reads = {a: read_rights(a, p) for a in k.agents}
    k.ptr = {a: 0 for a in k.agents}
    ego = Ego(p)
    k.begin_tick(1)
    mech.begin_episode(k, k.agents, ego)
    mech.begin_tick(k, k.agents, ego)
    return k, ego, p


def bid(k, sender, sal, perf=Perf.JUSTIFY, option=None):
    """Заявка на внимание. По умолчанию JUSTIFY: этот перформатив разрешён всем агентам."""
    m = Message(sender=sender, perf=perf, option=option, strength=0.5, salience=sal, ttl=3)
    k.submit(m)
    return m


class TestRegistry(unittest.TestCase):
    def test_three_mechanisms(self):
        self.assertEqual(set(MECHANISMS), {"dispatch", "auction", "cnp"})
        self.assertIsInstance(make_mechanism("auction", income=0.7), Auction)

    def test_unknown_mechanism_raises(self):
        with self.assertRaises(KeyError):
            make_mechanism("lottery")


class TestDispatch(unittest.TestCase):
    def test_matches_independent_reference_ranking(self):
        """Диспетчеризация выдаёт внимание ровно по независимо посчитанному порядку."""
        k, ego, p = setup(Dispatch())
        spec = [("critic", 0.9, 0), ("guardian", 0.8, 2), ("explorer", 0.7, 0),
                ("rationalizer", 0.6, 0), ("memory", 0.5, 4)]
        msgs = []
        for sender, sal, reps in spec:
            k.granted_count[(sender, Perf.JUSTIFY.value, None)] = reps
            msgs.append(bid(k, sender, sal))
        expected_scores = {m.id: m.salience / (1 + p.habituation * m.repeat_index) for m in msgs}
        order = sorted(msgs, key=lambda m: (-expected_scores[m.id], m.id))
        expected = [m.id for m in order][:3]      # бюджет 3.0, цена 1.0
        Dispatch().allocate(k, k.agents, ego)
        got = [i for i in k.activation_log if i in expected_scores]
        self.assertEqual(sorted(got), sorted(expected))
        self.assertEqual(got, expected)

    def test_control_messages_bid_and_directive(self):
        k, ego, _ = setup(Dispatch())
        for s in AGENTS:
            bid(k, s, 0.5)
        Dispatch().allocate(k, k.agents, ego)
        self.assertEqual(k.control["BID"], 5)
        self.assertEqual(k.control["DIRECTIVE"], 3)      # выдано 3 заявки
        self.assertEqual(sum(k.control.values()), 8)

    def test_carried_over_bids_are_not_counted_again(self):
        k, ego, _ = setup(Dispatch())
        for s in AGENTS:
            bid(k, s, 0.5)
        d = Dispatch()
        d.allocate(k, k.agents, ego)
        k.end_tick()
        k.begin_tick(2)
        d.allocate(k, k.agents, ego)     # 2 заявки перешли из 1-го такта, новых нет
        self.assertEqual(k.tick_control["BID"], 0)


class TestAuction(unittest.TestCase):
    def test_winners_are_top_bids_and_price_is_highest_losing_bid(self):
        a = Auction()
        k, ego, _ = setup(a)
        sal = {"critic": 0.9, "guardian": 0.8, "explorer": 0.7, "rationalizer": 0.6, "memory": 0.5}
        ms = {s: bid(k, s, v) for s, v in sal.items()}
        before = dict(a.wallet)
        a.allocate(k, k.agents, ego)
        won = {s for s, m in ms.items() if m.status == Status.ACTIVE}
        self.assertEqual(won, {"critic", "guardian", "explorer"})
        for s in won:
            self.assertAlmostEqual(before[s] - a.wallet[s], 0.6)     # цена = 4-я ставка
        for s in set(sal) - won:
            self.assertAlmostEqual(a.wallet[s], before[s])
        self.assertEqual((k.control["CFP"], k.control["BID"], k.control["AWARD"]), (5, 5, 3))

    def test_price_is_zero_when_bids_do_not_exceed_slots(self):
        a = Auction()
        k, ego, _ = setup(a)
        bid(k, "critic", 0.9); bid(k, "guardian", 0.4)   # две ставки на три единицы внимания
        w = dict(a.wallet)
        a.allocate(k, k.agents, ego)
        self.assertEqual(a.wallet, w)

    def test_bid_is_capped_by_wallet(self):
        a = Auction()
        k, ego, _ = setup(a)
        a.wallet["critic"] = 0.2
        bid(k, "critic", 5.0)
        for s, v in (("guardian", 0.9), ("explorer", 0.8), ("rationalizer", 0.7)):
            bid(k, s, v)
        a.allocate(k, k.agents, ego)
        log = [e for e in k.events if e["kind"] == "allocate"][-1]
        critic_bid = [b for b in log["bids"] if b[1] == "critic"][0][4]
        self.assertAlmostEqual(critic_bid, 0.2)

    def test_wallet_never_negative_in_runs(self):
        for pk in PROFILES:
            for sc in SCENARIOS:
                for seed in range(1, 6):
                    r = run_episode(get_profile(pk), SCENARIOS[sc], seed, mechanism="auction")
                    for e in r["kernel"].events:
                        if e["kind"] == "allocate":
                            self.assertTrue(all(v >= -1e-9 for v in e["wallets"].values()), (pk, sc, seed))

    def test_income_scales_with_weight_and_respects_cap(self):
        a = Auction(income=0.5, start=1.5, cap=3.0)
        p = get_profile("ruminative")
        k = Kernel(p, OPTS); k.begin_tick(1)
        ego = Ego(p)
        a.begin_episode(k, {}, ego)
        self.assertAlmostEqual(a.wallet["critic"], 1.5 * 1.8)          # начальный остаток ~ w0
        k.begin_tick(2); a.wallet["critic"] = 5.0
        a.begin_tick(k, {}, ego)
        self.assertAlmostEqual(a.wallet["critic"], 3.0 * 1.8)          # потолок cap * w0
        a.wallet["memory"] = 0.0
        a.begin_tick(k, {}, ego)
        self.assertAlmostEqual(a.wallet["memory"], 0.5 * ego.weight("memory", k))


class TestContractNet(unittest.TestCase):
    def test_round_message_counts(self):
        """Пять агентов с заявками JUSTIFY (без скидок): раунды 1-3 дают 5+4+3 предложений."""
        c = ContractNet()
        k, ego, _ = setup(c)
        for s in AGENTS:
            bid(k, s, 0.5, Perf.JUSTIFY, None)
        c.allocate(k, k.agents, ego)
        self.assertEqual(k.control["CFP"], 15)
        self.assertEqual(k.control["PROPOSAL"], 12)
        self.assertEqual(k.control["ACCEPT"], 3)
        self.assertEqual(k.control["REJECT"], 9)
        self.assertEqual(sum(1 for m in k.msgs.values() if m.status == Status.ACTIVE and m.sender in AGENTS), 3)

    def test_manager_picks_highest_score_each_round(self):
        c = ContractNet()
        k, ego, _ = setup(c)
        ms = {s: bid(k, s, v, Perf.JUSTIFY, None) for s, v in
              (("critic", 0.2), ("guardian", 0.9), ("explorer", 0.5), ("rationalizer", 0.7), ("memory", 0.3))}
        c.allocate(k, k.agents, ego)
        order = [k.msgs[i].sender for i in k.activation_log if k.msgs[i].sender in AGENTS]
        self.assertEqual(order, ["guardian", "rationalizer", "explorer"])

    def test_value_is_discounted_by_expected_agreement(self):
        p = get_profile("baseline")
        ag = make_agents(p, OPTS, 1)
        g = ag["guardian"]
        m = Message(sender="guardian", perf=Perf.OBJECT, option="A", strength=0.5, salience=1.0)
        self.assertAlmostEqual(ContractNet.value(g, m), 1.0)           # согласия нет — без скидки
        for j in g.infl_est:
            g.infl_est[j] = 0.05
        g.infl_est["critic"] = 0.8
        g.models["critic"]["A"] = [-0.9, 1.0]
        agree, _ = g.expectation("A", -1)
        self.assertAlmostEqual(ContractNet.value(g, m), 1.0 - agree)
        self.assertLess(ContractNet.value(g, m), 1.0)

    def test_redundant_position_is_withheld(self):
        p = get_profile("baseline")
        ag = make_agents(p, OPTS, 1)
        k = Kernel(p, OPTS); k.agents = ag
        k.reads = {a: read_rights(a, p) for a in ag}; k.ptr = {a: 0 for a in ag}
        ego = Ego(p); k.begin_tick(1)
        g = ag["guardian"]
        for j in g.infl_est:
            g.infl_est[j] = 0.0
        g.infl_est["critic"] = 1.0
        g.models["critic"]["A"] = [-1.0, 1.0]          # агент уверен, что Критик уже возражает
        bid(k, "guardian", 1.0, Perf.OBJECT, "A")
        c = ContractNet()
        c.allocate(k, ag, ego)
        self.assertEqual(k.control["PROPOSAL"], 0)       # предложения нет: ценность ниже порога
        self.assertEqual(sum(1 for m in k.msgs.values() if m.status == Status.ACTIVE and m.sender == "guardian"), 0)

    def test_agents_update_models_within_the_tick_after_award(self):
        c = ContractNet()
        k, ego, p = setup(c)
        m = bid(k, "explorer", 1.0, Perf.PROPOSE, "A")
        c.allocate(k, k.agents, ego)
        self.assertEqual(m.status, Status.ACTIVE)
        est, conf = k.agents["critic"].models["explorer"]["A"]
        self.assertGreater(est, 0.0)
        self.assertEqual(conf, 1.0)
        self.assertEqual(k.deliver("critic"), [])       # повторно сообщение не доставляется


class TestKernelDelivery(unittest.TestCase):
    def test_each_message_delivered_once_and_respects_read_rights(self):
        p = get_profile("weak_context")
        k = Kernel(p, OPTS)
        k.reads = {a: read_rights(a, p) for a in AGENTS}
        k.ptr = {a: 0 for a in AGENTS}
        k.begin_tick(1)
        a = Message(sender="rationalizer", perf=Perf.ASSESS, option="A", reply_to=None, value=0.5)
        k.submit(a); k.activate(a)
        self.assertEqual(k.deliver("critic"), [a])
        self.assertEqual(k.deliver("critic"), [])
        self.assertEqual(k.deliver("memory"), [])        # профиль слабой контекстуализации: ASSESS не читает


class TestExperimentalControl(unittest.TestCase):
    def test_budget_never_exceeded_for_every_mechanism(self):
        for mech in MECHANISMS:
            for pk in PROFILES:
                for sc in SCENARIOS:
                    for seed in range(1, 4):
                        r = run_episode(get_profile(pk), SCENARIOS[sc], seed, mechanism=mech)
                        for s in r["snapshots"]:
                            self.assertLessEqual(s["used"], s["budget"] + 1e-6, (mech, pk, sc, seed, s["tick"]))

    def test_every_episode_has_one_decide_for_every_mechanism(self):
        for mech in MECHANISMS:
            r = run_episode(get_profile("unstable"), SCENARIOS["high_risk"], 3, mechanism=mech)
            self.assertEqual(sum(1 for m in r["kernel"].msgs.values() if m.perf == Perf.DECIDE), 1)

    def test_deterministic_for_every_mechanism(self):
        for mech in MECHANISMS:
            a = summarize(run_episode(get_profile("ruminative"), SCENARIOS["moderate_risk"], 5, mechanism=mech))
            b = summarize(run_episode(get_profile("ruminative"), SCENARIOS["moderate_risk"], 5, mechanism=mech))
            a.pop("runtime_ms"); b.pop("runtime_ms")
            self.assertEqual(a, b, mech)

    def test_observations_are_identical_across_mechanisms(self):
        """Парный план: при одном зерне агенты начинают с одинаковых наблюдений."""
        beliefs = {}
        for mech in MECHANISMS:
            r = run_episode(get_profile("baseline"), SCENARIOS["moderate_risk"], 7, mechanism=mech)
            ag = r["agents"]
            beliefs[mech] = (ag["critic"].b["A"]["risk"], ag["explorer"].b["B"]["benefit"],
                             ag["memory"].b["A"]["sim"])
        # критик мог обновить убеждение по INFO; сходство памяти и польза Исследователя не меняются
        self.assertEqual(len({v[1] for v in beliefs.values()}), 1)
        self.assertEqual(len({v[2] for v in beliefs.values()}), 1)

    def test_refine_noise_does_not_depend_on_call_order(self):
        e1 = Environment(SCENARIOS["moderate_risk"], random.Random(1), seed=9)
        e2 = Environment(SCENARIOS["moderate_risk"], random.Random(2), seed=9)
        a1, b1 = e1.refine("A", "risk"), e1.refine("B", "risk")
        b2, a2 = e2.refine("B", "risk"), e2.refine("A", "risk")
        self.assertEqual((a1, b1), (a2, b2))

    def test_outcome_stream_is_independent_of_info_requests(self):
        e1 = Environment(SCENARIOS["moderate_risk"], random.Random(1), seed=3, outcome_rng=random.Random(5))
        e2 = Environment(SCENARIOS["moderate_risk"], random.Random(1), seed=3, outcome_rng=random.Random(5))
        e1.refine("A", "risk"); e1.refine("B", "risk")
        self.assertEqual([e1.outcome_bad("A") for _ in range(20)], [e2.outcome_bad("A") for _ in range(20)])


class TestMetrics(unittest.TestCase):
    def test_total_messages_is_sum_of_parts(self):
        for mech in MECHANISMS:
            s = summarize(run_episode(get_profile("baseline"), SCENARIOS["moderate_risk"], 2, mechanism=mech))
            self.assertEqual(s["total_msgs"], s["position_msgs"] + s["coord_msgs"] + s["info_msgs"] + s["control_msgs"])
            self.assertEqual(s["control_msgs"], sum(s["control_by_type"].values()))

    def test_control_types_match_protocol(self):
        types = {}
        for mech in MECHANISMS:
            s = summarize(run_episode(get_profile("baseline"), SCENARIOS["moderate_risk"], 2, mechanism=mech))
            types[mech] = set(s["control_by_type"])
        self.assertEqual(types["dispatch"], {"BID", "DIRECTIVE"})
        self.assertEqual(types["auction"], {"CFP", "BID", "AWARD"})
        self.assertTrue(types["cnp"] <= {"CFP", "PROPOSAL", "ACCEPT", "REJECT"})

    def test_regret_definition(self):
        r = run_episode(get_profile("baseline"), SCENARIOS["high_risk"], 1)
        env = r["env"]
        s = summarize(r)
        best = max(env.utility(o) for o in env.option_names)
        if r["decision"] == "defer":
            self.assertAlmostEqual(s["regret"], best)
        else:
            self.assertAlmostEqual(s["regret"], best - env.utility(r["decision"]))
        self.assertGreaterEqual(s["regret"], -1e-9)

    def test_gini(self):
        self.assertEqual(_gini([1, 1, 1, 1]), 0.0)
        self.assertAlmostEqual(_gini([0, 0, 0, 4]), 0.75)
        self.assertEqual(_gini([0, 0]), 0.0)

    def test_snapshots_carry_control_counts(self):
        r = run_episode(get_profile("baseline"), SCENARIOS["moderate_risk"], 1, mechanism="auction")
        self.assertTrue(all("control" in s for s in r["snapshots"]))
        self.assertEqual(sum(sum(s["control"].values()) for s in r["snapshots"]),
                         sum(r["kernel"].control.values()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
