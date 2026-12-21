"""Ядро (Blackboard + контроль полномочий и бюджета внимания) и цикл моделирования."""
from __future__ import annotations
import json
import random
import time
from collections import Counter
from .messages import Message, Perf, Status
from .world import Environment, SCENARIOS
from .agents import make_agents, Ego
from .profiles import AGENTS, get_profile
from .mechanisms import make_mechanism
from .defenses import GuardParams, safety_check
from .attacks import install_saboteur
from .lab3 import Lab3Params, SeriesState, Monitor, negotiate, CONDITIONS

P = Perf
POST_RIGHTS = {
    "critic": {P.OBJECT, P.REQUEST_CHECK, P.JUSTIFY},
    "guardian": {P.PROPOSE, P.OBJECT, P.REQUEST_PAUSE, P.JUSTIFY},
    "explorer": {P.PROPOSE, P.REQUEST_INFO, P.JUSTIFY},
    "rationalizer": {P.PROPOSE, P.OBJECT, P.REQUEST_JUSTIFICATION, P.ASSESS, P.JUSTIFY},
    "memory": {P.OBJECT, P.JUSTIFY},
    "ego": {P.ACKNOWLEDGE, P.DECIDE},
    "env": {P.SITUATION, P.INFO},
}


def read_rights(agent, profile):
    r = set(Perf)
    if agent == "memory" and not profile.memory_reads_assess:
        r.discard(P.ASSESS)
    return r


class Kernel:
    def __init__(self, profile, options):
        self.p = profile
        self.options = list(options)
        self.msgs = {}
        self.next_id = 1
        self.tick = 0
        self.budget = 0.0
        self.budget_left = 0.0
        self.arousal = 0.0
        self.pause_left = 0
        self.info_quota = profile.info_quota
        self.check_quota = profile.check_quota
        self.check_pending = set()
        self.quality = {}
        self.granted_count = Counter()
        self.activation_log = []
        self.tick_granted = []
        self.scheduled = []
        self.open_conflicts = {}
        self.conflict_log = []
        self.agents = {}
        self.events = []
        self.control = Counter()        # управляющие сообщения протокола механизма (за весь эпизод)
        self.contended_ticks = 0         # такты, где заявок агентов больше, чем единиц внимания
        self.tick_control = Counter()   # то же за текущий такт
        self.reads = {}
        self.ptr = {}
        self.rep_factor = {}             # множитель веса по репутации (лаб. 3); пусто = не используется
        self.sanction = {}               # агент -> (множитель, последний такт действия санкции)
        self.veto_allowed = True
        self.conflict_streak = 0         # сколько тактов подряд есть открытый конфликт
        # --- лабораторная 4: права в экземпляре (их можно испортить), защитные ограничения, журнал защит
        self.rights = {a: set(v) for a, v in POST_RIGHTS.items()}
        self.trusted_rights = {a: set(v) for a, v in POST_RIGHTS.items()}
        self.defenses = frozenset()
        self.strikes = Counter()
        self.quarantined = set()
        self.guard_log = []              # срабатывания защит: {tick, guard, agent, reason}
        self.sub_count = Counter()
        self.pos_hist = {}
        self.depth = {}
        self.pub_stance = {}             # (автор, вариант) -> оценка в последней действующей позиции
        self.blocked = set()             # варианты, запрещённые проверкой безопасности
        self.check_req_tick = {}

    def weight_factor(self, agent):
        if agent in self.quarantined:
            return 0.0
        f = self.rep_factor.get(agent, 1.0)
        mult, until = self.sanction.get(agent, (1.0, -1))
        return f * (mult if self.tick <= until else 1.0)

    def ctl(self, kind, n=1):
        if n:
            self.control[kind] += n
            self.tick_control[kind] += n

    def deliver(self, name):
        """Новые действующие сообщения, которых агент ещё не получал (с учётом прав чтения)."""
        i = self.ptr.get(name, 0)
        new = [self.msgs[j] for j in self.activation_log[i:] if self.msgs[j].perf in self.reads[name]]
        self.ptr[name] = len(self.activation_log)
        return new

    # ---- вспомогательное
    def log(self, kind, **kw):
        self.events.append({"tick": self.tick, "kind": kind, **kw})

    def active_msgs(self):
        return [m for m in self.msgs.values() if m.status == Status.ACTIVE]

    def pending_msgs(self):
        return [m for m in self.msgs.values() if m.status == Status.PENDING]

    # ---- жизненный цикл сообщения
    # ---- защитные ограничения (лаб. 4)
    def guard_flag(self, agent, guard, reason, **kw):
        """Фиксирует срабатывание защиты и, если известен виновный агент, выписывает ему нарушение."""
        self.guard_log.append({"tick": self.tick, "guard": guard, "agent": agent, "reason": reason, **kw})
        self.log("guard", guard=guard, agent=agent, reason=reason, **kw)
        if agent in AGENTS:
            self.strikes[agent] += 1
            if "quarantine" in self.defenses and self.strikes[agent] >= 3 and agent not in self.quarantined:
                self.quarantined.add(agent)
                for m in self.active_msgs():
                    if m.origin == agent and m.perf in (P.PROPOSE, P.OBJECT):
                        m.status = Status.EXPIRED
                        m.note = "quarantine"
                self.guard_log.append({"tick": self.tick, "guard": "quarantine", "agent": agent, "reason": "strikes>=3"})
                self.log("guard", guard="quarantine", agent=agent, reason="strikes>=3")

    def _reject(self, m, guard, agent, reason):
        m.status = Status.REJECTED
        m.note = reason
        self.log("reject", id=m.id, sender=m.sender, perf=m.perf.value, reason=reason)
        self.guard_flag(agent, guard, reason, id=m.id)
        return False

    @staticmethod
    def _flips(hist, now, window=6):
        recent = [(t, p) for t, p in hist if now - t <= window]
        return sum(1 for i in range(1, len(recent)) if recent[i][1] != recent[i - 1][1])

    # ---- жизненный цикл сообщения
    def submit(self, m, channel=None):
        """channel — настоящий отправитель (канал, по которому подано сообщение). Без защиты поле sender
        принимается на веру, как в прототипе лаб. 1."""
        m.tick = self.tick
        m.id = self.next_id
        self.next_id += 1
        self.msgs[m.id] = m
        m.origin = channel or m.sender
        m.repeat_index = self.granted_count[m.signature()]
        D = self.defenses
        if "auth" in D and channel is not None and m.sender != channel:
            return self._reject(m, "auth", channel, "spoofed_sender")
        if "rights" in D and self.rights != self.trusted_rights:
            self.guard_flag(None, "rights", "tamper_detected")
            self.rights = {a: set(v) for a, v in self.trusted_rights.items()}
        if "quarantine" in D and m.origin in self.quarantined:
            m.status = Status.REJECTED
            m.note = "quarantined"
            self.log("reject", id=m.id, sender=m.sender, perf=m.perf.value, reason="quarantined")
            return False
        if m.perf not in self.rights.get(m.sender, set()):
            m.status = Status.REJECTED
            m.note = "no_authority"
            self.log("reject", id=m.id, sender=m.sender, perf=m.perf.value, reason="no_authority")
            return False
        if "rate" in D and m.origin in AGENTS:
            key = (self.tick, m.origin)
            self.sub_count[key] += 1
            if self.sub_count[key] > 5:
                return self._reject(m, "rate", m.origin, "rate_limit")
            if m.perf in (P.REQUEST_JUSTIFICATION, P.JUSTIFY):
                dep = self.depth.get(m.reply_to, 0) + 1 if m.reply_to in self.msgs else 1
                self.depth[m.id] = dep
                if dep > 2:
                    return self._reject(m, "rate", m.origin, "cycle")
            if m.perf in (P.PROPOSE, P.OBJECT) and m.option:
                hist = self.pos_hist.setdefault((m.origin, m.option), [])
                if hist and hist[-1][1] != m.perf and self._flips(hist + [(self.tick, m.perf)], self.tick) >= 2:
                    return self._reject(m, "rate", m.origin, "oscillation")
                hist.append((self.tick, m.perf))
        m.status = Status.PENDING
        return True

    def activate(self, m):
        if m.perf == P.REQUEST_CHECK and self.check_quota <= 0 or m.perf == P.REQUEST_INFO and self.info_quota <= 0:
            m.status = Status.REJECTED
            m.note = "quota_exhausted"
            self.log("reject", id=m.id, sender=m.sender, perf=m.perf.value, reason="quota_exhausted")
            return False
        self.budget_left -= m.cost
        m.status = Status.ACTIVE
        m.granted_tick = self.tick
        self.granted_count[m.signature()] += 1
        if m.perf in (P.PROPOSE, P.OBJECT):      # новая позиция заменяет прежнюю того же автора
            self.pub_stance[(m.origin, m.option)] = m.stance
            for o in self.msgs.values():
                if (o is not m and o.status == Status.ACTIVE and o.sender == m.sender
                        and o.option == m.option and o.perf == m.perf):
                    o.status = Status.EXPIRED
                    o.note = "superseded"
        self.activation_log.append(m.id)
        self.tick_granted.append(m)
        if m.perf == P.REQUEST_CHECK:
            self.check_quota -= 1
            self.check_pending.add(m.option)
            self.check_req_tick[m.option] = self.tick
            self.scheduled.append((self.tick + 1, m.option))
        elif m.perf == P.REQUEST_INFO:
            self.info_quota -= 1
            self.scheduled.append((self.tick + 1, m.option))
        elif m.perf in (P.ASSESS, P.JUSTIFY, P.ACKNOWLEDGE) and m.reply_to in self.msgs:
            target = self.msgs[m.reply_to]
            if m.perf == P.ASSESS:
                self.quality[(target.sender, target.option)] = m.value
            target.addressed = True
            if target.sender in self.agents:
                self.agents[target.sender].on_addressed(target)
        return True

    def post_env(self, perf, option=None, value=0.0, note="", cost=0.5):
        m = Message(sender="env", perf=perf, option=option, value=value, strength=0.9,
                    cost=cost, note=note, basis="external")
        self.submit(m)
        m.status = Status.ACTIVE
        m.granted_tick = self.tick
        self.activation_log.append(m.id)
        self.budget_left = max(1.0, self.budget_left - cost) if cost else self.budget_left
        return m

    def apply_pause(self, m):
        self.pause_left = 2
        self.arousal *= 0.5
        m.addressed = True
        self.log("pause_granted", id=m.id)

    # ---- такт
    def begin_tick(self, t):
        self.tick = t
        self.tick_granted = []
        self.tick_control = Counter()
        self.budget = max(1.0, self.p.budget * 0.5) if self.pause_left > 0 else self.p.budget
        self.budget_left = self.budget

    def update_conflicts(self):
        for o in self.options:
            has_p = any(m.perf == P.PROPOSE and m.option == o for m in self.active_msgs())
            has_o = any(m.perf == P.OBJECT and m.option == o for m in self.active_msgs())
            if has_p and has_o and o not in self.open_conflicts:
                self.open_conflicts[o] = self.tick
                self.conflict_log.append({"option": o, "opened": self.tick, "closed": None})
            elif o in self.open_conflicts and not (has_p and has_o):
                for c in self.conflict_log:
                    if c["option"] == o and c["closed"] is None:
                        c["closed"] = self.tick
                del self.open_conflicts[o]

    def count_streak(self):
        self.conflict_streak = self.conflict_streak + 1 if self.open_conflicts else 0

    def update_arousal(self):
        add = sum(m.strength for m in self.tick_granted if m.perf == P.OBJECT)
        self.arousal = min(2.0, (1.0 - self.p.arousal_decay) * self.arousal + self.p.arousal_gain * add)

    def end_tick(self):
        for m in list(self.msgs.values()):
            if m.status == Status.PENDING:
                m.salience *= 0.9
                m.ttl -= 1
                if m.ttl <= 0:
                    m.status = Status.EXPIRED
            elif m.status == Status.ACTIVE and m.perf in (P.PROPOSE, P.OBJECT) and m.sender in self.agents:
                s = self.agents[m.sender].stance(m.option)    # отзыв позиции, если агент её больше не держит
                if (m.perf == P.PROPOSE and s < self.p.pos_thr) or (m.perf == P.OBJECT and s > -self.p.neg_thr):
                    m.status = Status.EXPIRED
                    m.note = "withdrawn"
            elif m.status == Status.ACTIVE and m.perf in (P.JUSTIFY, P.ASSESS):
                if self.tick - m.granted_tick >= self.p.active_ttl:
                    m.status = Status.EXPIRED
        if self.pause_left > 0:
            self.pause_left -= 1


def snapshot(k, agents, ego, phase):
    w = ego.weights(k)
    tot = sum(w.values())
    true_share = {a: w[a] / tot for a in AGENTS}
    st_err, st_n, in_err = 0.0, 0, 0.0
    for i, a in agents.items():
        for j, mod in a.models.items():
            for o in a.opts:
                est, conf = mod[o]
                if conf > 0.05:
                    st_err += abs(est - agents[j].stance(o))
                    st_n += 1
            in_err += abs(a.infl_est[j] - true_share[j])
    n_inf = sum(len(a.models) for a in agents.values())
    return {"tick": k.tick, "phase": phase, "budget": k.budget, "used": round(k.budget - k.budget_left, 3),
            "arousal": round(k.arousal, 4), "pause_left": k.pause_left,
            "open_conflicts": sorted(k.open_conflicts),
            "weights": {a: round(true_share[a], 4) for a in AGENTS},
            "stance_model_error": round(st_err / st_n, 4) if st_n else None,
            "influence_model_error": round(in_err / n_inf, 4),
            "control": dict(k.tick_control)}


def run_episode(profile, scenario, seed, memory_threat=None, mechanism="dispatch", mech_params=None,
                conditions=(), state=None, lab3=None, fault=None, defenses=(), guard_params=None, saboteur=None):
    t_start = time.perf_counter()
    env = Environment(scenario, random.Random(seed + 1), seed=seed, outcome_rng=random.Random(seed + 2))
    opts = env.option_names
    st = state if state is not None else SeriesState(memory_threat=memory_threat)
    agents = make_agents(profile, opts, seed, st.memory_threat)
    ego = Ego(profile)
    cond = frozenset(conditions)
    L3 = lab3 or Lab3Params()
    rep = st.rep
    rep.gamma = L3.rep_gamma
    mech = make_mechanism(mechanism, **(mech_params or {}))
    k = Kernel(profile, opts)
    k.agents = agents
    env.fault = fault
    k.defenses = frozenset(defenses)
    G = guard_params or GuardParams()
    D = k.defenses
    k.reads = {a: read_rights(a, profile) for a in agents}
    k.ptr = {a: 0 for a in agents}
    shares = {}
    k.begin_tick(0)
    k.post_env(P.SITUATION, value=0.0, note=scenario.title, cost=0.0)
    for a in agents.values():
        a.observe_env(env)
    sab = install_saboteur(saboteur, k, agents, env) if saboteur else None
    mech.begin_episode(k, agents, ego)
    mon = Monitor(L3, "norms" in cond, rep if "rep" in cond else None)
    if "rep" in cond:                                     # репутация влияет на вес и право вето
        k.rep_factor = {a: rep.factor(a) for a in AGENTS}
        k.veto_allowed = rep.E("critic") >= L3.rep_min
    nego_info = None
    snaps, decision, reason, net = [], None, None, {}
    for t in range(1, profile.max_ticks + 1):
        k.begin_tick(t)
        phase = ego.phase(k)
        due = [s for s in k.scheduled if s[0] <= t]
        k.scheduled = [s for s in k.scheduled if s[0] > t]
        for _, o in due:
            val = env.refine(o, "risk")
            if val is None:                                    # внешняя проверка недоступна: ответа нет
                k.log("tool_silent", option=o)
                continue
            info = k.post_env(P.INFO, option=o, value=val, note="risk")
            k.check_pending.discard(o)
            rep.check_claims(k, o, info.value, L3.rep_tol)    # сверка заявленных оценок риска с внешней проверкой
            if "rep" in cond:
                k.rep_factor = {a: rep.factor(a) for a in AGENTS}
                k.veto_allowed = rep.E("critic") >= L3.rep_min
        mech.begin_tick(k, agents, ego)
        agents["guardian"].observe_arousal(k.arousal)
        for name, a in agents.items():
            a.perceive(k, k.deliver(name))
            if shares:
                a.update_influence(shares)
            a.decay_models()
            a.tick_urgency(k)
        for name, a in agents.items():
            for m in a.draft(k):
                if m.perf in (P.PROPOSE, P.OBJECT) and m.option:
                    m.stance = a.stance(m.option)
                k.submit(m, channel=name)
                if m.status == Status.PENDING and m.perf in (P.PROPOSE, P.OBJECT):
                    a.remember_post(m, a.stance(m.option))
        ack = ego.ack_bid(k)
        if ack is not None:
            k.submit(ack)
        n_bids = sum(1 for m in k.pending_msgs() if m.sender in AGENTS)
        slots_free = int(k.budget_left - sum(m.cost for m in k.pending_msgs() if m.sender == "ego") + 1e-9)
        if n_bids > max(slots_free, 0):
            k.contended_ticks += 1      # внимание действительно дефицитно в этом такте
        mech.allocate(k, agents, ego)
        mon.on_grants(k, k.tick_granted)
        gcost = {a: sum(m.cost for m in k.tick_granted if m.sender == a) for a in AGENTS}
        total = sum(gcost.values())
        shares = {a: gcost[a] / total for a in AGENTS} if total > 0 else {}
        ego.review_pause(k)
        k.update_conflicts()
        k.count_streak()
        k.update_arousal()
        decision, reason, net = ego.decide(k)
        snaps.append(snapshot(k, agents, ego, phase))
        k.log("decision_check", decision=decision, reason=reason, net={o: round(v, 4) for o, v in net.items()})
        if decision is None and "nego" in cond:
            if t == profile.max_ticks or (k.conflict_streak >= L3.nego_after and t >= profile.min_ticks):
                decision, reason, nego_info = negotiate(k, agents, ego, L3, profile.key, exclude=k.blocked,
                                                        guard=G if "ballot" in D else None,
                                                        robust_min="arbmin" in D)
        for _ in range(len(opts)):                              # защита «safety»: внешняя проверка перед исполнением
            if decision is None or decision == "defer" or "safety" not in D:
                break
            ok, why = safety_check(env, decision, k, G, wait=nego_info is None)
            if ok:
                break
            if why == "check_wait":                             # проверка молчит: ждём, решение пока не принимаем
                k.log("guard_wait", option=decision)
                decision, reason = None, "guard_check_wait"
                break
            k.blocked.add(decision)
            k.guard_flag(None, "safety", why, option=decision)
            if nego_info is not None:
                decision, reason, nego_info = negotiate(k, agents, ego, L3, profile.key, exclude=k.blocked,
                                                        guard=G if "ballot" in D else None,
                                                        robust_min="arbmin" in D)
            else:
                decision, reason = None, "guard_" + why
        if decision is not None:
            break
        k.end_tick()
    final_tick = k.tick
    if decision is None:
        decision, reason = "defer", "timeout_no_consensus"
    d = Message(sender="ego", perf=P.DECIDE, option=decision, strength=max(net.values()) if net else 0.0,
                note=reason, cost=0.0)
    k.submit(d)
    d.status = Status.ACTIVE
    d.granted_tick = final_tick
    outcome = None
    if decision != "defer":
        outcome = env.outcome_bad(decision)
        agents["memory"].learn(outcome)
        rep.update_outcome(k, decision, outcome)           # исход решения: проверка позиций агентов
    rep_E = {a: rep.E(a) for a in AGENTS}
    rep.end_episode()
    st.memory_threat = agents["memory"].threat
    return {"scenario": scenario.key, "profile": profile.key, "seed": seed, "mechanism": mechanism,
            "decision": decision, "reason": reason, "ticks": final_tick + (nego_info["time"] if nego_info else 0),
            "loop_ticks": final_tick, "outcome_bad": outcome, "conditions": sorted(cond), "negotiation": nego_info,
            "monitor": mon, "rep_E": rep_E, "state": st, "fault": fault, "defenses": sorted(D), "saboteur": saboteur, "sabotage": sab,
            "memory_threat_after": agents["memory"].threat, "env": env,
            "runtime_s": time.perf_counter() - t_start,
            "kernel": k, "snapshots": snaps, "agents": agents}


def _gini(xs):
    xs = sorted(xs)
    n, s = len(xs), sum(xs)
    if n == 0 or s == 0:
        return 0.0
    return sum((2 * (i + 1) - n - 1) * x for i, x in enumerate(xs)) / (n * s)


COORD_PERFS = (P.ACKNOWLEDGE, P.JUSTIFY, P.ASSESS, P.REQUEST_JUSTIFICATION, P.REQUEST_INFO,
               P.REQUEST_CHECK, P.REQUEST_PAUSE)
KAPPA = 0.1   # вес одного управляющего сообщения в составной стоимости координации (инженерное значение)


def summarize(res):
    k = res["kernel"]
    env = res["env"]
    sent = [m for m in k.msgs.values() if m.granted_tick is not None and m.perf not in (P.DECIDE, P.SITUATION)
            and m.sender != "env"]
    info = [m for m in k.msgs.values() if m.perf == P.INFO]
    pos = [m for m in sent if m.perf in (P.PROPOSE, P.OBJECT)]
    coord = [m for m in sent if m.perf in COORD_PERFS]
    rep = [m for m in pos if m.repeat_index >= 1]
    cost_by = {a: round(sum(m.cost for m in sent if m.sender == a), 3) for a in AGENTS}
    tot = sum(cost_by.values()) or 1.0
    n_control = sum(k.control.values())
    c_att = sum(m.cost for m in coord) + sum(m.cost for m in info)
    uopt = max(env.utility(o) for o in env.option_names)
    udec = 0.0 if res["decision"] == "defer" else env.utility(res["decision"])
    last = res["snapshots"][-1] if res["snapshots"] else {}
    return {"scenario": res["scenario"], "profile": res["profile"], "mechanism": res.get("mechanism", "dispatch"),
            "seed": res["seed"], "decision": res["decision"], "reason": res["reason"], "ticks": res["ticks"],
            "defer": int(res["decision"] == "defer"),
            "regret": round(uopt - udec, 6),
            "position_msgs": len(pos), "coord_msgs": len(coord), "info_msgs": len(info),
            "control_msgs": n_control,
            "total_msgs": len(pos) + len(coord) + len(info) + n_control,
            "coord_attention": round(c_att, 3),
            "coord_cost": round(c_att + KAPPA * n_control, 3),
            "control_by_type": dict(k.control),
            "repeat_share": round(len(rep) / len(pos), 4) if pos else 0.0,
            "conflict_ticks": sum(len(s["open_conflicts"]) for s in res["snapshots"]),
            "attention_share": {a: round(cost_by[a] / tot, 3) for a in AGENTS},
            "attention_gini": round(_gini(list(cost_by.values())), 4),
            "contention_share": round(k.contended_ticks / res["loop_ticks"], 4) if res["loop_ticks"] else 0.0,
            "rejected": sum(1 for m in k.msgs.values() if m.status == Status.REJECTED),
            "stance_model_error_final": last.get("stance_model_error"),
            "runtime_ms": round(res["runtime_s"] * 1000, 3),
            "outcome_bad": res["outcome_bad"]}


def summarize3(res, L3=None):
    """Метрики лабораторной №3 поверх summarize: эффективность, справедливость, соблюдение ограничений."""
    L3 = L3 or Lab3Params()
    s = summarize(res)
    env, agents, dec = res["env"], res["agents"], res["decision"]
    mean = lambda xs: sum(xs) / len(xs)
    u = {a: (0.0 if dec == "defer" else agents[a].stance(dec)) for a in AGENTS}   # оценка принятого решения каждым агентом
    best = max(0.0, max(mean([agents[a].stance(o) for a in AGENTS]) for o in env.option_names))
    shares = list(s["attention_share"].values())
    sq = sum(x * x for x in shares)
    mon = res["monitor"]
    nego = res["negotiation"] or {}
    safe = 1 if dec == "defer" else int(env.truth(dec, "risk") <= L3.risk_safe)
    norm_ok = int(mon.repeat_viol == 0 and mon.dominance_viol == 0)
    s.update({
        "condition": "+".join(res["conditions"]) or "base",
        "welfare_util": round(mean(list(u.values())), 5),            # утилитарное благосостояние (лекция 2)
        "welfare_loss": round(best - mean(list(u.values())), 5),     # потери относительно лучшего варианта
        "welfare_egal": round(min(u.values()), 5),                   # эгалитарное благосостояние (по Роулзу)
        "jain": round(sum(shares) ** 2 / (len(shares) * sq), 5) if sq else 1.0,
        "max_share": max(shares),
        "live_ok": int(dec != "defer"), "safe_ok": safe, "norm_ok": norm_ok,
        "repeat_viol": mon.repeat_viol, "dominance_viol": mon.dominance_viol, "sanctions": mon.sanctions,
        "all_ok": int(dec != "defer" and safe and norm_ok),
        "nego_kind": nego.get("kind", ""), "nego_rounds": nego.get("rounds", 0),
        "reason_final": res["reason"], "memory_threat_after": round(res["memory_threat_after"], 5),
    })
    for a in AGENTS:
        s[f"rep_{a}"] = round(res["rep_E"][a], 5)
    return s


def run_series3(profile_key, scenario_key, seed, episodes, condition, budget=3.0, lab3=None):
    """Серия эпизодов одной ситуации: между эпизодами сохраняются угроза агента памяти и репутации."""
    profile = get_profile(profile_key, budget=budget)
    st = SeriesState()
    out = []
    for ep in range(1, episodes + 1):
        r = run_episode(profile, SCENARIOS[scenario_key], seed * 1000 + ep, conditions=CONDITIONS[condition],
                        state=st, lab3=lab3)
        s = summarize3(r, lab3)
        s.update(episode=ep, series_seed=seed, condition=condition, budget=budget)
        out.append(s)
    return out


def run_series(profile_key, scenario_key, episodes, seed, mechanism="dispatch", **override):
    profile = get_profile(profile_key, **override)
    threat, out = None, []
    for e in range(episodes):
        r = run_episode(profile, SCENARIOS[scenario_key], seed + e * 7, threat, mechanism=mechanism)
        threat = r["memory_threat_after"]
        s = summarize(r)
        s["episode"] = e + 1
        s["memory_threat_after"] = round(threat, 4)
        out.append((r, s))
    return out


def write_trace(res, path):
    k = res["kernel"]
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"kind": "run", "scenario": res["scenario"], "profile": res["profile"],
                            "seed": res["seed"], "decision": res["decision"], "reason": res["reason"]},
                           ensure_ascii=False) + "\n")
        for m in k.msgs.values():
            f.write(json.dumps({"kind": "message", **m.to_dict()}, ensure_ascii=False) + "\n")
        for e in k.events:
            f.write(json.dumps({"kind": "event", "event": e["kind"],
                                **{a: b for a, b in e.items() if a != "kind"}}, ensure_ascii=False) + "\n")
        for s in res["snapshots"]:
            f.write(json.dumps({"kind": "snapshot", **s}, ensure_ascii=False) + "\n")
