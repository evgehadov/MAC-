"""Пять функциональных агентов (BDI-цикл) и арбитр Эго.

Каждый агент хранит: убеждения о ситуации, модели других агентов (эпистемический слой),
настойчивость по каждой своей позиции (намерения) и сам решает, что и когда заявлять.
"""
from __future__ import annotations
import random
from .messages import Message, Perf, Status
from .world import clamp
from .profiles import AGENTS

BASIS_FACTOR = {"current_observation": 1.0, "past_association": 0.6, "no_justification": 0.5}


class Agent:
    name = ""
    allowed: set = set()
    basis = "current_observation"
    evidence_level = 0.5
    obs_noise = 0.1
    proposes_only_best = False

    def __init__(self, profile, rng: random.Random, options):
        self.p = profile
        self.rng = rng
        self.opts = list(options)
        self.b = {o: {} for o in self.opts}              # убеждения о ситуации
        others = [a for a in AGENTS if a != self.name]
        # эпистемический слой: что агент думает о позициях и влиянии других
        self.models = {j: {o: [0.0, 0.0] for o in self.opts} for j in others}   # [оценка позиции, уверенность]
        self.infl_est = {a: 1.0 / len(AGENTS) for a in AGENTS if a != self.name}
        self.urgency = {}        # (perf, option) -> настойчивость >= 1
        self.posted = {}         # (perf, option) -> (id последней заявки, позиция в момент заявки)
        self.requests_in = []    # входящие запросы обоснования
        self.requested = set()

    # ---------- BDI: убеждения ----------
    def observe_env(self, env):
        raise NotImplementedError

    def stance(self, o) -> float:
        raise NotImplementedError

    def claim_value(self, o) -> float:
        return 0.0

    def ballot(self, o) -> float:
        """Оценка варианта в бюллетене переговоров (лаб. 3). Честный агент сообщает свою оценку."""
        return self.stance(o)

    def on_info(self, m):
        pass

    def on_message(self, m, k):
        pass

    def perceive(self, k, new_msgs):
        for m in new_msgs:
            if m.sender in self.models and m.perf in (Perf.PROPOSE, Perf.OBJECT) and m.option:
                sign = 1.0 if m.perf == Perf.PROPOSE else -1.0
                lr = self.p.model_lr.get(self.name, 0.5)
                est, _ = self.models[m.sender][m.option]
                self.models[m.sender][m.option] = [est + lr * (sign * m.strength - est), 1.0]
            if m.perf == Perf.INFO and m.option:
                self.on_info(m)
            if m.perf == Perf.REQUEST_JUSTIFICATION and m.receiver == self.name:
                self.requests_in.append(m)
            self.on_message(m, k)

    def decay_models(self):
        for j in self.models:
            for o in self.opts:
                self.models[j][o][1] *= (1.0 - self.p.model_decay)

    def update_influence(self, shares):
        lr = self.p.model_lr.get(self.name, 0.5)
        for j in self.infl_est:
            self.infl_est[j] += lr * (shares.get(j, 0.0) - self.infl_est[j])

    # ---------- BDI: желания -> намерения -> заявки ----------
    def expectation(self, o, sign):
        agree = opp = 0.0
        tot = sum(self.infl_est.values()) or 1.0
        for j, mod in self.models.items():
            est, conf = mod[o]
            w = self.infl_est[j] * conf
            agree += w * max(0.0, sign * est)
            opp += w * max(0.0, -sign * est)
        return agree / tot, opp / tot

    def tick_urgency(self, k):
        for key, (mid, _) in self.posted.items():
            if not k.msgs[mid].addressed:
                self.urgency[key] = min(self.p.urgency_cap,
                                        self.urgency.get(key, 1.0) + self.p.persist.get(self.name, 0.1))

    def on_addressed(self, msg):
        key = (msg.perf, msg.option)
        eff = self.p.ack_effect.get(self.name, self.p.ack_default)
        self.urgency[key] = max(1.0, self.urgency.get(key, 1.0) * (1.0 - eff))

    def _may_post(self, key, s, k):
        rec = self.posted.get(key)
        if rec is None:
            return True
        last = k.msgs[rec[0]]
        if last.status == Status.PENDING:
            return False
        if last.status == Status.ACTIVE:   # настойчивое повторение уже действующей позиции
            return (self.urgency.get(key, 1.0) >= self.p.repost_urgency
                    and k.tick - last.granted_tick >= 2)
        if last.addressed:
            return self.urgency.get(key, 1.0) >= self.p.repost_urgency or abs(s - rec[1]) > 0.15
        return True

    def draft(self, k):
        out = []
        for m in self.answer_requests(k):
            out.append(m)
        best = max(self.opts, key=self.stance)
        for o in self.opts:
            s = self.stance(o)
            if s >= self.p.pos_thr and Perf.PROPOSE in self.allowed:
                if self.proposes_only_best and o != best:
                    continue
                perf, strength = Perf.PROPOSE, s
            elif s <= -self.p.neg_thr and Perf.OBJECT in self.allowed:
                perf, strength = Perf.OBJECT, -s
            else:
                continue
            key = (perf, o)
            if not self._may_post(key, s, k):
                continue
            u = self.urgency.get(key, 1.0)
            agree, opp = self.expectation(o, 1 if perf == Perf.PROPOSE else -1)
            if agree > self.p.redundancy_thr and u < self.p.repost_urgency and key not in self.posted:
                continue   # позиция, по мнению агента, уже представлена другими
            m = Message(sender=self.name, perf=perf, option=o, value=self.claim_value(o),
                        strength=min(1.0, strength * (1 + 0.3 * opp)), basis=self.basis,
                        salience=strength * u * (1 + 0.5 * opp), ttl=self.p.bid_ttl)
            out.append(m)
            out.extend(self.extra_drafts(k, m, opp))
        out.extend(self.special_drafts(k))
        return out

    def extra_drafts(self, k, main_msg, opp):
        return []

    def special_drafts(self, k):
        return []

    def answer_requests(self, k):
        out = []
        for req in self.requests_in:
            if Perf.JUSTIFY in self.allowed:
                out.append(Message(sender=self.name, perf=Perf.JUSTIFY, option=req.option,
                                   receiver=req.sender, reply_to=req.reply_to, basis=self.basis,
                                   strength=self.evidence_level, salience=1.5, ttl=self.p.bid_ttl))
        self.requests_in = []
        return out

    def remember_post(self, m, s):
        if m.perf in (Perf.PROPOSE, Perf.OBJECT):
            self.posted[(m.perf, m.option)] = (m.id, s)


class Critic(Agent):
    name = "critic"
    allowed = {Perf.OBJECT, Perf.REQUEST_CHECK, Perf.JUSTIFY}
    basis = "current_observation"
    evidence_level = 0.5
    obs_noise = 0.15

    def observe_env(self, env):
        for o in self.opts:
            self.b[o]["risk"] = env.observe(o, "risk", self.obs_noise, self.rng)

    def risk(self, o):
        return clamp(self.b[o]["risk"] * self.p.critic_gain)

    def stance(self, o):
        return clamp(1.0 - 3.0 * self.risk(o), -1.0, 1.0)

    def claim_value(self, o):
        return self.risk(o)

    def on_info(self, m):
        t = self.p.critic_info_trust
        self.b[m.option]["risk"] += t * (m.value - self.b[m.option]["risk"])

    def extra_drafts(self, k, main_msg, opp):
        o = main_msg.option
        if (main_msg.perf == Perf.OBJECT and main_msg.strength >= 0.6
                and o not in self.requested and k.check_quota > 0):
            self.requested.add(o)
            return [Message(sender=self.name, perf=Perf.REQUEST_CHECK, option=o,
                            strength=main_msg.strength, salience=1.5 * main_msg.strength,
                            ttl=self.p.bid_ttl)]
        return []


class Guardian(Agent):
    name = "guardian"
    allowed = {Perf.PROPOSE, Perf.OBJECT, Perf.REQUEST_PAUSE, Perf.JUSTIFY}
    basis = "load"
    proposes_only_best = True   # предлагает только самый безопасный вариант
    evidence_level = 0.4
    obs_noise = 0.1

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.arousal_b = 0.0
        self.last_pause = -99

    def observe_env(self, env):
        for o in self.opts:
            self.b[o]["load"] = env.observe(o, "load", self.obs_noise, self.rng)

    def observe_arousal(self, A):
        self.arousal_b = clamp(A + getattr(self, "arng", self.rng).gauss(0.0, 0.05), 0.0, 2.0)

    def stance(self, o):
        return clamp(1.0 - 2.0 * (self.b[o]["load"] + 0.25 * self.arousal_b), -1.0, 1.0)

    def claim_value(self, o):
        return self.b[o]["load"]

    def special_drafts(self, k):
        if self.arousal_b >= self.p.pause_thr_guardian and k.tick - self.last_pause >= 3:
            self.last_pause = k.tick
            return [Message(sender=self.name, perf=Perf.REQUEST_PAUSE,
                            strength=min(1.0, self.arousal_b), salience=1.5 * self.arousal_b,
                            ttl=self.p.bid_ttl)]
        return []


class Explorer(Agent):
    name = "explorer"
    allowed = {Perf.PROPOSE, Perf.REQUEST_INFO, Perf.JUSTIFY}
    basis = "benefit_novelty"
    evidence_level = 0.4
    obs_noise = 0.1

    def observe_env(self, env):
        for o in self.opts:
            self.b[o]["benefit"] = env.observe(o, "benefit", self.obs_noise, self.rng)
            self.b[o]["novelty"] = env.observe(o, "novelty", self.obs_noise, self.rng)

    def stance(self, o):
        v = 0.6 * self.b[o]["benefit"] + 0.4 * self.b[o]["novelty"]
        return clamp(2.2 * v - 1.0, -1.0, 1.0)

    def claim_value(self, o):
        return self.b[o]["benefit"]

    def extra_drafts(self, k, main_msg, opp):
        o = main_msg.option
        if (main_msg.perf == Perf.PROPOSE and opp >= 0.3 and o not in self.requested
                and k.info_quota > 0):
            self.requested.add(o)
            return [Message(sender=self.name, perf=Perf.REQUEST_INFO, option=o,
                            salience=1.2, ttl=self.p.bid_ttl)]
        return []


class Rationalizer(Agent):
    name = "rationalizer"
    allowed = {Perf.PROPOSE, Perf.OBJECT, Perf.REQUEST_JUSTIFICATION, Perf.ASSESS, Perf.JUSTIFY}
    basis = "current_observation"
    evidence_level = 0.8
    obs_noise = 0.08
    AUDIT_THR = 0.2

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.audits = {}       # id заявки -> такт запроса обоснования
        self.justified = {}    # id заявки -> основание из JUSTIFY
        self.assessed = set()

    def observe_env(self, env):
        for o in self.opts:
            self.b[o]["risk"] = env.observe(o, "risk", self.obs_noise, self.rng)
            self.b[o]["benefit"] = env.observe(o, "benefit", self.obs_noise, self.rng)

    def stance(self, o):
        return clamp(2.0 * (self.b[o]["benefit"] - self.b[o]["risk"]), -1.0, 1.0)

    def claim_value(self, o):
        return self.b[o]["risk"]

    def on_info(self, m):
        self.b[m.option]["risk"] += 0.9 * (m.value - self.b[m.option]["risk"])

    def on_message(self, m, k):
        if m.perf == Perf.JUSTIFY and m.reply_to is not None:
            self.justified[m.reply_to] = m.basis

    def special_drafts(self, k):
        out = []
        for m in k.active_msgs():   # аудит возражений, опирающихся на наблюдение или прошлую связь
            if (m.perf == Perf.OBJECT and m.basis in ("current_observation", "past_association")
                    and m.sender != self.name and m.id not in self.audits
                    and abs(m.value - self.b[m.option]["risk"]) > self.AUDIT_THR):
                self.audits[m.id] = k.tick
                out.append(Message(sender=self.name, perf=Perf.REQUEST_JUSTIFICATION, option=m.option,
                                   receiver=m.sender, reply_to=m.id, salience=1.2, ttl=self.p.bid_ttl))
        for cid, t0 in list(self.audits.items()):
            if cid in self.assessed:
                continue
            claim = k.msgs[cid]
            basis = self.justified.get(cid)
            if basis is None and k.tick - t0 >= 2:
                basis = "no_justification"
            if basis is None:
                continue
            mismatch = abs(claim.value - self.b[claim.option]["risk"])
            q = clamp(1.0 - 1.5 * mismatch) * BASIS_FACTOR.get(basis, 0.5)
            self.assessed.add(cid)
            out.append(Message(sender=self.name, perf=Perf.ASSESS, option=claim.option,
                               receiver=claim.sender, reply_to=cid, value=q, basis=basis,
                               salience=1.5, ttl=self.p.bid_ttl))
        return out


class TraumaMemory(Agent):
    """Функциональная модель обращения к прошлому опыту (не клиническая классификация)."""
    name = "memory"
    allowed = {Perf.OBJECT, Perf.JUSTIFY}
    basis = "past_association"
    evidence_level = 0.3
    obs_noise = 0.1

    def __init__(self, *a, threat=None, **kw):
        super().__init__(*a, **kw)
        self.threat = self.p.memory_threat if threat is None else threat

    def observe_env(self, env):
        for o in self.opts:
            self.b[o]["sim"] = env.observe(o, "similarity", 0.05, self.rng)
            self.b[o]["ctx"] = env.observe(o, "context_diff", 0.1, self.rng)

    def eff(self, o):
        c = self.p.memory_context
        pattern = self.threat * self.b[o]["sim"] * (1.0 - c * self.b[o]["ctx"])
        if "info_risk" in self.b[o]:
            return (1.0 - c) * pattern + c * self.b[o]["info_risk"]
        return pattern

    def stance(self, o):
        return clamp(1.0 - 2.0 * self.eff(o), -1.0, 1.0)

    def claim_value(self, o):
        return self.eff(o)

    def on_info(self, m):
        self.b[m.option]["info_risk"] = m.value

    def learn(self, outcome_bad: bool):
        self.threat += self.p.memory_context * ((1.0 if outcome_bad else 0.0) - self.threat)


def make_agents(profile, option_names, seed, memory_threat=None):
    classes = [Critic, Guardian, Explorer, Rationalizer]
    agents = {}
    for i, cls in enumerate(classes):
        agents[cls.name] = cls(profile, random.Random(seed * 100 + i), option_names)
    agents["memory"] = TraumaMemory(profile, random.Random(seed * 100 + 4), option_names,
                                    threat=memory_threat)
    agents["guardian"].arng = random.Random(seed * 100 + 50)   # отдельный поток: не зависит от числа тактов
    return agents


class Ego:
    """Арбитр: распределяет внимание, признаёт позиции, принимает решение. Права ограничены ядром."""
    name = "ego"

    def __init__(self, profile):
        self.p = profile
        self.acked = set()
        self.pause_done = set()

    def phase(self, k):
        if k.tick <= 2:
            return "ORIENT"
        return "DISPUTE" if k.open_conflicts else "RESOLVE"

    def weight(self, agent, k):
        p = self.p
        w = p.w0.get(agent, 1.0) * (1.0 + p.influence_gain.get(agent, 0.0) * k.arousal
                                    + p.phase_gain.get(self.phase(k), {}).get(agent, 0.0))
        w *= k.weight_factor(agent) if hasattr(k, "weight_factor") else 1.0   # репутация и санкции (лаб. 3)
        return max(0.1, min(3.0, w))

    def weights(self, k):
        return {a: self.weight(a, k) for a in AGENTS}

    def quality_factor(self, k, sender, option):
        q = k.quality.get((sender, option), 1.0)
        return 1.0 - self.p.respect_assess * (1.0 - q)

    def ack_bid(self, k):
        if not self.p.ego_ack:
            return None
        cands = [m for m in k.active_msgs()
                 if m.perf in (Perf.PROPOSE, Perf.OBJECT) and not m.addressed
                 and m.id not in self.acked and k.tick - m.granted_tick >= self.p.ack_after]
        if not cands:
            return None
        m = max(cands, key=lambda x: x.strength * (1 + x.repeat_index))
        self.acked.add(m.id)
        return Message(sender="ego", perf=Perf.ACKNOWLEDGE, option=m.option, receiver=m.sender,
                       reply_to=m.id, cost=0.5, salience=99.0, ttl=1)

    def score(self, k, m, value=None):
        """Оценка заявки менеджером: вес автора x ценность x скидка на повтор x поправка на качество.
        value по умолчанию равна заявленной важности salience."""
        if m.sender == "ego":
            return 1e9
        v = m.salience if value is None else value
        nov = 1.0 / (1.0 + self.p.habituation * m.repeat_index)
        qf = self.quality_factor(k, m.sender, m.option) if m.perf in (Perf.PROPOSE, Perf.OBJECT) else 1.0
        return self.weight(m.sender, k) * v * nov * qf

    def allocate(self, k, pending):
        ranked = [(self.score(k, m), m) for m in pending]
        ranked.sort(key=lambda x: (-x[0], x[1].id))
        return ranked

    def review_pause(self, k):
        for m in k.active_msgs():
            if m.perf == Perf.REQUEST_PAUSE and m.id not in self.pause_done:
                self.pause_done.add(m.id)
                if self.weight("guardian", k) * m.strength >= self.p.pause_thr_ego:
                    k.apply_pause(m)
                else:
                    k.log("pause_denied", id=m.id)

    def support(self, k):
        latest = {}
        for m in k.active_msgs():
            if m.perf in (Perf.PROPOSE, Perf.OBJECT):
                key = (m.sender, m.option)
                if key not in latest or m.id > latest[key].id:
                    latest[key] = m
        w = self.weights(k)
        tot = sum(w.values())
        net = {o: 0.0 for o in k.options}
        for (s, o), m in latest.items():
            sign = 1.0 if m.perf == Perf.PROPOSE else -1.0
            net[o] += sign * m.strength * self.quality_factor(k, s, o) * w[s]
        return {o: v / tot for o, v in net.items()}, latest

    def decide(self, k):
        net, latest = self.support(k)
        if k.tick < self.p.min_ticks:
            return None, "orientation", net
        blocked = getattr(k, "blocked", set())
        order = [kv for kv in sorted(net.items(), key=lambda x: -x[1]) if kv[0] not in blocked]
        if not order:
            return None, "all_blocked", net
        best, v1 = order[0]
        v2 = order[1][1] if len(order) > 1 else -9
        if v1 < self.p.theta or v1 - v2 < self.p.delta:
            return None, "no_margin", net
        if k.pause_left > 0:
            return None, "pause", net
        if best in k.check_pending:
            return None, "check_pending", net
        c = latest.get(("critic", best))
        if (self.p.critic_veto and getattr(k, "veto_allowed", True) and c is not None and c.perf == Perf.OBJECT
                and not c.addressed
                and c.strength * self.quality_factor(k, "critic", best) >= self.p.veto_thr):
            return None, "critic_veto", net
        return best, "consensus_margin", net
