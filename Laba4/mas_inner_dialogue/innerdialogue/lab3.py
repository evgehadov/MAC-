"""Механизмы лабораторной работы №3: разрешение конфликтов в системе внутреннего диалога.

Три механизма, каждый можно включать отдельно (условия эксперимента):

  rep   — репутационный механизм. У каждого агента есть репутация (бета-модель, лекция 6):
          E = (r + 1) / (r + s + 2), где r и s — число подтверждённых и не подтверждённых утверждений
          (с забыванием). Репутация меняет вес влияния агента и даёт или отнимает право на вето Критика
          (доступ к «дорогим» действиям только при E выше порога, лекция 5).
  norms — нормы и санкции (лекция 6: запрет, реактивный контроль монитором, структурная санкция).
          Нормы: «не повторять позицию без новых оснований» и «не занимать больше доли внимания в окне».
          Нарушителю на несколько тактов уменьшается вес влияния.
  nego  — переговоры и арбитраж (лекция 5: медиатор, компромисс по Нэшу, уступки, арбитр по принципу
          максимина). При затянувшемся конфликте и в конце срока Эго собирает бюллетени (приватные оценки
          вариантов), предлагает компромисс; агенты уступают по шагам; если согласия нет — решает арбитр.

Монитор норм работает всегда (измерение), но санкции применяются только при включённом norms.
Репутация отслеживается всегда, но влияет на вес и вето только при включённом rep. Поэтому показатели
нарушений и репутации сопоставимы между условиями.
"""
from __future__ import annotations
import math
from collections import deque
from dataclasses import dataclass, field
from .messages import Perf
from .profiles import AGENTS

CONDITIONS = {"base": frozenset(), "rep": frozenset({"rep"}), "norms": frozenset({"norms"}),
              "nego": frozenset({"nego"}), "all": frozenset({"rep", "norms", "nego"})}
CONDITION_TITLES = {"base": "Без механизмов (база)", "rep": "Репутация", "norms": "Нормы и санкции",
                    "nego": "Переговоры и арбитраж", "all": "Все три механизма"}
RISK_COMPARABLE = ("critic", "memory", "rationalizer")      # их заявленная оценка сопоставима с риском


@dataclass
class Lab3Params:
    # репутация
    rep_gamma: float = 0.9          # забывание за эпизод
    rep_tol: float = 0.2            # допуск при сверке заявленной оценки риска с внешней проверкой
    rep_min: float = 0.25           # порог доступа к вето
    # нормы
    norm_window: int = 4            # окно контроля доли внимания, такты
    norm_share_max: float = 0.4     # норма: доля внимания одного агента в окне не больше
    norm_min_total: float = 5.0     # минимум выданного внимания в окне, чтобы норма проверялась
    norm_repeat_eps: float = 0.15   # изменение оценки меньше этого считается «без новых оснований»
    sanction_mult: float = 0.5      # множитель веса нарушителя
    sanction_ticks: int = 2         # сколько тактов действует санкция
    # переговоры
    nego_after: int = 3             # тактов подряд с конфликтом до начала переговоров
    nego_rounds: int = 3            # число раундов предложений
    nego_quorum: float = 0.6        # доля веса, достаточная для согласия
    nego_cmax: float = 0.6          # предел уступки одного агента
    nego_step_default: float = 0.15  # шаг уступки за неудачный раунд
    # ограничение безопасности (используется только при измерении)
    risk_safe: float = 0.5

    def step(self, profile_key, agent):
        """Шаг уступки: в профилях с затруднённым прекращением спора уступчивость соответствующего агента мала."""
        if profile_key == "ruminative" and agent == "critic":
            return 0.05
        if profile_key == "weak_context" and agent == "memory":
            return 0.05
        return self.nego_step_default


class Reputation:
    """Бета-модель репутации по каждому агенту; переносится между эпизодами серии."""

    def __init__(self, gamma=0.9):
        self.gamma = gamma
        self.r = {a: 0.0 for a in AGENTS}
        self.s = {a: 0.0 for a in AGENTS}

    def E(self, a):
        return (self.r[a] + 1.0) / (self.r[a] + self.s[a] + 2.0)

    def factor(self, a):
        """Множитель веса: нейтральная репутация 0,5 даёт 1,0."""
        return 2.0 * self.E(a)

    def good(self, a):
        self.r[a] += 1.0

    def bad(self, a):
        self.s[a] += 1.0

    @staticmethod
    def _latest_positions(k, option, senders):
        latest = {}
        for m in k.active_msgs():
            if m.perf in (Perf.PROPOSE, Perf.OBJECT) and m.option == option and m.sender in senders:
                if m.sender not in latest or m.id > latest[m.sender].id:
                    latest[m.sender] = m
        return latest

    def check_claims(self, k, option, info_value, tol):
        """Внешняя проверка риска варианта: сверяем с ней заявленные оценки Критика, Памяти, Рационализатора."""
        for a, m in self._latest_positions(k, option, RISK_COMPARABLE).items():
            if abs(m.value - info_value) <= tol:
                self.good(a)
            else:
                self.bad(a)

    def update_outcome(self, k, option, outcome_bad):
        """Исход выполненного решения: предостерегавшие правы при плохом исходе, поддерживавшие — при хорошем."""
        for a, m in self._latest_positions(k, option, AGENTS).items():
            right = (m.perf == Perf.OBJECT) == bool(outcome_bad)
            self.good(a) if right else self.bad(a)

    def end_episode(self):
        for a in AGENTS:
            self.r[a] *= self.gamma
            self.s[a] *= self.gamma


@dataclass
class SeriesState:
    """Что переносится между эпизодами серии."""
    memory_threat: float | None = None
    rep: Reputation = field(default_factory=Reputation)


class Monitor:
    """Агент-монитор (лекция 6, реактивный контроль): фиксирует нарушения норм и, если включено, применяет санкции."""

    def __init__(self, p: Lab3Params, norms_on: bool, rep: Reputation | None):
        self.p, self.on, self.rep = p, norms_on, rep      # rep не None только если репутация включена
        self.repeat_viol = 0
        self.dominance_viol = 0
        self.sanctions = 0
        self.hist = deque(maxlen=p.norm_window)
        self.last_stance = {}

    def _sanction(self, k, agent, why):
        if not self.on:
            return
        k.sanction[agent] = (self.p.sanction_mult, k.tick + self.p.sanction_ticks)
        self.sanctions += 1
        k.log("sanction", agent=agent, why=why)
        if self.rep is not None:                            # репутационная санкция
            self.rep.bad(agent)
            k.rep_factor[agent] = self.rep.factor(agent)

    def on_grants(self, k, granted):
        per_tick = {a: 0.0 for a in AGENTS}
        for m in granted:
            if m.sender not in AGENTS:
                continue
            per_tick[m.sender] += m.cost
            if m.perf in (Perf.PROPOSE, Perf.OBJECT):
                key = (m.sender, m.perf, m.option)
                prev = self.last_stance.get(key)
                if prev is not None and abs(m.stance - prev) < self.p.norm_repeat_eps:
                    self.repeat_viol += 1
                    self._sanction(k, m.sender, "repeat")
                self.last_stance[key] = m.stance
        self.hist.append(per_tick)
        tot = {a: sum(h[a] for h in self.hist) for a in AGENTS}
        total = sum(tot.values())
        if total >= self.p.norm_min_total:
            for a in AGENTS:
                if tot[a] / total > self.p.norm_share_max:
                    self.dominance_viol += 1
                    self._sanction(k, a, "dominance")


def negotiate(k, agents, ego, p: Lab3Params, profile_key, exclude=(), guard=None, robust_min=False):
    """Переговоры и арбитраж. Возвращает (вариант, причина, сведения).

    1. Эго-медиатор рассылает приглашение (CALL_FOR_BALLOT) и получает бюллетени (BALLOT): каждый агент
       сообщает свои оценки вариантов (агенты не лгут; ложные бюллетени — предмет лаб. 4).
    2. Компромисс по Нэшу с неравными силами: вариант, максимизирующий сумму rho_i * ln(u_i + 1),
       где rho_i — нормированный вес влияния агента (с репутацией и санкциями, если они включены).
    3. Раунд: предложение (PROPOSAL) всем, голосование (VOTE). Агент согласен, если оценка предложенного
       варианта не ниже его порога -c_i. Согласие достигнуто, если согласны агенты с долей веса не меньше
       кворума. Иначе каждый несогласный уступает: c_i растёт на шаг (не выше предела).
    4. После заданного числа раундов без согласия решает арбитр (ARBITRATION): вариант с наибольшей
       наименьшей оценкой (минимизация максимального разочарования, критерий Роулза).
    Каждый раунд занимает один такт модельного времени; арбитраж — ещё один.
    """
    opts = [o for o in k.options if o not in exclude]
    n = len(AGENTS)
    if not opts:
        return "defer", "all_blocked", {"rounds": 0, "time": 0, "kind": "arbitrated"}
    k.ctl("CALL_FOR_BALLOT", n)
    k.ctl("BALLOT", n)
    u = {a: {o: getattr(agents[a], "ballot", agents[a].stance)(o) for o in opts} for a in AGENTS}
    if guard is not None:                                 # защита «ballot»: бюллетень сверяется с позицией агента
        for a in AGENTS:
            for o in opts:
                pub = k.pub_stance.get((a, o))
                own = agents[a].stance(o)                 # допущение: диверсант подменил бюллетень, но не оценку
                ref = own if pub is None else pub         # публичная позиция, а если её нет — внутренняя оценка
                if abs(u[a][o] - ref) > guard.ballot_tol:
                    k.guard_flag(a, "ballot", "inconsistent_ballot", option=o)
                    u[a][o] = own                         # честный бюллетень агента = его текущая оценка (не устаревшая позиция)
                if u[a][o] < guard.ballot_floor:
                    k.guard_flag(None, "ballot", "floor_clamped", ballot_of=a, option=o)    # без страйка: честный тоже может так оценить
                    u[a][o] = guard.ballot_floor
    w = {a: ego.weight(a, k) for a in AGENTS}
    tot = sum(w.values())
    rho = {a: w[a] / tot for a in AGENTS}

    def nash(o):
        return sum(rho[a] * math.log(u[a][o] + 1.0 + 1e-3) for a in AGENTS)

    proposal = max(opts, key=nash)
    c = {a: 0.0 for a in AGENTS}
    rounds = 0
    for _ in range(p.nego_rounds):
        rounds += 1
        k.ctl("PROPOSAL", n)
        k.ctl("VOTE", n)
        accept = {a: u[a][proposal] >= -c[a] - 1e-12 for a in AGENTS}
        if sum(rho[a] for a in AGENTS if accept[a]) >= p.nego_quorum:
            k.log("negotiation", result="agreement", option=proposal, rounds=rounds,
                  accept=[a for a in AGENTS if accept[a]])
            return proposal, "negotiated", {"rounds": rounds, "time": rounds, "kind": "negotiated"}
        for a in AGENTS:
            if not accept[a]:
                c[a] = min(p.nego_cmax, c[a] + p.step(profile_key, a))
    k.ctl("ARBITRATION", n)
    low = (lambda o: sorted(u[a][o] for a in AGENTS)[1]) if robust_min else (lambda o: min(u[a][o] for a in AGENTS))   # защита «arbmin»
    arb = max(opts, key=lambda o: (low(o), nash(o)))
    k.log("negotiation", result="arbitration", option=arb, rounds=rounds, proposal=proposal)
    return arb, "arbitrated", {"rounds": rounds, "time": rounds + 1, "kind": "arbitrated"}
