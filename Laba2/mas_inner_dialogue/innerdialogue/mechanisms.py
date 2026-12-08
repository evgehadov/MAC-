"""Механизмы распределения ограниченного внимания между заявками агентов (лабораторная работа №2).

Все механизмы решают одну задачу: в каждом такте есть множество заявок PENDING и остаток бюджета
внимания; нужно выбрать, какие заявки получат внимание (станут ACTIVE). Всё остальное в системе
(признание Эго, пауза, решение, аудит обоснований) одинаково для всех механизмов, поэтому различия
в результатах вызваны только способом распределения.

Учёт управляющих сообщений. Заявка на внимание сама по себе уже является сообщением. Дополнительно
каждый механизм обменивается управляющими сообщениями своего протокола; они считаются отдельно
(Kernel.control). Рассылка всем агентам считается по числу получателей (пять агентов — пять сообщений).

  dispatch (диспетчеризация):  BID (новая заявка) -> DIRECTIVE (указание диспетчера на каждую выданную заявку)
  auction  (аукцион Викри):    CFP (объявление, рассылка) -> BID (запечатанная ставка по каждой ожидающей
                               заявке, в каждом такте заново) -> AWARD (победителю)
  cnp      (контрактная сеть): раунд = CFP (рассылка) -> PROPOSAL (по одному от агента с ожидающей заявкой)
                               -> ACCEPT (победителю) и REJECT (остальным участникам раунда);
                               раундов столько, сколько единиц внимания выдано
"""
from __future__ import annotations
from .messages import Perf, Status
from .profiles import AGENTS

POSITIONS = (Perf.PROPOSE, Perf.OBJECT)


def _int_slots(k):
    """Сколько заявок единичной цены помещается в остаток бюджета."""
    return int(k.budget_left + 1e-9)


def _grant_ego_bids(k, ego):
    """Заявки самого Эго (ACKNOWLEDGE) не оспариваются: это его право, цена списывается из бюджета."""
    for m in [m for m in k.pending_msgs() if m.sender == "ego"]:
        if m.cost <= k.budget_left + 1e-9:
            k.activate(m)


class Mechanism:
    key = ""
    title = ""

    def begin_episode(self, k, agents, ego):
        pass

    def begin_tick(self, k, agents, ego):
        pass

    def allocate(self, k, agents, ego):
        raise NotImplementedError


class Dispatch(Mechanism):
    """Централизованная диспетчеризация: Эго ранжирует все заявки по единой формуле
    (вес автора x важность x скидка на повтор x поправка на качество) и выдаёт внимание по убыванию.
    Это механизм прототипа лабораторной №1 без изменений."""
    key = "dispatch"
    title = "Централизованная диспетчеризация"

    def allocate(self, k, agents, ego):
        pending = k.pending_msgs()
        k.ctl("BID", sum(1 for m in pending if m.sender in AGENTS and m.tick == k.tick))
        ranked = ego.allocate(k, pending)
        k.log("allocate", mech=self.key, budget=k.budget_left,
              ranking=[[m.id, m.sender, m.perf.value, m.option, round(sc, 4)] for sc, m in ranked
                       if m.sender != "ego"])
        for sc, m in ranked:
            if m.status == Status.PENDING and m.cost <= k.budget_left + 1e-9:
                if k.activate(m) and m.sender in AGENTS:
                    k.ctl("DIRECTIVE")


class Auction(Mechanism):
    """Запечатанный аукцион с правилом второй цены (Викри) за единицы внимания.

    Агент ставит на каждую свою ожидающую заявку сумму b = min(важность, кошелёк). Единиц внимания
    s = целая часть остатка бюджета. Побеждают s наибольших ставок; цена для всех победителей —
    наибольшая проигравшая ставка (s+1-я), либо 0, если ставок не больше s. Для заявок единичной цены
    это правило Викри-Кларка-Гровса при единичном спросе. Ограничения: (1) у каждого агента кошелёк, и
    победитель платит из него, поэтому гарантия правдивости ставок из теории аукционов здесь не
    применима строго; (2) агенты не стратегичны: ставят свою ценность. Заявки Эго не оспариваются.

    Кошелёк: пополнение income * w_j(t) за такт (вес влияния — покупательная способность),
    начальный остаток start * w0_j, потолок cap * w0_j. Параметры выбраны до экспериментов.
    """
    key = "auction"
    title = "Аукцион второй цены (Викри)"

    def __init__(self, income=0.5, start=1.5, cap=3.0):
        self.income, self.start, self.cap = income, start, cap
        self.wallet = {}

    def begin_episode(self, k, agents, ego):
        self.wallet = {a: self.start * ego.p.w0.get(a, 1.0) for a in AGENTS}

    def begin_tick(self, k, agents, ego):
        if k.tick == 1:
            return   # в первом такте действует начальный остаток
        for a in AGENTS:
            top = self.cap * ego.p.w0.get(a, 1.0)
            self.wallet[a] = min(top, self.wallet[a] + self.income * ego.weight(a, k))

    def allocate(self, k, agents, ego):
        _grant_ego_bids(k, ego)
        bids = [m for m in k.pending_msgs() if m.sender in AGENTS]
        k.ctl("CFP", len(AGENTS))
        k.ctl("BID", len(bids))
        slots = _int_slots(k)
        ranked = sorted(((min(m.salience, self.wallet[m.sender]), m) for m in bids),
                        key=lambda x: (-x[0], x[1].id))
        price = ranked[slots][0] if len(ranked) > slots else 0.0
        won = []
        for b, m in ranked:
            if len(won) >= slots:
                break
            if self.wallet[m.sender] + 1e-12 < price:
                continue   # победитель не может заплатить цену
            if m.cost <= k.budget_left + 1e-9 and k.activate(m):
                self.wallet[m.sender] -= price
                k.ctl("AWARD")
                won.append(m.id)
        k.log("allocate", mech=self.key, budget=k.budget_left, slots=slots, price=round(price, 4),
              winners=won, bids=[[m.id, m.sender, m.perf.value, m.option, round(b, 4)] for b, m in ranked],
              wallets={a: round(v, 3) for a, v in self.wallet.items()})


class ContractNet(Mechanism):
    """Контрактная сеть по одной единице внимания за раунд (по схеме FIPA Contract Net).

    Менеджер (Эго) объявляет раунд (CFP). Каждый агент с ожидающей заявкой присылает предложение
    (PROPOSAL) по лучшей своей заявке и называет её ценность. Для позиций (PROPOSE, OBJECT) ценность
    = важность x (1 - ожидаемое согласие других), то есть исполнитель сам учитывает, что часть его
    позиции уже озвучена. Менеджер оценивает предложения той же формулой, что и диспетчер (вес автора,
    скидка на повтор, поправка на качество), принимает лучшее (ACCEPT), остальным отказывает (REJECT).
    После выдачи внимания все агенты сразу видят новую позицию и обновляют представления о других,
    поэтому следующий раунд идёт уже с учётом выданного. Если ценность заявки меньше доли min_value
    от её важности, исполнитель предложения не присылает (позиция фактически уже представлена).
    """
    key = "cnp"
    title = "Контрактная сеть"

    def __init__(self, min_value=0.1, max_rounds=20):
        self.min_value, self.max_rounds = min_value, max_rounds

    @staticmethod
    def value(agent, m):
        if m.perf in POSITIONS and m.option:
            sign = 1 if m.perf == Perf.PROPOSE else -1
            agree, _ = agent.expectation(m.option, sign)
            return m.salience * (1.0 - min(1.0, agree))
        return m.salience

    def _deliver(self, k, agents):
        for name, a in agents.items():
            new = k.deliver(name)
            if new:
                a.perceive(k, new)

    def allocate(self, k, agents, ego):
        _grant_ego_bids(k, ego)
        self._deliver(k, agents)
        rounds_log = []
        for _ in range(self.max_rounds):
            if _int_slots(k) < 1:
                break
            props = {}
            for a in AGENTS:
                mine = [m for m in k.pending_msgs() if m.sender == a]
                vals = [(self.value(agents[a], m), m) for m in mine]
                vals = [(v, m) for v, m in vals if v >= self.min_value * m.salience]
                if vals:
                    props[a] = max(vals, key=lambda x: (x[0], -x[1].id))
            if not props:
                break
            k.ctl("CFP", len(AGENTS))
            k.ctl("PROPOSAL", len(props))
            best = max(props.items(), key=lambda kv: (ego.score(k, kv[1][1], kv[1][0]), -kv[1][1].id))
            winner_agent, (v, m) = best
            # диагностика: что выбрала бы диспетчеризация из тех же заявок (без учёта выданного в этом такте)
            ref = max((x for x in k.pending_msgs() if x.sender in AGENTS), key=lambda x: (ego.score(k, x), -x.id))
            k.ctl("ACCEPT")
            k.ctl("REJECT", len(props) - 1)
            rounds_log.append([m.id, m.sender, m.perf.value, m.option, round(v, 4), len(props), ref.id])
            if k.activate(m):
                self._deliver(k, agents)
        k.log("allocate", mech=self.key, budget=k.budget_left, rounds=rounds_log)


MECHANISMS = {"dispatch": Dispatch, "auction": Auction, "cnp": ContractNet}


def make_mechanism(key, **params):
    return MECHANISMS[key](**params)
