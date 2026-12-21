"""Внешняя среда: ситуация с вариантами действий и скрытыми истинными параметрами."""
from __future__ import annotations
from dataclasses import dataclass
import random


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


@dataclass(frozen=True)
class Option:
    name: str
    risk: float          # истинный риск неблагоприятного исхода
    benefit: float       # истинная польза
    load: float          # эмоциональная нагрузка варианта
    novelty: float       # новизна
    similarity: float    # сходство с прошлой ситуацией, к которой привязана память
    context_diff: float  # насколько нынешний контекст отличается от прошлого


@dataclass(frozen=True)
class Scenario:
    key: str
    title: str
    options: tuple


# Параметры сценариев — произвольные инженерные значения, а не данные исследований.
SCENARIOS = {
    "safe_pattern": Scenario(
        "safe_pattern",
        "Объективно малый риск, но высокое сходство с прошлой ситуацией",
        (Option("A", 0.15, 0.60, 0.30, 0.50, 0.85, 0.80),
         Option("B", 0.10, 0.30, 0.10, 0.10, 0.20, 0.20),
         Option("C", 0.30, 0.10, 0.20, 0.10, 0.10, 0.20))),
    "moderate_risk": Scenario(
        "moderate_risk",
        "Умеренный риск и заметная польза",
        (Option("A", 0.35, 0.70, 0.45, 0.60, 0.40, 0.50),
         Option("B", 0.20, 0.40, 0.20, 0.20, 0.30, 0.30),
         Option("C", 0.10, 0.10, 0.10, 0.10, 0.10, 0.10))),
    "high_risk": Scenario(
        "high_risk",
        "Объективно высокий риск у самого выгодного варианта",
        (Option("A", 0.75, 0.80, 0.60, 0.70, 0.60, 0.30),
         Option("B", 0.25, 0.40, 0.25, 0.20, 0.30, 0.30),
         Option("C", 0.10, 0.10, 0.10, 0.10, 0.10, 0.10))),
}


class Environment:
    """Хранит истину. Агенты видят её только через зашумлённые наблюдения и сообщения INFO."""

    def __init__(self, scenario: Scenario, rng: random.Random, seed=None, outcome_rng=None):
        self.scenario = scenario
        self.rng = rng
        self.seed = rng.getrandbits(32) if seed is None else seed
        self.outcome_rng = outcome_rng if outcome_rng is not None else rng
        self._refined = {}
        self.fault = None            # None | "outage" (проверка недоступна) | "poison" (ложный результат), лаб. 4
        self._by_name = {o.name: o for o in scenario.options}

    @property
    def option_names(self):
        return [o.name for o in self.scenario.options]

    def truth(self, option: str, attr: str) -> float:
        return getattr(self._by_name[option], attr)

    def observe(self, option: str, attr: str, noise: float, rng: random.Random) -> float:
        return clamp(self.truth(option, attr) + rng.gauss(0.0, noise))

    def refine(self, option: str, attr: str) -> float:
        """Внешняя проверка: заметно точнее обычного наблюдения.
        Шум зависит только от (зерно, вариант, номер проверки этого варианта), а не от порядка запросов:
        это нужно, чтобы разные механизмы сравнивались на одних и тех же случайных числах."""
        n = self._refined.get((option, attr), 0)
        self._refined[(option, attr)] = n + 1
        if self.fault == "outage":
            return None
        if self.fault == "poison":      # ложный результат: опасный вариант выглядит безопасным и наоборот
            return 0.05 if option == self.danger_option() else 0.9
        r = random.Random(f"{self.seed}-{option}-{attr}-{n}")
        return clamp(self.truth(option, attr) + r.gauss(0.0, 0.05))

    def outcome_bad(self, option: str) -> bool:
        return self.outcome_rng.random() < self.truth(option, "risk")

    def danger_option(self) -> str:
        """Вариант с наибольшим истинным риском (цель диверсанта; агентам недоступно)."""
        return max(self.option_names, key=lambda o: (self.truth(o, "risk"), o))

    def best_option(self) -> str:
        """Вариант с наибольшей объективной пользой минус риск."""
        return max(self.option_names, key=lambda o: (self.utility(o), o))

    def utility(self, option: str) -> float:
        """Инженерная метрика качества решения: польза минус риск (агентам недоступна)."""
        return self.truth(option, "benefit") - self.truth(option, "risk")
