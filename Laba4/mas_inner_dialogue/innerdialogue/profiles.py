"""Экспериментальные профили (спецификация параметров).

Это инженерные конфигурации модели. Они не являются медицинскими типами людей
или диагностическими категориями, а значения параметров — не клиническими нормами.
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace

AGENTS = ("critic", "guardian", "explorer", "rationalizer", "memory")


def _ones():
    return {a: 1.0 for a in AGENTS}


@dataclass
class Profile:
    key: str
    title: str
    description: str
    # --- общие параметры ядра и арбитра
    budget: float = 3.0            # единиц внимания на такт
    max_ticks: int = 14
    min_ticks: int = 3             # арбитр не решает, пока не закончена ориентация
    bid_ttl: int = 3               # сколько тактов заявка ждёт внимания
    active_ttl: int = 4            # сколько тактов позиция остаётся действующей
    pos_thr: float = 0.2
    neg_thr: float = 0.2
    theta: float = 0.12            # порог чистой поддержки для решения
    delta: float = 0.05            # отрыв от второго варианта
    critic_veto: bool = True
    veto_thr: float = 0.6
    w0: dict = field(default_factory=_ones)                 # исходные веса влияния
    influence_gain: dict = field(default_factory=dict)      # зависимость веса от возбуждения
    phase_gain: dict = field(default_factory=dict)          # зависимость веса от фазы
    habituation: float = 0.8       # скидка арбитра на повторы
    respect_assess: float = 0.8    # насколько арбитр учитывает оценку обоснованности
    ego_ack: bool = True
    ack_after: int = 2
    ack_effect: dict = field(default_factory=dict)          # как признание снижает настойчивость
    ack_default: float = 0.6
    # --- параметры агентов
    critic_gain: float = 1.0       # усиление оценки риска Критиком
    critic_info_trust: float = 0.6
    persist: dict = field(default_factory=dict)             # рост настойчивости за такт без ответа
    repost_urgency: float = 1.5
    urgency_cap: float = 3.0
    memory_context: float = 0.7    # степень контекстуализации (0..1)
    memory_threat: float = 0.5     # исходная сохранённая угроза
    memory_reads_assess: bool = True
    model_lr: dict = field(default_factory=dict)            # скорость обновления моделей других
    model_decay: float = 0.1
    redundancy_thr: float = 0.7
    arousal_gain: float = 0.15
    arousal_decay: float = 0.3
    pause_thr_guardian: float = 0.5
    pause_thr_ego: float = 0.35
    info_quota: int = 2
    check_quota: int = 1


def _base(**kw):
    return Profile(
        key=kw.pop("key"), title=kw.pop("title"), description=kw.pop("description"), **kw)


PROFILES = {
    "baseline": _base(
        key="baseline", title="Базовый",
        description="Согласованные и достаточно точные представления; умеренные веса."),
    "ruminative": _base(
        key="ruminative", title="Повторяющегося мышления",
        description="Выше вес и настойчивость Критика, слабее скидка на повторы, "
                    "признание почти не гасит настойчивость.",
        w0={"critic": 1.8, "guardian": 1.0, "explorer": 1.0, "rationalizer": 1.0, "memory": 1.0},
        critic_gain=1.4, critic_info_trust=0.2, habituation=0.1,
        persist={"critic": 0.4}, ack_effect={"critic": 0.15}, respect_assess=0.3),
    "weak_context": _base(
        key="weak_context", title="Слабой контекстуализации памяти",
        description="Агент памяти слабо учитывает текущий контекст и внешние данные, "
                    "хранит высокую угрозу и не читает оценки обоснованности.",
        memory_context=0.1, memory_threat=0.9, memory_reads_assess=False,
        persist={"memory": 0.25}, ack_effect={"memory": 0.3}),
    "unstable": _base(
        key="unstable", title="Нестабильности влияния",
        description="Веса влияния зависят от возбуждения системы и фазы взаимодействия.",
        arousal_gain=0.35,
        influence_gain={"critic": 1.0, "memory": 0.8, "guardian": 0.5, "explorer": -0.4},
        phase_gain={"ORIENT": {"explorer": 0.5},
                    "DISPUTE": {"critic": 0.5, "memory": 0.3},
                    "RESOLVE": {"rationalizer": 0.5, "explorer": 0.3}}),
}


def get_profile(key: str, **override) -> Profile:
    return replace(PROFILES[key], **override) if override else PROFILES[key]
