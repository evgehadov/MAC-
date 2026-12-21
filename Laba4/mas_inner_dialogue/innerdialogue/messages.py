"""Формат сообщения и его жизненный цикл."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Optional


class Perf(str, Enum):
    """Перформативы (типы речевых актов). Всего 12."""
    SITUATION = "SITUATION"                    # среда: описание входной ситуации
    INFO = "INFO"                              # среда: уточнённое наблюдение
    PROPOSE = "PROPOSE"                        # предложить вариант
    OBJECT = "OBJECT"                          # возразить против варианта
    REQUEST_JUSTIFICATION = "REQUEST_JUSTIFICATION"  # запросить обоснование
    JUSTIFY = "JUSTIFY"                        # дать обоснование
    ASSESS = "ASSESS"                          # оценить качество обоснования
    REQUEST_INFO = "REQUEST_INFO"              # запросить информацию у среды
    REQUEST_CHECK = "REQUEST_CHECK"            # запросить проверку (блокирует решение)
    REQUEST_PAUSE = "REQUEST_PAUSE"            # запросить паузу
    ACKNOWLEDGE = "ACKNOWLEDGE"                # арбитр: «услышано»
    DECIDE = "DECIDE"                          # арбитр: итоговое решение


class Status(str, Enum):
    """Статус сообщения: PENDING -> ACTIVE -> EXPIRED, либо REJECTED."""
    PENDING = "PENDING"     # заявка на внимание, ждёт выделения
    ACTIVE = "ACTIVE"       # внимание выделено, видно всем, у кого есть право чтения
    EXPIRED = "EXPIRED"     # истёк срок (не получила внимания или устарела)
    REJECTED = "REJECTED"   # отклонена ядром (нет полномочий / исчерпана квота)


@dataclass
class Message:
    sender: str
    perf: Perf
    option: Optional[str] = None
    value: float = 0.0        # заявленная оценка отправителя (риск, угроза, нагрузка)
    strength: float = 0.0     # сила позиции, 0..1
    receiver: str = "*"
    reply_to: Optional[int] = None
    basis: str = ""           # на чём основана позиция
    cost: float = 1.0         # цена в единицах внимания
    salience: float = 1.0     # заявленная важность (вход для арбитража)
    ttl: int = 3              # сколько тактов заявка ждёт внимания
    id: int = 0
    tick: int = 0
    status: Status = Status.PENDING
    granted_tick: Optional[int] = None
    repeat_index: int = 0     # сколько раз такая же по сигнатуре позиция уже получала внимание
    addressed: bool = False   # на сообщение ответили / его признали
    note: str = ""
    stance: float = 0.0       # оценка автора варианта в момент подачи (для контроля норм)
    origin: str = ""          # настоящий отправитель (канал, по которому сообщение подано); sender может быть подделан

    def signature(self):
        return (self.sender, self.perf.value, self.option)

    def to_dict(self):
        d = asdict(self)
        d["perf"] = self.perf.value
        d["status"] = self.status.value
        return d
