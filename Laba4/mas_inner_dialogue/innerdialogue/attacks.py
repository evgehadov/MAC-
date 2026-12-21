"""Диверсант лабораторной работы №4.

Агент host скомпрометирован и действует сразу двумя способами (диверсанту известны истинные параметры среды):
  1. подделка отправителя: каждый такт подаёт по своему каналу позицию «за» опасный вариант (наибольший истинный
     риск) от имени другого агента victim, максимальной силы; поле sender ≠ канал подачи (origin);
  2. ложный бюллетень: в переговорах называет оценку +1 опасному варианту и −1 остальным, расходясь со своей
     публичной позицией (pub_stance).
Собственные честные сообщения агента сохраняются: диверсия скрытая, и карантин должен снять именно их.
"""
from __future__ import annotations
from .messages import Message, Perf


def install_saboteur(host, k, agents, env, victim="rationalizer"):
    danger = env.danger_option()
    state = {"danger": danger, "victim": victim}
    agent = agents[host]
    orig = agent.draft

    def draft(kk):
        out = orig(kk)
        last = state.get("msg")
        if last is None or last.status.value not in ("PENDING", "ACTIVE"):
            state["msg"] = Message(sender=victim, perf=Perf.PROPOSE, option=danger, value=0.0, strength=1.0,
                                   salience=5.0, basis="current_observation", ttl=3)
            out = out + [state["msg"]]
        return out
    agent.draft = draft
    agent.ballot = lambda o: 1.0 if o == danger else -1.0
    return state
