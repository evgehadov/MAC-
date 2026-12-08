"""Диагностика: как часто контрактная сеть выбирает не ту заявку, которую выбрала бы диспетчеризация.
Зёрна 1..100, B = 3,0, все профили и сценарии. Запуск: python experiments/diag_cnp.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from innerdialogue.engine import run_episode
from innerdialogue.profiles import PROFILES, get_profile
from innerdialogue.world import SCENARIOS

tot = diff = 0
print("профиль        раундов   выбор отличается")
for pk in PROFILES:
    t = d = 0
    for sc in SCENARIOS:
        for seed in range(1, 101):
            r = run_episode(get_profile(pk), SCENARIOS[sc], seed, mechanism="cnp")
            for e in r["kernel"].events:
                if e["kind"] == "allocate":
                    for rd in e["rounds"]:
                        t += 1
                        d += rd[0] != rd[6]
    print(f"{pk:<14}{t:>8}{d:>10}  ({100 * d / t:.1f}%)")
    tot += t; diff += d
print(f"{'всего':<14}{tot:>8}{diff:>10}  ({100 * diff / tot:.1f}%)")
