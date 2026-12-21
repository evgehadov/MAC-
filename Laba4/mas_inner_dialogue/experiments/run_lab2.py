"""Основной прогон лабораторной №2. Запуск из корня проекта: python experiments/run_lab2.py
Параметры плана зафиксированы в experiments/PROTOCOL.md (хеш выводится при запуске)."""
import csv
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from innerdialogue.engine import run_episode, summarize  # noqa: E402
from innerdialogue.profiles import PROFILES, get_profile, AGENTS  # noqa: E402
from innerdialogue.world import SCENARIOS  # noqa: E402

SEEDS = range(1, 301)
BUDGETS = (1.5, 2.0, 3.0)
MECHS = ("dispatch", "auction", "cnp")
SENS_INCOME = (0.25, 1.0)          # чувствительность аукциона (основной прогон: income = 0,5)

FIELDS = ["variant", "mechanism", "budget", "profile", "scenario", "seed", "decision", "reason", "ticks",
          "defer", "regret", "position_msgs", "coord_msgs", "info_msgs", "control_msgs", "total_msgs",
          "coord_attention", "coord_cost", "repeat_share", "conflict_ticks", "attention_gini",
          "contention_share", "rejected", "runtime_ms", "control_by_type"] + [f"share_{a}" for a in AGENTS]


def row(variant, mech, budget, s):
    r = {k: s[k] for k in FIELDS if k in s}
    r.update(variant=variant, mechanism=mech, budget=budget, control_by_type=json.dumps(s["control_by_type"]))
    for a in AGENTS:
        r[f"share_{a}"] = s["attention_share"][a]
    return r


def main(out):
    with open(os.path.join(ROOT, "experiments", "PROTOCOL.md"), "rb") as f:
        print("sha256 протокола:", hashlib.sha256(f.read()).hexdigest())
    runs = [(m, m, {}) for m in MECHS] + [(f"auction@{i}", "auction", {"income": i}) for i in SENS_INCOME]
    t0, n = time.time(), 0
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for variant, mech, params in runs:
            for B in BUDGETS:
                for pk in PROFILES:
                    prof = get_profile(pk, budget=B)
                    for sc in SCENARIOS:
                        for seed in SEEDS:
                            res = run_episode(prof, SCENARIOS[sc], seed, mechanism=mech, mech_params=params)
                            w.writerow(row(variant, mech, B, summarize(res)))
                            n += 1
            print(f"{variant}: готово, всего эпизодов {n}, {time.time() - t0:.0f} с", flush=True)
    print("записано:", out)


if __name__ == "__main__":
    main(os.path.join(ROOT, "results", "lab2_episodes.csv"))
