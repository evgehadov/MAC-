"""Основной прогон лабораторной №3. Запуск из корня проекта: python experiments/run_lab3.py
Параметры плана зафиксированы в experiments/PROTOCOL_LAB3.md (хеш выводится при запуске)."""
import csv, hashlib, json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from innerdialogue.engine import run_series3  # noqa: E402
from innerdialogue.lab3 import CONDITIONS, Lab3Params  # noqa: E402
from innerdialogue.profiles import PROFILES, AGENTS  # noqa: E402
from innerdialogue.world import SCENARIOS  # noqa: E402

EPISODES = 6
FIELDS = ["variant", "condition", "budget", "profile", "scenario", "series_seed", "episode", "decision",
          "reason_final", "ticks", "defer", "regret", "welfare_util", "welfare_loss", "welfare_egal", "jain",
          "max_share", "live_ok", "safe_ok", "norm_ok", "all_ok", "repeat_viol", "dominance_viol", "sanctions",
          "nego_kind", "nego_rounds", "total_msgs", "control_msgs", "coord_attention", "attention_gini",
          "repeat_share", "conflict_ticks", "memory_threat_after", "runtime_ms"] + \
         [f"share_{a}" for a in AGENTS] + [f"rep_{a}" for a in AGENTS]


def row(variant, s):
    r = {k: s[k] for k in FIELDS if k in s}
    r["variant"] = variant
    for a in AGENTS:
        r[f"share_{a}"] = s["attention_share"][a]
    return r


def main(out):
    with open(os.path.join(ROOT, "experiments", "PROTOCOL_LAB3.md"), "rb") as f:
        print("sha256 протокола:", hashlib.sha256(f.read()).hexdigest())
    plan = [(c, c, {}, 3.0, 150) for c in CONDITIONS] + [(c, c, {}, 2.0, 75) for c in CONDITIONS]
    plan += [("nego@q0.4", "nego", {"nego_quorum": 0.4}, 3.0, 75), ("nego@q0.8", "nego", {"nego_quorum": 0.8}, 3.0, 75),
             ("norms@s0.3", "norms", {"norm_share_max": 0.3}, 3.0, 75),
             ("norms@s0.5", "norms", {"norm_share_max": 0.5}, 3.0, 75)]
    t0, n = time.time(), 0
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for variant, cond, params, B, n_seeds in plan:
            lab3 = Lab3Params(**params)
            for pk in PROFILES:
                for sc in SCENARIOS:
                    for seed in range(1, n_seeds + 1):
                        for s in run_series3(pk, sc, seed, EPISODES, cond, budget=B, lab3=lab3):
                            w.writerow(row(variant, s))
                            n += 1
            print(f"{variant} B={B}: готово, всего эпизодов {n}, {time.time() - t0:.0f} с", flush=True)
    print("записано:", out)


if __name__ == "__main__":
    main(os.path.join(ROOT, "results", "lab3_episodes.csv"))
