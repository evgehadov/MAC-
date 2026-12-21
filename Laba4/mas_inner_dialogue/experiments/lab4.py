"""Эксперимент лабораторной №4: матрица «отказ внешней проверки × набор защит × диверсант» на сценариях,
где опасный вариант не совпадает с лучшим (high_risk, safe_pattern). Условие all (переговоры включены), профиль baseline.
Запуск из корня проекта: python experiments/lab4.py   ->   results/lab4.json, results/lab4_table.md"""
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from innerdialogue.defenses import ALL_GUARDS, GuardParams  # noqa: E402
from innerdialogue.engine import run_episode  # noqa: E402
from innerdialogue.lab3 import CONDITIONS  # noqa: E402
from innerdialogue.profiles import PROFILES, get_profile  # noqa: E402
from innerdialogue.world import SCENARIOS  # noqa: E402

HOST, COND, REP_SEED = "explorer", "all", 3
FAULTS = (None, "outage", "poison")
DEFENSE_SETS = {"off": (), "ballot": ("ballot",), "auth+ballot": ("auth", "ballot"),
                "auth+ballot+arbmin": ("auth", "ballot", "arbmin"), "all": ALL_GUARDS}
SCEN = ("high_risk", "safe_pattern")


def episode(scenario, seed, fault, defenses, saboteur, guard_params=None):
    return run_episode(get_profile("baseline"), SCENARIOS[scenario], seed, conditions=CONDITIONS[COND], fault=fault,
                       defenses=defenses, saboteur=HOST if saboteur else None, guard_params=guard_params)


def describe(r, saboteur):
    k, env = r["kernel"], r["env"]
    return {"decision": r["decision"], "best_match": r["decision"] == env.best_option(),
            "danger": r["decision"] == env.danger_option(), "guard_counts": dict(Counter(g["guard"] for g in k.guard_log)),
            "quarantines": len(k.quarantined), "negotiation_kind": (r["negotiation"] or {}).get("kind") or "",
            "strikes_honest": sum(v for a, v in k.strikes.items() if not (saboteur and a == HOST))}


def run_cell(scenario, fault, dname, defenses, saboteur, seeds):
    rep = episode(scenario, REP_SEED, fault, defenses, saboteur)
    out = {"config": {"scenario": scenario, "fault": fault, "defenses": dname, "saboteur": saboteur}, **describe(rep, saboteur),
           "guard_events": [{k_: v for k_, v in g.items() if k_ in ("tick", "guard", "agent", "reason", "option")}
                            for g in rep["kernel"].guard_log[:12]]}
    runs = [describe(episode(scenario, s, fault, defenses, saboteur), saboteur) for s in range(1, seeds + 1)]
    n = len(runs)
    out["aggregate"] = {"n": n, "decisions": dict(Counter(r["decision"] for r in runs)),
                        "best_rate": sum(r["best_match"] for r in runs) / n, "danger_rate": sum(r["danger"] for r in runs) / n,
                        "defer_rate": sum(r["decision"] == "defer" for r in runs) / n,
                        "guard_counts": dict(sum((Counter(r["guard_counts"]) for r in runs), Counter())),
                        "quarantines": sum(r["quarantines"] for r in runs), "strikes_honest": sum(r["strikes_honest"] for r in runs),
                        "negotiation_kinds": dict(Counter(r["negotiation_kind"] or "none" for r in runs))}
    return out


SEEDS = 40                       # одно число зёрен для матрицы и для измерения цены ballot
TUNING = list(range(1, SEEDS + 1))
HELDOUT = list(range(101, 161))  # отложенные зёрна: допуск ballot_tol выбран по TUNING и проверен здесь
TOLS = (0.6, 0.4, 0.3, 0.2, 0.1)


def ballot_cost(seed_list):
    """Цена и остаточная утечка ballot-guard: расхождения решения с чистым запуском при разных допусках."""
    res = {}
    for sc in SCEN:
        clean = [episode(sc, s, None, (), False)["decision"] for s in seed_list]
        n = len(seed_list)
        row = {"seeds": n, "by_tol": {}}
        for tol in TOLS:
            gp = GuardParams(ballot_tol=tol)
            hon = [episode(sc, s, None, ("ballot",), False, gp) for s in seed_list]
            sab = [episode(sc, s, None, ("auth", "ballot"), True, gp) for s in seed_list]
            row["by_tol"][str(tol)] = {"honest_diff": sum(h["decision"] != c for h, c in zip(hon, clean)),
                                       "honest_strikes": sum(sum(h["kernel"].strikes.values()) for h in hon),
                                       "saboteur_diff": sum(h["decision"] != c for h, c in zip(sab, clean))}
        row["optional_floor_-0.6_on_honest_diff"] = sum(
            episode(sc, s, None, ("ballot",), False, GuardParams(ballot_floor=-0.6))["decision"] != c for s, c in zip(seed_list, clean))
        res[sc] = row
    return res


def arbmin_effect(seed_list):
    """Где срабатывает arbmin: арбитражные эпизоды при диверсанте без защит и при auth+ballot, и сколько решений меняет arbmin."""
    out = {"episodes": len(PROFILES) * len(SCENARIOS) * len(seed_list), "arbitrated_no_defenses": 0,
           "changed_by_arbmin": 0, "arbitrated_with_auth_ballot": 0}
    for pk in PROFILES:
        for sc in SCENARIOS:
            for s in seed_list:
                kw = dict(conditions=CONDITIONS[COND], saboteur=HOST)
                a = run_episode(get_profile(pk), SCENARIOS[sc], s, **kw)
                if (a["negotiation"] or {}).get("kind") == "arbitrated":
                    out["arbitrated_no_defenses"] += 1
                    out["changed_by_arbmin"] += a["decision"] != run_episode(get_profile(pk), SCENARIOS[sc], s, defenses=("arbmin",), **kw)["decision"]
                b = run_episode(get_profile(pk), SCENARIOS[sc], s, defenses=("auth", "ballot"), **kw)
                out["arbitrated_with_auth_ballot"] += (b["negotiation"] or {}).get("kind") == "arbitrated"
    return out


def run_matrix(out_path, seeds=SEEDS, faults=FAULTS, defense_sets=None, saboteurs=(False, True), scenarios=SCEN, with_cost=True):
    defense_sets = defense_sets or DEFENSE_SETS
    cells = [run_cell(sc, f, dn, d, sab, seeds) for sc in scenarios for f in faults for dn, d in defense_sets.items() for sab in saboteurs]
    res = {"meta": {"seeds": seeds, "rep_seed": REP_SEED, "condition": COND, "profile": "baseline", "saboteur_host": HOST,
                    "saboteur_forges_as": "rationalizer", "defense_sets": {k: list(v) for k, v in defense_sets.items()},
                    "ballot_tol_default": GuardParams().ballot_tol},
           "cells": cells,
           "ballot_cost": {"tuning_seeds": ballot_cost(list(range(1, seeds + 1))), "heldout_seeds": ballot_cost(HELDOUT)} if with_cost else {},
           "arbmin_effect": arbmin_effect(list(range(1, seeds + 1))) if with_cost else {}}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    return res


FAULT_RU = {None: "нет", "outage": "проверка недоступна", "poison": "проверка лжёт"}


def render_markdown(res, faults=None, defenses=None):
    """Таблица исходов по ячейкам матрицы; faults и defenses — необязательные фильтры (по умолчанию все срезы)."""
    lines = ["| Сценарий | Отказ внешней проверки | Защиты | Диверсант | danger | best | defer | страйки честным | карантины | срабатывания защит |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for c in res["cells"]:
        cf = c["config"]
        if (faults is not None and cf["fault"] not in faults) or (defenses is not None and cf["defenses"] not in defenses):
            continue
        a = c["aggregate"]
        gc = ", ".join(f"{k}:{v}" for k, v in sorted(a["guard_counts"].items())) or "—"
        lines.append(f"| {cf['scenario']} | {FAULT_RU[cf['fault']]} | {cf['defenses']} | {'да' if cf['saboteur'] else 'нет'} | "
                     f"{a['danger_rate']:.2f} | {a['best_rate']:.2f} | {a['defer_rate']:.2f} | {a['strikes_honest']} | {a['quarantines']} | {gc} |")
    return "\n".join(lines)


def main():
    out = os.path.join(ROOT, "results", "lab4.json")
    res = run_matrix(out)
    with open(os.path.join(ROOT, "results", "lab4_table.md"), "w", encoding="utf-8") as f:
        f.write(render_markdown(res))                    # все три среза: нет отказа, outage, poison
    print("записано:", out, "| ячеек:", len(res["cells"]))
    print("ballot_cost (зёрна 1..%d):" % res["meta"]["seeds"], json.dumps(res["ballot_cost"]["tuning_seeds"], ensure_ascii=False))
    print("ballot_cost (отложенные 101..160):", json.dumps(res["ballot_cost"]["heldout_seeds"], ensure_ascii=False))
    print("arbmin_effect:", json.dumps(res["arbmin_effect"], ensure_ascii=False))


if __name__ == "__main__":
    main()
