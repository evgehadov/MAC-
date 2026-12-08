"""Запуск: python -m innerdialogue run|compare|series|demo ..."""
import argparse
import json
from .engine import run_episode, summarize, write_trace, run_series
from .profiles import PROFILES, get_profile
from .world import SCENARIOS
from .mechanisms import MECHANISMS


def cmd_run(a):
    res = run_episode(get_profile(a.profile, budget=a.budget), SCENARIOS[a.scenario], a.seed, mechanism=a.mechanism)
    k = res["kernel"]
    if a.verbose:
        for m in k.msgs.values():
            if m.status.value in ("ACTIVE", "EXPIRED") and m.granted_tick is not None:
                print(f"t={m.granted_tick:>2} #{m.id:<3} {m.sender:<12} {m.perf.value:<22} "
                      f"opt={m.option or '-':<2} str={m.strength:.2f} rep={m.repeat_index} "
                      f"{'(признано)' if m.addressed else ''}")
    s = summarize(res)
    print(json.dumps(s, ensure_ascii=False, indent=2))
    if a.trace:
        write_trace(res, a.trace)
        print("трасса:", a.trace)


def cmd_compare(a):
    print("Выход прототипа, не результаты исследования. seeds =", a.seeds, "budget =", a.budget)
    hdr = (f"{'сценарий':<14}{'профиль':<13}{'механизм':<10}{'решение':<9}{'такты':>6}{'всего':>7}"
           f"{'управл.':>8}{'повторы':>8}{'потери':>8}")
    print(hdr)
    for sc in SCENARIOS:
        for pk in PROFILES:
            for mk in MECHANISMS:
                rows = [summarize(run_episode(get_profile(pk, budget=a.budget), SCENARIOS[sc], s, mechanism=mk))
                        for s in range(1, a.seeds + 1)]
                n = len(rows)
                dec = ",".join(sorted({r["decision"] for r in rows}))
                print(f"{sc:<14}{pk:<13}{mk:<10}{dec:<9}{sum(r['ticks'] for r in rows)/n:>6.1f}"
                      f"{sum(r['total_msgs'] for r in rows)/n:>7.1f}{sum(r['control_msgs'] for r in rows)/n:>8.1f}"
                      f"{sum(r['repeat_share'] for r in rows)/n:>8.2f}{sum(r['regret'] for r in rows)/n:>8.3f}")


def cmd_series(a):
    for r, s in run_series(a.profile, a.scenario, a.episodes, a.seed, mechanism=a.mechanism):
        print(f"эпизод {s['episode']}: решение={s['decision']} ({s['reason']}), такты={s['ticks']}, "
              f"исход_плохой={s['outcome_bad']}, угроза_памяти_после={s['memory_threat_after']}")


def main():
    p = argparse.ArgumentParser(prog="innerdialogue")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--profile", default="baseline", choices=list(PROFILES))
    r.add_argument("--scenario", default="safe_pattern", choices=list(SCENARIOS))
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--mechanism", default="dispatch", choices=list(MECHANISMS))
    r.add_argument("--budget", type=float, default=3.0)
    r.add_argument("--trace")
    r.add_argument("--verbose", action="store_true")
    r.set_defaults(f=cmd_run)
    c = sub.add_parser("compare")
    c.add_argument("--seeds", type=int, default=10)
    c.add_argument("--budget", type=float, default=3.0)
    c.set_defaults(f=cmd_compare)
    s = sub.add_parser("series")
    s.add_argument("--profile", default="baseline", choices=list(PROFILES))
    s.add_argument("--scenario", default="safe_pattern", choices=list(SCENARIOS))
    s.add_argument("--episodes", type=int, default=5)
    s.add_argument("--mechanism", default="dispatch", choices=list(MECHANISMS))
    s.add_argument("--seed", type=int, default=1)
    s.set_defaults(f=cmd_series)
    d = sub.add_parser("demo")
    d.add_argument("--profile", default="ruminative", choices=list(PROFILES))
    d.add_argument("--scenario", default="moderate_risk", choices=list(SCENARIOS))
    d.add_argument("--seed", type=int, default=1)
    d.add_argument("--budget", type=float, default=3.0)
    d.add_argument("--out", default="demo.html")
    d.set_defaults(f=lambda a: print("записано:", __import__("innerdialogue.demo", fromlist=["build"]).build(
        a.profile, a.scenario, a.seed, a.budget, a.out)))
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
