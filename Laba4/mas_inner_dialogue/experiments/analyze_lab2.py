"""Анализ результатов лабораторной №2 строго по experiments/PROTOCOL.md.
Запуск: python experiments/analyze_lab2.py  (читает results/lab2_episodes.csv)"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
RNG = np.random.default_rng(20261129)
N_BOOT = 5000
ALPHA = 0.05
METRICS = ["ticks", "total_msgs", "control_msgs", "coord_attention", "coord_cost", "regret", "defer",
           "repeat_share", "conflict_ticks", "attention_gini", "contention_share", "runtime_ms"]
PRIMARY = ["ticks", "total_msgs", "coord_attention", "coord_cost", "regret", "defer"]
CELLS = ["profile", "scenario"]


def cube(df, variant, metric, budget):
    """Массив [ячейка, зерно] значений метрики для варианта и бюджета (ячейки и зёрна упорядочены одинаково)."""
    d = df[(df.variant == variant) & (df.budget == budget)]
    p = d.pivot_table(index=CELLS, columns="seed", values=metric, aggfunc="first").sort_index()
    return p.values, list(p.index)


def boot_ci(X, n_boot=N_BOOT):
    """Среднее по ячейкам (равные веса) и 95% парный бутстреп по зёрнам внутри каждой ячейки."""
    C, S = X.shape
    est = X.mean(axis=1).mean()
    out = np.empty(n_boot)
    ci = np.arange(C)[None, :, None]
    for lo in range(0, n_boot, 500):
        hi = min(n_boot, lo + 500)
        idx = RNG.integers(0, S, size=(hi - lo, C, S))
        out[lo:hi] = X[ci, idx].mean(axis=2).mean(axis=1)
    return est, np.percentile(out, 2.5), np.percentile(out, 97.5)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def cell_test(d, binary):
    """p-значение парного теста для одной ячейки: Вилкоксон (знаковые ранги) или точный Макнемар."""
    if binary:
        b, c = int((d > 0).sum()), int((d < 0).sum())
        return 1.0 if b + c == 0 else stats.binomtest(min(b, c), b + c, 0.5).pvalue
    if np.all(d == 0):
        return 1.0
    return stats.wilcoxon(d, zero_method="wilcox").pvalue


def main():
    df = pd.read_csv(os.path.join(RES, "lab2_episodes.csv"))
    log = []
    P = lambda *a: (print(*a), log.append(" ".join(str(x) for x in a)))
    P("Эпизодов:", len(df), "| зёрен на ячейку:", df.seed.nunique(), "| ячеек:", df.groupby(CELLS).ngroups)

    # ---- 1. средние по механизмам
    rows = []
    for B in sorted(df.budget.unique()):
        for v in ["dispatch", "auction", "cnp"]:
            for m in METRICS:
                X, _ = cube(df, v, m, B)
                est, lo, hi = boot_ci(X)
                rows.append(dict(budget=B, variant=v, metric=m, mean=est, ci_lo=lo, ci_hi=hi))
    means = pd.DataFrame(rows)
    means.to_csv(os.path.join(RES, "table_means.csv"), index=False)

    # ---- 2. парные разности и проверка по ячейкам
    rows, cells = [], []
    for B in sorted(df.budget.unique()):
        for v in ["auction", "cnp", "auction@0.25", "auction@1.0"]:
            for m in METRICS:
                A, idx = cube(df, v, m, B)
                C0, idx0 = cube(df, "dispatch", m, B)
                assert idx == idx0
                D = A - C0
                est, lo, hi = boot_ci(D)
                ctrl = C0.mean(axis=1).mean()
                ps = np.array([cell_test(D[i], m == "defer") for i in range(D.shape[0])])
                adj = holm(ps)
                signif = adj < ALPHA
                dmean = D.mean(axis=1)
                rows.append(dict(budget=B, contrast=f"{v} - dispatch", metric=m, diff=est, ci_lo=lo, ci_hi=hi,
                                 control_mean=ctrl, rel_diff_pct=100 * est / ctrl if ctrl else np.nan,
                                 cells_signif_pos=int((signif & (dmean > 0)).sum()),
                                 cells_signif_neg=int((signif & (dmean < 0)).sum()), cells=D.shape[0]))
                if v in ("auction", "cnp"):
                    for i, (pr, sc) in enumerate(idx):
                        cells.append(dict(budget=B, contrast=f"{v} - dispatch", metric=m, profile=pr, scenario=sc,
                                          diff=dmean[i], p=ps[i], p_holm=adj[i]))
    paired = pd.DataFrame(rows)
    paired.to_csv(os.path.join(RES, "table_paired.csv"), index=False)
    pd.DataFrame(cells).to_csv(os.path.join(RES, "table_cells.csv"), index=False)

    # ---- 3. подтверждающие гипотезы
    P("\n=== H1/H2: порядок dispatch < auction < cnp (парные разности, 95% ДИ)")
    for B in sorted(df.budget.unique()):
        for m in ("control_msgs", "total_msgs"):
            for v in ("auction", "cnp"):
                r = paired[(paired.budget == B) & (paired.metric == m) & (paired.contrast == f"{v} - dispatch")].iloc[0]
                P(f"B={B} {m:13s} {v:7s}-dispatch = {r['diff']:8.2f} [{r['ci_lo']:.2f}; {r['ci_hi']:.2f}]  "
                  f"ячеек с эффектом >0: {r['cells_signif_pos']}/{r['cells']}")
            A, _ = cube(df, "auction", m, B)
            Cn, _ = cube(df, "cnp", m, B)
            est, lo, hi = boot_ci(Cn - A)
            P(f"B={B} {m:13s} cnp-auction     = {est:8.2f} [{lo:.2f}; {hi:.2f}]")

    P("\n=== H3: repeat_share, профиль ruminative, B=3.0, усреднение по трём сценариям")
    d = df[(df.budget == 3.0) & (df.profile == "ruminative")]
    pv = d.pivot_table(index="seed", columns="variant", values="repeat_share", aggfunc="mean")
    pv = d.groupby(["variant", "seed"]).repeat_share.mean().unstack(0)
    diff = (pv["auction"] - pv["dispatch"]).values
    est = diff.mean()
    bs = [RNG.choice(diff, size=len(diff)).mean() for _ in range(N_BOOT)]
    p_h3 = stats.wilcoxon(diff, zero_method="wilcox").pvalue if np.any(diff != 0) else 1.0
    P(f"auction-dispatch = {est:.4f} [{np.percentile(bs, 2.5):.4f}; {np.percentile(bs, 97.5):.4f}], "
      f"Вилкоксон p = {p_h3:.4g}; средние: dispatch {pv['dispatch'].mean():.4f}, auction {pv['auction'].mean():.4f}")

    # ---- 4. поисковые метрики
    P("\n=== Поисковые сравнения (парные разности к диспетчеризации), B = 3.0")
    for m in PRIMARY + ["repeat_share", "conflict_ticks", "attention_gini", "runtime_ms"]:
        for v in ("auction", "cnp"):
            r = paired[(paired.budget == 3.0) & (paired.metric == m) & (paired.contrast == f"{v} - dispatch")].iloc[0]
            P(f"{m:16s} {v:7s} diff={r['diff']:9.4f} [{r['ci_lo']:.4f}; {r['ci_hi']:.4f}] "
              f"({r['rel_diff_pct']:+.1f}% к dispatch={r['control_mean']:.3f}) "
              f"ячеек значимо +/-: {r['cells_signif_pos']}/{r['cells_signif_neg']} из {r['cells']}")

    P("\n=== Все бюджеты: средние (по ячейкам) ключевых метрик")
    for B in sorted(df.budget.unique()):
        P(f"-- B={B}")
        for m in ("ticks", "total_msgs", "control_msgs", "coord_attention", "regret", "defer", "contention_share"):
            vals = {v: means[(means.budget == B) & (means.variant == v) & (means.metric == m)]["mean"].iloc[0]
                    for v in ("dispatch", "auction", "cnp")}
            P(f"   {m:17s} " + "  ".join(f"{k}={x:8.3f}" for k, x in vals.items()))

    # ---- 5. чувствительность: доход аукциона и вес управляющего сообщения
    P("\n=== Чувствительность к доходу аукциона (парные разности к dispatch)")
    for B in sorted(df.budget.unique()):
        for m in ("ticks", "regret", "defer", "repeat_share", "total_msgs"):
            out = []
            for v in ("auction@0.25", "auction", "auction@1.0"):
                r = paired[(paired.budget == B) & (paired.metric == m) & (paired.contrast == f"{v} - dispatch")].iloc[0]
                out.append(f"{v}: {r['diff']:+.4f} [{r['ci_lo']:+.4f};{r['ci_hi']:+.4f}]")
            P(f"B={B} {m:12s} " + " | ".join(out))
    P("\n=== Чувствительность к весу κ управляющего сообщения: coord_cost = coord_attention + κ·control_msgs")
    sens = []
    for B in sorted(df.budget.unique()):
        for kappa in (0.0, 0.05, 0.1, 0.25):
            vals = {}
            for v in ("dispatch", "auction", "cnp"):
                a, _ = cube(df, v, "coord_attention", B)
                c, _ = cube(df, v, "control_msgs", B)
                vals[v] = (a + kappa * c).mean(axis=1).mean()
                sens.append(dict(budget=B, kappa=kappa, variant=v, coord_cost=vals[v]))
            order = " < ".join(sorted(vals, key=vals.get))
            P(f"B={B} κ={kappa:<5} " + "  ".join(f"{k}={x:.2f}" for k, x in vals.items()) + f"   порядок: {order}")
    pd.DataFrame(sens).to_csv(os.path.join(RES, "table_kappa.csv"), index=False)

    # ---- 6. по профилям (B = 3)
    P("\n=== По профилям, B=3.0 (среднее по трём сценариям и зёрнам)")
    d = df[(df.budget == 3.0) & df.variant.isin(["dispatch", "auction", "cnp"])]
    g = d.groupby(["profile", "variant"])[["ticks", "total_msgs", "control_msgs", "coord_attention", "regret",
                                            "defer", "repeat_share", "attention_gini"]].mean().round(3)
    g.to_csv(os.path.join(RES, "table_profiles_B3.csv"))
    P(g.to_string())
    P("\n=== Доля внимания по агентам, B=3.0 (среднее)")
    sh = d.groupby(["profile", "variant"])[[c for c in d.columns if c.startswith("share_")]].mean().round(3)
    sh.to_csv(os.path.join(RES, "table_shares_B3.csv"))
    P(sh.to_string())
    P("\n=== Состав управляющих сообщений (среднее на эпизод), B=3.0")
    ct = d.assign(c=d.control_by_type.map(json.loads))
    comp = pd.DataFrame(list(ct.c)).fillna(0)
    comp["variant"] = ct.variant.values
    P(comp.groupby("variant").mean().round(2).to_string())
    comp.groupby("variant").mean().round(3).to_csv(os.path.join(RES, "table_control_types_B3.csv"))
    P("\nДоля решений (не defer) и причины defer, B=3.0:")
    P(d.groupby("variant").reason.value_counts(normalize=True).round(3).to_string())
    with open(os.path.join(RES, "analysis_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log))


if __name__ == "__main__":
    main()
