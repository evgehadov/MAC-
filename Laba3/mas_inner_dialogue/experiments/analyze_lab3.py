"""Анализ результатов лабораторной №3 строго по experiments/PROTOCOL_LAB3.md.
Запуск: python experiments/analyze_lab3.py  (читает results/lab3_episodes.csv)"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_lab2 as al  # noqa: E402  (boot_ci, holm, cell_test)

RES = al.RES
CELLS = ["profile", "scenario"]
KEY = ["variant", "budget", "profile", "scenario", "series_seed"]
METRICS = ["defer", "ticks", "regret", "welfare_loss", "welfare_util", "welfare_egal", "jain", "max_share",
           "live_ok", "safe_ok", "norm_ok", "all_ok", "repeat_viol", "dominance_viol", "norm_viol", "sanctions",
           "total_msgs", "coord_attention", "repeat_share"]
PROP = {"defer", "live_ok", "safe_ok", "norm_ok", "all_ok"}
SHARES = [f"share_{a}" for a in ("critic", "guardian", "explorer", "rationalizer", "memory")]
REPS = [f"rep_{a}" for a in ("critic", "guardian", "explorer", "rationalizer", "memory")]
NUM = METRICS + SHARES + REPS + ["nego_used", "arbitrated", "negotiated"]


def load():
    df = pd.read_csv(os.path.join(RES, "lab3_episodes.csv"))
    df["norm_viol"] = df.repeat_viol + df.dominance_viol
    df["nego_used"] = (df.nego_kind.fillna("") != "").astype(int)
    df["arbitrated"] = (df.nego_kind == "arbitrated").astype(int)
    df["negotiated"] = (df.nego_kind == "negotiated").astype(int)
    return df


def series_means(df, episodes=None):
    d = df if episodes is None else df[df.episode.isin(episodes)]
    return d.groupby(KEY)[NUM].mean().reset_index()


def cube(S, variant, metric, budget, profiles=None):
    d = S[(S.variant == variant) & (S.budget == budget)]
    if profiles is not None:
        d = d[d.profile.isin(profiles)]
    p = d.pivot_table(index=CELLS, columns="series_seed", values=metric, aggfunc="first").sort_index()
    return p.values, list(p.index)


def contrast(S, a, b, metric, budget, profiles=None):
    A, ia = cube(S, a, metric, budget, profiles)
    B, ib = cube(S, b, metric, budget, profiles)
    assert ia == ib and A.shape == B.shape
    D = A - B
    est, lo, hi = al.boot_ci(D)
    ps = np.array([al.cell_test(D[i], False) for i in range(D.shape[0])])
    adj = al.holm(ps)
    dm = D.mean(axis=1)
    return dict(diff=est, ci_lo=lo, ci_hi=hi, control_mean=B.mean(axis=1).mean(),
                signif_pos=int(((adj < al.ALPHA) & (dm > 0)).sum()), signif_neg=int(((adj < al.ALPHA) & (dm < 0)).sum()),
                cells=D.shape[0])


def main():
    df = load()
    S = series_means(df)
    L = series_means(df, episodes=[5, 6])
    log = []
    P = lambda *a: (print(*a), log.append(" ".join(str(x) for x in a)))
    P("Эпизодов:", len(df), "| серий:", len(S), "| вариантов:", df.variant.nunique())

    # ---- таблица сравнений «условие − base»
    rows = []
    for B in (3.0, 2.0):
        for c in ("rep", "norms", "nego", "all"):
            for m in METRICS:
                r = contrast(S, c, "base", m, B)
                r.update(budget=B, contrast=f"{c} - base", metric=m)
                rows.append(r)
    paired = pd.DataFrame(rows)
    paired.to_csv(os.path.join(RES, "lab3_table_paired.csv"), index=False)
    means = []
    for B in (3.0, 2.0):
        for c in ("base", "rep", "norms", "nego", "all"):
            for m in METRICS:
                X, _ = cube(S, c, m, B)
                e, lo, hi = al.boot_ci(X)
                means.append(dict(budget=B, variant=c, metric=m, mean=e, ci_lo=lo, ci_hi=hi))
    pd.DataFrame(means).to_csv(os.path.join(RES, "lab3_table_means.csv"), index=False)

    def get(B, c, m):
        return paired[(paired.budget == B) & (paired.contrast == f"{c} - base") & (paired.metric == m)].iloc[0]
    fmt = lambda r, nd=4: f"{r['diff']:+.{nd}f} [{r['ci_lo']:+.{nd}f}; {r['ci_hi']:+.{nd}f}] (контроль {r['control_mean']:.4f}, {100*r['diff']/r['control_mean'] if r['control_mean'] else float('nan'):+.1f}%)"

    # ---- подтверждающие гипотезы
    P("\n=== H1: переговоры и арбитраж, B=3,0")
    for c in ("nego", "all"):
        P(f"H1a defer {c}-base:", fmt(get(3.0, c, "defer")))
    P("H1b welfare_loss nego-base:", fmt(get(3.0, "nego", "welfare_loss")))
    P("H1c safe_ok nego-base:", fmt(get(3.0, "nego", "safe_ok")), "(нижняя граница должна быть >= -0,02)")
    P("\n=== H2: нормы и санкции, B=3,0")
    P("H2 norm_viol norms-base:", fmt(get(3.0, "norms", "norm_viol")))
    P("H2 defer norms-base:", fmt(get(3.0, "norms", "defer")), "(верхняя граница должна быть <= +0,05)")
    P("\n=== H3: репутация, доля внимания в эпизодах 5-6, B=3,0")
    h3 = {}
    for prof, share in (("ruminative", "share_critic"), ("weak_context", "share_memory")):
        r = contrast(L, "rep", "base", share, 3.0, profiles=[prof])
        h3[prof] = r
        P(f"H3 {prof} {share} rep-base: {r['diff']:+.4f} [{r['ci_lo']:+.4f}; {r['ci_hi']:+.4f}] (контроль {r['control_mean']:.4f})")
    P("\n=== H4: доля all_ok, B=3,0")
    h4 = {}
    for other in ("base", "rep", "norms", "nego"):
        r = contrast(S, "all", other, "all_ok", 3.0)
        h4[other] = r
        P(f"H4 all_ok all-{other}: {r['diff']:+.4f} [{r['ci_lo']:+.4f}; {r['ci_hi']:+.4f}] (контроль {r['control_mean']:.4f})")
    pd.DataFrame([dict(h="H3", **dict(prof=k, **v)) for k, v in h3.items()] +
                 [dict(h="H4", **dict(prof=k, **v)) for k, v in h4.items()]).to_csv(os.path.join(RES, "lab3_table_confirmatory_extra.csv"), index=False)

    # ---- поисковые
    P("\n=== Поисковые: условие - base, B=3,0 (разность [95% ДИ], ячеек значимо +/-)")
    for m in METRICS:
        for c in ("rep", "norms", "nego", "all"):
            r = get(3.0, c, m)
            P(f"{m:15s} {c:6s} {fmt(r)}  ячеек +/-: {r['signif_pos']}/{r['signif_neg']} из {r['cells']}")
    P("\n=== Средние по условиям, B=3,0 и B=2,0")
    for B in (3.0, 2.0):
        P(f"-- B={B}")
        t = pd.DataFrame(means)
        t = t[t.budget == B].pivot(index="metric", columns="variant", values="mean")[["base", "rep", "norms", "nego", "all"]]
        P(t.loc[METRICS].round(4).to_string())

    # ---- профили (B=3,0)
    P("\n=== По профилям, B=3,0: условие - base (diff)")
    rows = []
    for prof in sorted(df.profile.unique()):
        for m in ("defer", "ticks", "regret", "welfare_loss", "welfare_egal", "jain", "norm_viol", "safe_ok", "all_ok"):
            for c in ("rep", "norms", "nego", "all"):
                r = contrast(S, c, "base", m, 3.0, profiles=[prof])
                rows.append(dict(profile=prof, metric=m, contrast=f"{c} - base", diff=r["diff"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], control_mean=r["control_mean"]))
    pt = pd.DataFrame(rows)
    pt.to_csv(os.path.join(RES, "lab3_table_profiles.csv"), index=False)
    for prof in sorted(df.profile.unique()):
        P(f"-- {prof}")
        x = pt[pt.profile == prof].pivot(index="metric", columns="contrast", values="diff")
        P(x.round(4).to_string())

    # ---- динамика по эпизодам серии
    d3 = df[(df.budget == 3.0) & df.variant.isin(["base", "rep", "all"])]
    dyn = d3.groupby(["variant", "profile", "episode"])[["share_critic", "share_memory", "rep_critic", "rep_memory", "rep_rationalizer", "defer", "welfare_loss"]].mean().reset_index()
    dyn.to_csv(os.path.join(RES, "lab3_table_dynamics.csv"), index=False)
    P("\n=== Динамика по эпизодам (B=3,0): профиль ruminative, share_critic и rep_critic")
    P(dyn[dyn.profile == "ruminative"].pivot(index="episode", columns="variant", values=["share_critic", "rep_critic"]).round(3).to_string())
    P("\n=== Динамика: профиль weak_context, share_memory и rep_memory")
    P(dyn[dyn.profile == "weak_context"].pivot(index="episode", columns="variant", values=["share_memory", "rep_memory"]).round(3).to_string())
    P("\n=== Репутации в эпизодах 5-6 по профилям (условие base, пассивное отслеживание), B=3,0")
    rp = df[(df.budget == 3.0) & (df.variant == "base") & df.episode.isin([5, 6])].groupby("profile")[REPS].mean().round(3)
    rp.to_csv(os.path.join(RES, "lab3_table_reputation.csv"))
    P(rp.to_string())

    # ---- переговоры и санкции
    P("\n=== Переговоры (B=3,0): доля эпизодов с договорённостью / арбитражем, раунды")
    n = df[(df.budget == 3.0) & df.variant.isin(["nego", "all"])].groupby(["variant", "profile"])[["negotiated", "arbitrated", "nego_rounds", "ticks"]].mean().round(3)
    n.to_csv(os.path.join(RES, "lab3_table_nego.csv")); P(n.to_string())
    P("\n=== Санкции на эпизод (B=3,0)")
    sn = df[df.budget == 3.0].groupby(["variant", "profile"]).sanctions.mean().unstack(0).round(3)
    P(sn[["norms", "all"]].to_string())

    # ---- чувствительность
    P("\n=== Чувствительность к параметрам (B=3,0, 75 серий): средние по ячейкам")
    sens = df[(df.budget == 3.0) & df.variant.isin(["base", "nego", "nego@q0.4", "nego@q0.8", "norms", "norms@s0.3", "norms@s0.5"])]
    sens = sens[sens.series_seed <= 75]
    S2 = sens.groupby(KEY)[NUM].mean().reset_index()
    srows = []
    for v in ("base", "nego@q0.4", "nego", "nego@q0.8", "norms@s0.3", "norms", "norms@s0.5"):
        r = {"variant": v}
        for m in ("defer", "ticks", "regret", "welfare_loss", "welfare_egal", "safe_ok", "norm_viol", "sanctions"):
            X, _ = cube(S2, v, m, 3.0)
            r[m] = X.mean(axis=1).mean()
        srows.append(r)
    st = pd.DataFrame(srows).set_index("variant").round(4)
    st.to_csv(os.path.join(RES, "lab3_table_sensitivity.csv")); P(st.to_string())
    open(os.path.join(RES, "lab3_analysis_log.txt"), "w", encoding="utf-8").write("\n".join(log))


if __name__ == "__main__":
    main()
