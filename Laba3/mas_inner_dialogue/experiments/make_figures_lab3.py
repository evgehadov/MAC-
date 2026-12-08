"""Графики для отчёта лаб. 3. Читают results/lab3_*.csv. Запуск: python experiments/make_figures_lab3.py"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "results", "figures_lab3")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
CONDS = ["base", "rep", "norms", "nego", "all"]
TITLE = {"base": "База", "rep": "Репутация", "norms": "Нормы", "nego": "Переговоры", "all": "Все три"}
COL = {"base": "#8c8c8c", "rep": "#4c72b0", "norms": "#dd8452", "nego": "#55a868", "all": "#c44e52"}
means = pd.read_csv(os.path.join(RES, "lab3_table_means.csv"))
paired = pd.read_csv(os.path.join(RES, "lab3_table_paired.csv"))
dyn = pd.read_csv(os.path.join(RES, "lab3_table_dynamics.csv"))
df = pd.read_csv(os.path.join(RES, "lab3_episodes.csv"), low_memory=False)


def mm(B, v, m):
    r = means[(means.budget == B) & (means.variant == v) & (means.metric == m)].iloc[0]
    return r["mean"], r["ci_lo"], r["ci_hi"]


# 1. основные показатели по условиям (B = 3)
panels = [("defer", "Доля эпизодов без решения"), ("ticks", "Время, такты"), ("welfare_loss", "Потери суммарной полезности"),
          ("norm_viol", "Нарушения норм на эпизод"), ("all_ok", "Доля эпизодов с соблюдением всех ограничений"), ("welfare_egal", "Наименьшая полезность агента")]
fig, axs = plt.subplots(2, 3, figsize=(10.2, 5.6))
for ax, (m, lab) in zip(axs.ravel(), panels):
    v = [mm(3.0, c, m) for c in CONDS]
    ax.bar([TITLE[c] for c in CONDS], [x[0] for x in v], yerr=[[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]],
           color=[COL[c] for c in CONDS], capsize=3)
    ax.set_title(lab, fontsize=9.5); ax.tick_params(axis="x", labelrotation=35, labelsize=8)
    if m == "welfare_egal":
        ax.spines["bottom"].set_position(("axes", 0)); ax.xaxis.set_ticks_position("bottom")
        ax.set_ylim(ax.get_ylim()[0], 0)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_conditions_B3.png")); plt.close(fig)

# 2. разности к базе (B = 3): подтверждающие метрики
sel = [("defer", "Доля без решения"), ("welfare_loss", "Потери полезности"), ("norm_viol", "Нарушения норм"), ("all_ok", "Все ограничения"), ("safe_ok", "Безопасность")]
fig, axs = plt.subplots(1, 5, figsize=(11, 2.9))
for ax, (m, lab) in zip(axs, sel):
    for i, c in enumerate(["rep", "norms", "nego", "all"]):
        r = paired[(paired.budget == 3.0) & (paired.contrast == f"{c} - base") & (paired.metric == m)].iloc[0]
        ax.errorbar(r["diff"], i, xerr=[[r["diff"] - r["ci_lo"]], [r["ci_hi"] - r["diff"]]], fmt="o", color=COL[c], capsize=3)
    ax.axvline(0, color="#444", lw=0.8); ax.set_title(lab, fontsize=9); ax.set_yticks(range(4))
    ax.set_yticklabels([TITLE[c] for c in ["rep", "norms", "nego", "all"]] if m == "defer" else [""] * 4); ax.invert_yaxis()
    ax.tick_params(axis="x", labelsize=8)
fig.supxlabel("Разность к базе (точка и 95 % ДИ)", fontsize=9); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_effects_B3.png")); plt.close(fig)

# 3. динамика по эпизодам серии
fig, axs = plt.subplots(1, 3, figsize=(10.4, 3.2))
for v, c in (("base", "#8c8c8c"), ("rep", "#4c72b0"), ("all", "#c44e52")):
    s = dyn[(dyn.variant == v) & (dyn.profile == "ruminative")]
    axs[0].plot(s.episode, s.share_critic, marker="o", color=c, label=TITLE[v])
    axs[1].plot(s.episode, s.rep_critic, marker="o", color=c, label=TITLE[v])
    s2 = dyn[(dyn.variant == v) & (dyn.profile == "weak_context")]
    axs[2].plot(s2.episode, s2.share_memory, marker="o", color=c, label=TITLE[v])
axs[0].set_title("Доля внимания Критика\n(профиль повторяющегося мышления)", fontsize=9)
axs[1].set_title("Репутация Критика\n(профиль повторяющегося мышления)", fontsize=9)
axs[2].set_title("Доля внимания Памяти\n(профиль слабой контекстуализации)", fontsize=9)
for ax in axs: ax.set_xlabel("Номер эпизода в серии")
axs[0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_dynamics.png")); plt.close(fig)

# 4. пути принятия решения (B = 3): потери и наименьшая полезность
d = df[(df.budget == 3.0) & df.variant.isin(["base", "nego", "all"])].copy()
d["path"] = d.reason_final.map({"consensus_margin": "Согласие без\nпереговоров", "timeout_no_consensus": "Тупик\n(без решения)", "negotiated": "Договорённость", "arbitrated": "Арбитраж"})
g = d.groupby(["variant", "path"]).agg(n=("regret", "size"), regret=("regret", "mean"), egal=("welfare_egal", "mean")).reset_index()
g = g[g.n >= 50]
fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.4))
order = ["Согласие без\nпереговоров", "Договорённость", "Тупик\n(без решения)"]
w = 0.26
for j, (m, lab) in enumerate((("regret", "Потери качества решения"), ("egal", "Наименьшая полезность агента"))):
    for i, v in enumerate(["base", "nego", "all"]):
        vals = [g[(g.variant == v) & (g.path == p)][m].mean() if len(g[(g.variant == v) & (g.path == p)]) else np.nan for p in order]
        axs[j].bar(np.arange(3) + (i - 1) * w, vals, w, color=COL[v], label=TITLE[v])
    axs[j].set_xticks(range(3)); axs[j].set_xticklabels(order, fontsize=8); axs[j].set_title(lab, fontsize=9.5)
    if m == "egal":
        axs[j].spines["bottom"].set_position(("axes", 0)); axs[j].xaxis.set_ticks_position("bottom")
axs[0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_paths.png")); plt.close(fig)
print("ok")
