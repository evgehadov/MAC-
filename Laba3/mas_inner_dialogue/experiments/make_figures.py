"""Графики для отчёта. Читают results/*.csv. Запуск: python experiments/make_figures.py"""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "results", "figures")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})
NAME = {"dispatch": "Диспетчеризация", "auction": "Аукцион Викри", "cnp": "Контрактная сеть"}
COL = {"dispatch": "#4c72b0", "auction": "#dd8452", "cnp": "#55a868"}
df = pd.read_csv(os.path.join(RES, "lab2_episodes.csv"))
means = pd.read_csv(os.path.join(RES, "table_means.csv"))
paired = pd.read_csv(os.path.join(RES, "table_paired.csv"))
mechs = ["dispatch", "auction", "cnp"]

# 1. состав сообщений (B = 3)
d = df[(df.budget == 3.0) & df.variant.isin(mechs)]
parts = {"position_msgs": ("Позиции (PROPOSE, OBJECT)", "#8c8c8c"), "coord_msgs": ("Согласование (запросы, обоснования, признание)", "#c9a66b"),
         "info_msgs": ("Внешняя проверка (INFO)", "#9ecae1")}
fig, ax = plt.subplots(figsize=(7.2, 4.2))
bottom = np.zeros(3)
cell = d.groupby(["variant", "profile", "scenario"])[list(parts) + ["control_msgs"]].mean().groupby("variant").mean()
for key, (lab, c) in parts.items():
    v = np.array([cell.loc[m, key] for m in mechs]); ax.bar([NAME[m] for m in mechs], v, bottom=bottom, label=lab, color=c); bottom += v
v = np.array([cell.loc[m, "control_msgs"] for m in mechs])
ax.bar([NAME[m] for m in mechs], v, bottom=bottom, label="Управляющие сообщения протокола", color="#c44e52")
for i, (b, t) in enumerate(zip(bottom, v)):
    ax.text(i, b + t + 1.5, f"{b + t:.0f}", ha="center", fontsize=9)
ax.set_ylabel("Сообщений на эпизод (среднее)")
ax.set_ylim(0, (bottom + v).max() * 1.12)
ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_messages_B3.png")); plt.close(fig)

# 2. управляющие сообщения от бюджета
m = means[(means.metric == "control_msgs") & means.variant.isin(mechs)]
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for v in mechs:
    s = m[m.variant == v].sort_values("budget")
    ax.errorbar(s.budget, s["mean"], yerr=[s["mean"] - s.ci_lo, s.ci_hi - s["mean"]], marker="o", capsize=3, label=NAME[v], color=COL[v])
ax.set_xlabel("Бюджет внимания B (единиц на такт)"); ax.set_ylabel("Управляющих сообщений на эпизод")
ax.set_xticks([1.5, 2.0, 3.0]); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_control_vs_budget.png")); plt.close(fig)

# 3. относительные разности к диспетчеризации (B = 3)
metrics = [("ticks", "Время (такты)"), ("defer", "Доля эпизодов без решения"), ("regret", "Потери качества решения"),
           ("coord_attention", "Внимание на координацию"), ("repeat_share", "Доля повторов")]
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
pp = pd.read_csv(os.path.join(RES, "table_profile_paired.csv"))
for ax, (title, src) in zip(axs, [("Все профили (среднее по 12 ячейкам)", "all"), ("Только профиль повторяющегося мышления", "rum")]):
    for j, v in enumerate(["auction", "cnp"]):
        for i, (key, lab) in enumerate(metrics):
            if src == "all":
                r = paired[(paired.budget == 3.0) & (paired.metric == key) & (paired.contrast == f"{v} - dispatch")].iloc[0]
            else:
                r = pp[(pp.budget == 3.0) & (pp.metric == key) & (pp.profile == "ruminative") & (pp.contrast == f"{v} - dispatch")].iloc[0]
            c0 = r["control_mean"]
            e, lo, hi = [100 * r[k] / c0 for k in ("diff", "ci_lo", "ci_hi")]
            y = i + (j - 0.5) * 0.3
            ax.errorbar(e, y, xerr=[[e - lo], [hi - e]], fmt="o", color=COL[v], capsize=3, label=NAME[v] if i == 0 else None)
    ax.axvline(0, color="#444", lw=0.8); ax.set_title(title, fontsize=10); ax.set_xlabel("Разность к диспетчеризации, %")
axs[0].set_yticks(range(len(metrics))); axs[0].set_yticklabels([l for _, l in metrics]); axs[0].invert_yaxis()
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(FIG, "fig3_forest_B3.png")); plt.close(fig)

# 4. доли внимания по агентам, B = 3
sh = pd.read_csv(os.path.join(RES, "table_shares_B3.csv"))
ag = [("critic", "Критик"), ("guardian", "Опекун"), ("explorer", "Исследователь"), ("rationalizer", "Рационализатор"), ("memory", "Память")]
cols = ["#c44e52", "#dd8452", "#55a868", "#4c72b0", "#8172b3"]
fig, axs = plt.subplots(1, 4, figsize=(10, 3.2), sharey=True)
for ax, pr in zip(axs, ["baseline", "ruminative", "weak_context", "unstable"]):
    b = np.zeros(3)
    for (k, lab), c in zip(ag, cols):
        v = np.array([sh[(sh.profile == pr) & (sh.variant == m)][f"share_{k}"].iloc[0] for m in mechs])
        ax.bar(["Дисп.", "Аукц.", "КС"], v, bottom=b, color=c, label=lab); b += v
    ax.set_title({"baseline": "Базовый", "ruminative": "Повторяющегося\nмышления", "weak_context": "Слабая\nконтекстуализация", "unstable": "Нестабильность\nвлияния"}[pr], fontsize=9)
axs[0].set_ylabel("Доля внимания"); axs[-1].legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig4_shares_B3.png")); plt.close(fig)

# 5. чувствительность к kappa
k = pd.read_csv(os.path.join(RES, "table_kappa.csv"))
fig, axs = plt.subplots(1, 3, figsize=(9.4, 3.1), sharey=False)
for ax, B in zip(axs, [1.5, 2.0, 3.0]):
    for v in mechs:
        s = k[(k.budget == B) & (k.variant == v)].sort_values("kappa")
        ax.plot(s.kappa, s.coord_cost, marker="o", label=NAME[v], color=COL[v])
    ax.set_title(f"B = {B}", fontsize=10); ax.set_xlabel("Вес κ управляющего сообщения")
axs[0].set_ylabel("Стоимость координации"); axs[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig5_kappa.png")); plt.close(fig)
print("ok")
