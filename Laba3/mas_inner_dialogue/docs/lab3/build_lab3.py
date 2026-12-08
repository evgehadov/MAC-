"""Сборка отчёта лабораторной №3: markdown со всеми числами из results/lab3_*.csv, затем DOCX.
Запуск: python docs/lab3/build_lab3.py"""
import hashlib, os, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "docs"))
import build_docx as bd  # noqa: E402

RES = os.path.join(ROOT, "results")
means = pd.read_csv(os.path.join(RES, "lab3_table_means.csv"))
paired = pd.read_csv(os.path.join(RES, "lab3_table_paired.csv"))
extra = pd.read_csv(os.path.join(RES, "lab3_table_confirmatory_extra.csv"))
dyn = pd.read_csv(os.path.join(RES, "lab3_table_dynamics.csv"))
prof = pd.read_csv(os.path.join(RES, "lab3_table_profiles.csv"))
sens = pd.read_csv(os.path.join(RES, "lab3_table_sensitivity.csv"))
df = pd.read_csv(os.path.join(RES, "lab3_episodes.csv"))
df["norm_viol"] = df.repeat_viol + df.dominance_viol
CONDS = ["base", "rep", "norms", "nego", "all"]
CN = {"base": "База", "rep": "Репутация", "norms": "Нормы", "nego": "Переговоры", "all": "Все три"}
PN = {"baseline": "Базовый", "ruminative": "Повторяющегося мышления", "weak_context": "Слабая контекстуализация", "unstable": "Нестабильность влияния"}
LAB = {"defer": "Доля эпизодов без решения", "ticks": "Время, такты", "regret": "Потери качества решения",
       "welfare_loss": "Потери утилитарного благосостояния", "welfare_util": "Утилитарное благосостояние",
       "welfare_egal": "Наименьшая полезность агента", "jain": "Индекс Джейна (внимание)", "max_share": "Наибольшая доля внимания",
       "live_ok": "K1: решение принято", "safe_ok": "K2: безопасность", "norm_ok": "K3 и K4: нарушений норм нет",
       "all_ok": "Все ограничения выполнены", "repeat_viol": "Нарушения K3 на эпизод", "dominance_viol": "Нарушения K4 на эпизод",
       "norm_viol": "Нарушения норм на эпизод", "sanctions": "Санкции на эпизод", "total_msgs": "Всего сообщений",
       "coord_attention": "Внимание на координацию", "repeat_share": "Доля повторов позиций"}


def f(x, nd=2, sign=False):
    base = f"{x:.{nd}f}"
    if float(base) == 0:
        return base.replace("-", "").replace(".", ",")
    s = f"{x:+.{nd}f}" if sign else base
    return s.replace(".", ",").replace("-", "−")


def mm(B, v, m):
    r = means[(means.budget == B) & (means.variant == v) & (means.metric == m)].iloc[0]
    return r["mean"], r["ci_lo"], r["ci_hi"]


def mci(B, v, m, nd=3):
    a, lo, hi = mm(B, v, m)
    return f"{f(a, nd)} [{f(lo, nd)}; {f(hi, nd)}]"


def pr(B, c, m):
    return paired[(paired.budget == B) & (paired.contrast == f"{c} - base") & (paired.metric == m)].iloc[0]


def dci(B, c, m, nd=3):
    r = pr(B, c, m)
    return f"{f(r['diff'], nd, True)} [{f(r['ci_lo'], nd, True)}; {f(r['ci_hi'], nd, True)}]"


def tbl(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


M = lambda B, v, m: mm(B, v, m)[0]
d3 = df[df.budget == 3.0]
ex = lambda h, p: extra[(extra.h == h) & (extra.prof == p)].iloc[0]
T = {}
metrics_main = ["defer", "ticks", "regret", "welfare_loss", "welfare_util", "welfare_egal", "jain", "max_share", "live_ok", "safe_ok",
                "norm_ok", "all_ok", "norm_viol", "sanctions", "total_msgs"]
T["main"] = tbl(["Показатель"] + [CN[c] for c in CONDS], [[LAB[m]] + [mci(3.0, c, m, 3 if m not in ("total_msgs", "ticks") else 2) for c in CONDS] for m in metrics_main])
T["paired"] = tbl(["Показатель", "Репутация − база", "Нормы − база", "Переговоры − база", "Все три − база"],
                  [[LAB[m]] + [f"{dci(3.0, c, m)}; {f(100 * pr(3.0, c, m)['diff'] / pr(3.0, c, m)['control_mean'], 0, True)} %" if abs(pr(3.0, c, m)["control_mean"]) > 1e-9 else dci(3.0, c, m) for c in CONDS[1:]]
                   for m in ["defer", "ticks", "regret", "welfare_loss", "welfare_egal", "jain", "safe_ok", "all_ok", "norm_viol", "total_msgs"]])
T["b2"] = tbl(["Показатель (B = 2,0)"] + [CN[c] for c in CONDS], [[LAB[m]] + [mci(2.0, c, m, 3 if m != "total_msgs" else 2) for c in CONDS] for m in ["defer", "ticks", "regret", "welfare_loss", "welfare_egal", "safe_ok", "all_ok", "norm_viol"]])
# динамика
rows = []
for ep in range(1, 7):
    r = [str(ep)]
    for m, p in (("share_critic", "ruminative"), ("rep_critic", "ruminative")):
        for v in ("base", "rep", "all"):
            r.append(f(dyn[(dyn.variant == v) & (dyn.profile == p) & (dyn.episode == ep)][m].iloc[0], 3))
    rows.append(r)
T["dyn"] = "Профиль повторяющегося мышления, B = 3,0 (среднее по трём сценариям):\n\n" + tbl(
    ["Эпизод", "Доля Критика: база", "репутация", "все три", "Репутация Критика: база", "репутация", "все три"], rows)
# пути принятия решения
PATH = {"consensus_margin": "согласие без переговоров", "timeout_no_consensus": "тупик (без решения)", "negotiated": "договорённость", "arbitrated": "арбитраж"}
dd = d3[d3.variant.isin(["base", "nego", "all"])]
g = dd.groupby(["variant", "reason_final"]).agg(n=("regret", "size"), regret=("regret", "mean"), util=("welfare_util", "mean"),
                                                egal=("welfare_egal", "mean"), ticks=("ticks", "mean")).reset_index()
tot = dd.groupby("variant").size()
T["paths"] = tbl(["Условие", "Путь решения", "Доля эпизодов", "Потери качества", "Утилитарное благосостояние", "Наименьшая полезность", "Время, такты"],
                 [[CN[r.variant], PATH[r.reason_final], f(r.n / tot[r.variant], 3), f(r.regret, 3), f(r.util, 3), f(r.egal, 3), f(r.ticks, 2)]
                  for r in g.itertuples() if r.n >= 50])
G = lambda v, p, c: g[(g.variant == v) & (g.reason_final == p)][c].iloc[0]
# профили
rows = []
for p in PN:
    for m in ["defer", "ticks", "welfare_loss", "norm_viol", "all_ok"]:
        r = [PN[p], LAB[m]]
        for c in CONDS[1:]:
            x = prof[(prof.profile == p) & (prof.metric == m) & (prof.contrast == f"{c} - base")].iloc[0]
            r.append(f"{f(x['diff'], 3, True)} [{f(x['ci_lo'], 3, True)}; {f(x['ci_hi'], 3, True)}]")
        rows.append(r)
T["prof"] = tbl(["Профиль", "Показатель", "Репутация − база", "Нормы − база", "Переговоры − база", "Все три − база"], rows)
sv = sens.set_index("variant")
T["sens"] = tbl(["Вариант", "Без решения", "Время", "Потери качества", "Потери полезности", "Наименьшая полезность", "Безопасность", "Нарушения норм", "Санкции"],
                [[v, f(sv.loc[v, "defer"], 3), f(sv.loc[v, "ticks"], 2), f(sv.loc[v, "regret"], 3), f(sv.loc[v, "welfare_loss"], 3),
                  f(sv.loc[v, "welfare_egal"], 3), f(sv.loc[v, "safe_ok"], 4), f(sv.loc[v, "norm_viol"], 2), f(sv.loc[v, "sanctions"], 2)] for v in sv.index])
dec = d3[d3.decision != "defer"].groupby("variant").welfare_egal.mean()
rum = d3[d3.profile == "ruminative"].groupby("variant")
proto_hash = hashlib.sha256(open(os.path.join(ROOT, "experiments", "PROTOCOL_LAB3.md"), "rb").read()).hexdigest()
logged = [l for l in open(os.path.join(RES, "run_log_lab3.txt"), encoding="utf-8") if "sha256" in l][0].split(":")[1].strip()
assert proto_hash == logged, "протокол изменён после прогона"
h3a, h3b = ex("H3", "ruminative"), ex("H3", "weak_context")
H4 = {k: ex("H4", k) for k in ("base", "rep", "norms", "nego")}
ci = lambda r, nd=3: f"{f(r['diff'], nd, True)} [{f(r['ci_lo'], nd, True)}; {f(r['ci_hi'], nd, True)}]"
vals = dict(
    n_ep=f"{len(df):,}".replace(",", " "), proto_hash=proto_hash,
    defer_base=f(M(3.0, "base", "defer"), 3), defer_nego=f(M(3.0, "nego", "defer"), 3), defer_all=f(M(3.0, "all", "defer"), 3), defer_norms=f(M(3.0, "norms", "defer"), 3),
    h1a_nego=dci(3.0, "nego", "defer"), h1b=dci(3.0, "nego", "welfare_loss"), h1c=dci(3.0, "nego", "safe_ok", 4),
    loss_base=f(M(3.0, "base", "welfare_loss"), 3), loss_nego=f(M(3.0, "nego", "welfare_loss"), 3),
    safe_min=f(min(M(3.0, c, "safe_ok") for c in CONDS), 4),
    ticks_base=f(M(3.0, "base", "ticks"), 2), ticks_nego=f(M(3.0, "nego", "ticks"), 2),
    msgs_nego=f(M(3.0, "nego", "total_msgs"), 1), msgs_base=f(M(3.0, "base", "total_msgs"), 1),
    viol_base=f(M(3.0, "base", "norm_viol"), 2), viol_norms=f(M(3.0, "norms", "norm_viol"), 2),
    h2a=dci(3.0, "norms", "norm_viol", 2), h2b=dci(3.0, "norms", "defer"),
    sanc_norms=f(M(3.0, "norms", "sanctions"), 1), sanc_rum=f(rum.sanctions.mean()["norms"], 1),
    h3a=ci(h3a, 4), h3a_ctrl=f(h3a["control_mean"], 3), h3b=ci(h3b, 4), h3b_ctrl=f(h3b["control_mean"], 3),
    T_dyn=T["dyn"],
    rep_crit_all6=f(dyn[(dyn.variant == "all") & (dyn.profile == "ruminative") & (dyn.episode == 6)].rep_critic.iloc[0], 2),
    rep_crit_base6=f(dyn[(dyn.variant == "base") & (dyn.profile == "ruminative") & (dyn.episode == 6)].rep_critic.iloc[0], 2),
    allok_all=f(M(3.0, "all", "all_ok"), 3), allok_base=f(M(3.0, "base", "all_ok"), 3),
    h4_base=ci(H4["base"]), h4_rep=ci(H4["rep"]), h4_norms=ci(H4["norms"]), h4_nego=ci(H4["nego"]),
    h4_nego_pos=int(H4["nego"]["signif_pos"]), h4_nego_neg=int(H4["nego"]["signif_neg"]),
    normok_max=f(max(M(3.0, c, "norm_ok") for c in CONDS), 3),
    jain_base=f(M(3.0, "base", "jain"), 3), jain_all=f(M(3.0, "all", "jain"), 3),
    maxshare_base=f(M(3.0, "base", "max_share"), 3), maxshare_all=f(M(3.0, "all", "max_share"), 3),
    egal_base=f(M(3.0, "base", "welfare_egal"), 3), egal_nego=f(M(3.0, "nego", "welfare_egal"), 3),
    egal_norms=f(M(3.0, "norms", "welfare_egal"), 3), egal_all=f(M(3.0, "all", "welfare_egal"), 3),
    neg_regret=f(G("nego", "negotiated", "regret"), 3), cons_regret=f(G("nego", "consensus_margin", "regret"), 3),
    neg_egal=f(G("nego", "negotiated", "egal"), 3), cons_egal=f(G("nego", "consensus_margin", "egal"), 3),
    neg_ticks=f(G("nego", "negotiated", "ticks"), 1), cons_ticks=f(G("nego", "consensus_margin", "ticks"), 1),
    allcons_regret=f(G("all", "consensus_margin", "regret"), 3), allcons_egal=f(G("all", "consensus_margin", "egal"), 3),
    T_prof=T["prof"], viol_rum_base=f(rum.norm_viol.mean()["base"], 1), viol_rum_all=f(rum.norm_viol.mean()["all"], 1),
    T_b2=T["b2"], safe_all_b2=f(M(2.0, "all", "safe_ok"), 4), safe_base_b2=f(M(2.0, "base", "safe_ok"), 4),
    T_sens=T["sens"], egal_dec_nego=f(dec["nego"], 3), egal_dec_base=f(dec["base"], 3),
    viol_drop_pct=f(100 * (1 - M(3.0, "norms", "norm_viol") / M(3.0, "base", "norm_viol")), 0),
    **{f"rate_{c}": f(M(3.0, c, "norm_viol") / M(3.0, c, "ticks"), 2) for c in CONDS},
    T_main=T["main"], T_paired=T["paired"], T_paths=T["paths"])
md = open(os.path.join(ROOT, "docs", "lab3", "report_template.md"), encoding="utf-8").read()
for k, v in vals.items():
    md = md.replace("{{" + k + "}}", str(v))
assert "{{" not in md, md[md.index("{{"):md.index("{{") + 50]
open(os.path.join(ROOT, "docs", "lab3", "REPORT_LAB3.md"), "w", encoding="utf-8").write(md)
d = bd.new_doc()
bd.title_page(d, [("Теория многоагентных систем", 14, False), ("Лабораторная работа № 3", 16, True),
                  ("«Проектирование механизма переговоров и разрешения конфликтов»", 14, True),
                  ("Проект: «Модель внутреннего диалога при травматическом опыте»", 13, False), ("", 12, False),
                  ("Выполнила: Довгер Евгения, группа Б24-507", 12, False), ("2026", 12, False)])
bd.render(d, md)
os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
d.save(os.path.join(ROOT, "build", "Lab3_report.docx"))
print("ok", len(md.split()), "слов")
