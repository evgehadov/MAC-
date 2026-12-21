"""Сборка отчёта лабораторной №2: markdown со всеми числами из results/*.csv, затем DOCX.
Запуск: python docs/lab2/build_lab2.py"""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "docs"))
import build_docx as bd  # noqa: E402

RES = os.path.join(ROOT, "results")
means = pd.read_csv(os.path.join(RES, "table_means.csv"))
paired = pd.read_csv(os.path.join(RES, "table_paired.csv"))
cells = pd.read_csv(os.path.join(RES, "table_cells.csv"))
pprof = pd.read_csv(os.path.join(RES, "table_profile_paired.csv"))
kap = pd.read_csv(os.path.join(RES, "table_kappa.csv"))
ctl = pd.read_csv(os.path.join(RES, "table_control_types_B3.csv"), index_col=0)
epi = pd.read_csv(os.path.join(RES, "lab2_episodes.csv"))
NAME = {"dispatch": "Диспетчеризация", "auction": "Аукцион Викри", "cnp": "Контрактная сеть"}
PNAME = {"baseline": "Базовый", "ruminative": "Повторяющегося мышления", "weak_context": "Слабая контекстуализация",
         "unstable": "Нестабильность влияния"}


def f(x, nd=2, sign=False):
    base = f"{x:.{nd}f}"
    if float(base) == 0:                       # «−0,000» не пишем
        return base.replace("-", "").replace(".", ",")
    s = f"{x:+.{nd}f}" if sign else base
    return s.replace(".", ",").replace("-", "−")


def mm(B, v, m):
    r = means[(means.budget == B) & (means.variant == v) & (means.metric == m)].iloc[0]
    return r["mean"], r["ci_lo"], r["ci_hi"]


def mci(B, v, m, nd=2):
    a, lo, hi = mm(B, v, m)
    return f"{f(a, nd)} [{f(lo, nd)}; {f(hi, nd)}]"


def pr(B, v, m):
    return paired[(paired.budget == B) & (paired.contrast == f"{v} - dispatch") & (paired.metric == m)].iloc[0]


def dci(B, v, m, nd=2):
    r = pr(B, v, m)
    return f"{f(r['diff'], nd, True)} [{f(r['ci_lo'], nd, True)}; {f(r['ci_hi'], nd, True)}]"


def ppr(B, prof, v, m):
    return pprof[(pprof.budget == B) & (pprof.profile == prof) & (pprof.contrast == f"{v} - dispatch") & (pprof.metric == m)].iloc[0]


def pdci(B, prof, v, m, nd=2):
    r = ppr(B, prof, v, m)
    return f"{f(r['diff'], nd, True)} [{f(r['ci_lo'], nd, True)}; {f(r['ci_hi'], nd, True)}]"


def tbl(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# ---- вычисляемые величины
cont = {B: mm(B, "dispatch", "contention_share")[0] for B in (1.5, 2.0, 3.0)}
content = {v: mm(3.0, v, "total_msgs")[0] - mm(3.0, v, "control_msgs")[0] for v in NAME}
sig_ticks = cells[(cells.budget == 3.0) & (cells.metric == "ticks") & (cells.contrast == "auction - dispatch") & (cells.p_holm < 0.05)]
sig_cells_txt = "; ".join(f"профиль «{PNAME[r.profile]}», сценарий {r.scenario}" for r in sig_ticks.itertuples())
d3 = epi[(epi.budget == 3.0) & epi.variant.isin(NAME)]
bid_auc = ctl.loc["auction", "BID"]
bid_dis = ctl.loc["dispatch", "BID"]
dir_dis = ctl.loc["dispatch", "DIRECTIVE"]
resend_dispatch = bid_auc + dir_dis
kstar = {B: -pr(B, "auction", "coord_attention")["diff"] / pr(B, "auction", "control_msgs")["diff"] for B in (1.5, 2.0, 3.0)}
h3 = pprof[(pprof.budget == 3.0) & (pprof.profile == "ruminative") & (pprof.metric == "repeat_share") & (pprof.contrast == "auction - dispatch")].iloc[0]

TXT = {}
TXT["main"] = tbl(["Метрика", "Диспетчеризация", "Аукцион Викри", "Контрактная сеть"], [
    [lab, *[mci(3.0, v, m, nd) for v in NAME]] for lab, m, nd in [
        ("Время выполнения, такты", "ticks", 2), ("Всего сообщений", "total_msgs", 1),
        ("из них управляющих сообщений протокола", "control_msgs", 1),
        ("Внимание на координацию, ед.", "coord_attention", 2), ("Стоимость координации (κ = 0,1)", "coord_cost", 2),
        ("Потери качества решения", "regret", 3), ("Доля эпизодов без решения", "defer", 3),
        ("Доля повторов позиций", "repeat_share", 3), ("Неравенство внимания (Джини)", "attention_gini", 3),
        ("Доля тактов с дефицитом внимания", "contention_share", 3), ("Процессорное время симуляции, мс", "runtime_ms", 2)]])

TXT["paired"] = tbl(["Метрика", "Аукцион − диспетчеризация", "Контрактная сеть − диспетчеризация"], [
    [lab, *[f"{dci(3.0, v, m, nd)}; {f(pr(3.0, v, m)['rel_diff_pct'], 1, True)} %" for v in ("auction", "cnp")]]
    for lab, m, nd in [("Время, такты", "ticks", 3), ("Всего сообщений", "total_msgs", 1),
                       ("Управляющие сообщения", "control_msgs", 1), ("Внимание на координацию", "coord_attention", 3),
                       ("Стоимость координации (κ = 0,1)", "coord_cost", 2), ("Потери качества", "regret", 4),
                       ("Доля без решения", "defer", 4), ("Доля повторов", "repeat_share", 4),
                       ("Конфликты, такты", "conflict_ticks", 3), ("Неравенство внимания (Джини)", "attention_gini", 4)]])

TXT["budgets"] = tbl(["B", "Показатель", "Диспетчеризация", "Аукцион Викри", "Контрактная сеть"], [
    [B, lab, *[mci(B, v, m, 1) for v in NAME]] for B in (1.5, 2.0, 3.0)
    for lab, m in (("Управляющих сообщений", "control_msgs"), ("Всего сообщений", "total_msgs"))])

# контр. сеть − аукцион считаем из ячеек CSV (разность по зёрнам не хранится, берём разность средних разностей)
rows = []
import numpy as np  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import analyze_lab2 as al  # noqa: E402
for B in (1.5, 2.0, 3.0):
    for lab, m in (("Управляющие сообщения", "control_msgs"), ("Всего сообщений", "total_msgs")):
        A, _ = al.cube(epi, "auction", m, B)
        Cn, _ = al.cube(epi, "cnp", m, B)
        e, lo, hi = al.boot_ci(Cn - A)
        rows.append([f(B, 1), lab, dci(B, "auction", m, 1), dci(B, "cnp", m, 1), f"{f(e, 1, True)} [{f(lo, 1, True)}; {f(hi, 1, True)}]"])
TXT["h12"] = tbl(["B", "Показатель", "Аукцион − диспетчеризация", "Контрактная сеть − диспетчеризация", "Контрактная сеть − аукцион"], rows)


import re  # noqa: E402
abl = {}
for line in open(os.path.join(RES, "ablation_wallet.txt"), encoding="utf-8"):
    mt = re.match(r"(\w+)\s+dispatch=([\d.]+) \| auction=([\d.]+) \(разность к dispatch ([+-][\d.]+) \[([+-][\d.]+); ([+-][\d.]+)\]\) \| "
                  r"auction_nolimit=([\d.]+) \(разность к dispatch ([+-][\d.]+) \[([+-][\d.]+); ([+-][\d.]+)\]\)", line)
    abl[mt.group(1)] = [float(x) for x in mt.groups()[1:]]
LAB = {"ticks": ("Время, такты", 3), "defer": ("Доля без решения", 3), "repeat_share": ("Доля повторов", 3),
       "coord_attention": ("Внимание на координацию", 3), "share_critic": ("Доля внимания у Критика", 3)}
def _d(x, lo, hi, nd): return f"{f(x, nd, True)} [{f(lo, nd, True)}; {f(hi, nd, True)}]"
TXT["abl"] = tbl(["Показатель", "Диспетчеризация (среднее)", "Аукцион без кошельков − диспетчеризация", "Аукцион с кошельками − диспетчеризация"],
                 [[LAB[m][0], f(v[0], LAB[m][1]), _d(v[6], v[7], v[8], LAB[m][1]), _d(v[2], v[3], v[4], LAB[m][1])] for m, v in abl.items()])
wallet_part = 100 * (1 - abl["repeat_share"][6] / abl["repeat_share"][2])
import hashlib  # noqa: E402
proto_hash = hashlib.sha256(open(os.path.join(ROOT, "experiments", "PROTOCOL.md"), "rb").read()).hexdigest()
logged = [l for l in open(os.path.join(RES, "run_log.txt"), encoding="utf-8") if "sha256" in l][0].split(":")[1].strip()
assert proto_hash == logged, "протокол изменён после прогона"

TXT["ctl"] = tbl(["Тип сообщения", "Диспетчеризация", "Аукцион Викри", "Контрактная сеть"], [
    [t, *[f(ctl.loc[v, t], 1) if t in ctl.columns else "0,0" for v in NAME]] for t in ["BID", "DIRECTIVE", "CFP", "AWARD", "PROPOSAL", "ACCEPT", "REJECT"]])

TXT["prof"] = tbl(["Профиль", "Показатель", "Диспетчеризация (среднее)", "Аукцион − диспетчеризация", "Контрактная сеть − диспетчеризация"], [
    [PNAME[p], lab, f(ppr(3.0, p, "auction", m)["control_mean"], nd), pdci(3.0, p, "auction", m, nd2), pdci(3.0, p, "cnp", m, nd2)]
    for p in PNAME for lab, m, nd, nd2 in (("Время, такты", "ticks", 2, 3), ("Доля без решения", "defer", 3, 3),
                                           ("Доля повторов", "repeat_share", 3, 3), ("Внимание на координацию", "coord_attention", 2, 3))])

inc = []
for B in (1.5, 2.0, 3.0):
    for lab, m, nd in (("Время, такты", "ticks", 3), ("Доля без решения", "defer", 3), ("Доля повторов", "repeat_share", 3),
                       ("Потери качества", "regret", 4)):
        inc.append([f(B, 1), lab, *[dci(B, v, m, nd) for v in ("auction@0.25", "auction", "auction@1.0")]])
TXT["inc"] = tbl(["B", "Показатель", "Доход 0,25", "Доход 0,5 (основной)", "Доход 1,0"], inc)

kr = []
for B in (1.5, 2.0, 3.0):
    for kk in (0.0, 0.05, 0.1, 0.25):
        s = kap[(kap.budget == B) & (kap.kappa == kk)].set_index("variant").coord_cost
        order = " < ".join(NAME[v] for v in sorted(NAME, key=lambda x: s[x]))
        kr.append([f(B, 1), f(kk, 2), f(s["dispatch"], 2), f(s["auction"], 2), f(s["cnp"], 2), order])
TXT["kap"] = tbl(["B", "κ", "Диспетчеризация", "Аукцион Викри", "Контрактная сеть", "Порядок по возрастанию"], kr)
TXT["cont"] = tbl(["B (единиц внимания на такт)", "Доля тактов с дефицитом внимания"], [[f(B, 1), f(cont[B], 3)] for B in cont])

# ---- сборка текста
md = open(os.path.join(ROOT, "docs", "lab2", "report_template.md"), encoding="utf-8").read()
vals = dict(
    n_ep=f"{len(epi):,}".replace(",", " "), content_d=f(content["dispatch"], 1), content_a=f(content["auction"], 1),
    content_c=f(content["cnp"], 1), sig_cells=sig_cells_txt or "нет", n_sig=len(sig_ticks),
    bid_auc=f(bid_auc, 1), bid_dis=f(bid_dis, 1), dir_dis=f(dir_dis, 1), resend=f(resend_dispatch, 1),
    kstar3=f(kstar[3.0], 4), kstar15=f(kstar[1.5], 4), kstar2=f(kstar[2.0], 4),
    h3=f"{f(h3['diff'], 3, True)} [{f(h3['ci_lo'], 3, True)}; {f(h3['ci_hi'], 3, True)}]",
    h3_d=f(h3["control_mean"], 3), h3_a=f(h3["control_mean"] + h3["diff"], 3),
    cont15=f(cont[1.5] * 100, 0), cont2=f(cont[2.0] * 100, 0), cont3=f(cont[3.0] * 100, 0),
    tk_a=dci(3.0, "auction", "ticks", 2), tk_a_rel=f(pr(3.0, "auction", "ticks")["rel_diff_pct"], 1, True),
    tk_c=dci(3.0, "cnp", "ticks", 3), df_a=dci(3.0, "auction", "defer", 3), rg_a=dci(3.0, "auction", "regret", 4),
    rg_a_rel=f(pr(3.0, "auction", "regret")["rel_diff_pct"], 1, True),
    ca_a=dci(3.0, "auction", "coord_attention", 2), ca_a_rel=f(pr(3.0, "auction", "coord_attention")["rel_diff_pct"], 1, True),
    ca_c=dci(3.0, "cnp", "coord_attention", 3), ca_c_rel=f(pr(3.0, "cnp", "coord_attention")["rel_diff_pct"], 1, True),
    cc_a=f(pr(3.0, "auction", "coord_cost")["rel_diff_pct"], 0), cc_c=f(pr(3.0, "cnp", "coord_cost")["rel_diff_pct"], 0),
    rum_tk=pdci(3.0, "ruminative", "auction", "ticks", 2), rum_df=pdci(3.0, "ruminative", "auction", "defer", 3),
    rum_ca=pdci(3.0, "ruminative", "auction", "coord_attention", 2),
    rum_tk_rel=f(100 * ppr(3.0, "ruminative", "auction", "ticks")["diff"] / ppr(3.0, "ruminative", "auction", "ticks")["control_mean"], 1, True),
    rum_ca_rel=f(100 * ppr(3.0, "ruminative", "auction", "coord_attention")["diff"] / ppr(3.0, "ruminative", "auction", "coord_attention")["control_mean"], 1, True),
    tot_d=f(mm(3.0, "dispatch", "total_msgs")[0], 1), tot_a=f(mm(3.0, "auction", "total_msgs")[0], 1),
    tot_c=f(mm(3.0, "cnp", "total_msgs")[0], 1), ctl_d=f(mm(3.0, "dispatch", "control_msgs")[0], 1),
    ctl_a=f(mm(3.0, "auction", "control_msgs")[0], 1), ctl_c=f(mm(3.0, "cnp", "control_msgs")[0], 1),
    proto_hash=proto_hash, wallet_part=f(wallet_part, 0), nonwallet_part=f(100 - wallet_part, 0),
    **{f"T_{k}": v for k, v in TXT.items()})
for k_, v_ in vals.items():
    md = md.replace("{{" + k_ + "}}", str(v_))
assert "{{" not in md, md[md.index("{{"):md.index("{{") + 60]
with open(os.path.join(ROOT, "docs", "lab2", "REPORT_LAB2.md"), "w", encoding="utf-8") as fh:
    fh.write(md)

# ---- DOCX
d = bd.new_doc()
bd.title_page(d, [("Теория многоагентных систем", 14, False), ("Лабораторная работа № 2", 16, True),
                  ("«Исследование механизмов распределения задач и координации»", 14, True),
                  ("Проект: «Модель внутреннего диалога при травматическом опыте»", 13, False), ("", 12, False),
                  ("Выполнила: Довгер Евгения, группа Б24-507", 12, False), ("2026", 12, False)])
bd.render(d, md)
os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
d.save(os.path.join(ROOT, "build", "Lab2_report.docx"))
print("ok", len(md.split()), "слов")
