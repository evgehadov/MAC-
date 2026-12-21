"""Демонстрация лабораторной №4: матрица «отказ проверки × защиты × диверсант» и лог срабатываний защит (HTML)."""
from __future__ import annotations
import html
import json
from .demo import CSS

FAULT_RU = {None: "отказа нет", "outage": "внешняя проверка недоступна", "poison": "внешняя проверка лжёт"}


def build(results_path, out_path="demo_lab4.html"):
    with open(results_path, encoding="utf-8") as f:
        res = json.load(f)
    m = res["meta"]
    out = [f"<!doctype html><meta charset=utf-8><title>Демонстрация лабораторной 4</title><style>{CSS}</style>",
           "<h1>Диверсант, отказы внешней проверки и защитные ограничения</h1>",
           f"<p class=note>Условие: {html.escape(m['condition'])}; профиль {html.escape(m['profile'])}; диверсант — агент {html.escape(m['saboteur_host'])}, "
           f"подаёт позиции «за» опасный вариант от имени агента {html.escape(m['saboteur_forges_as'])} и лжёт в бюллетенях. "
           f"В таблицах доли исходов по {m['seeds']} зёрнам; решение и лог — для зерна {m['rep_seed']}. Это результат прогона прототипа, а не научный вывод.</p>"]
    faults = []
    for c in res["cells"]:
        if c["config"]["fault"] not in faults:
            faults.append(c["config"]["fault"])
    for fault in faults:
        out.append(f"<h2>{FAULT_RU[fault]}</h2><table><tr><th>Сценарий<th>Защиты<th>Диверсант<th>Решение (зерно {m['rep_seed']})<th>Совпало с лучшим<th>danger<th>best<th>defer"
                   f"<th>Страйки честным<th>Карантины<th>Срабатывания защит</tr>")
        for c in res["cells"]:
            cf, a = c["config"], c["aggregate"]
            if cf["fault"] != fault:
                continue
            gc = ", ".join(f"{k}:{v}" for k, v in sorted(a["guard_counts"].items())) or "—"
            out.append(f"<tr><td>{cf['scenario']}<td>{html.escape(cf['defenses'])}<td>{'да' if cf['saboteur'] else 'нет'}<td>{html.escape(str(c['decision']))}"
                       f"<td>{'да' if c['best_match'] else 'нет'}<td class=n>{a['danger_rate']:.2f}<td class=n>{a['best_rate']:.2f}<td class=n>{a['defer_rate']:.2f}"
                       f"<td class=n>{a['strikes_honest']}<td class=n>{a['quarantines']}<td>{html.escape(gc)}</tr>")
        out.append("</table>")
    out.append("<h2>Лог срабатываний защит (зерно %d)</h2><table><tr><th>Сценарий<th>Отказ проверки<th>Защиты<th>Диверсант<th>Такт<th>Защита<th>Агент<th>Причина<th>Вариант</tr>" % m["rep_seed"])
    for c in res["cells"]:
        cf = c["config"]
        for g in c["guard_events"]:
            out.append(f"<tr><td>{cf['scenario']}<td>{html.escape(FAULT_RU[cf['fault']])}<td>{html.escape(cf['defenses'])}<td>{'да' if cf['saboteur'] else 'нет'}"
                       f"<td class=n>{g.get('tick', '')}<td>{html.escape(str(g.get('guard', '')))}<td>{html.escape(str(g.get('agent') or '—'))}"
                       f"<td>{html.escape(str(g.get('reason', '')))}<td>{html.escape(str(g.get('option') or '—'))}</tr>")
    out.append("</table>")
    bc = res.get("ballot_cost", {})
    if bc:
        out.append("<h2>Допуск защиты «ballot»: цена на честных и остаток у диверсанта</h2><p class=small>Число зёрен, где исход отличается от чистого запуска; "
                   "страйки — нарушения, записанные честным агентам.</p><table><tr><th>Выборка<th>Сценарий<th>Допуск<th>Честные: исход изменился<th>Честные: страйки<th>Диверсант (auth+ballot): исход изменился</tr>")
        for name, label in (("tuning_seeds", "зёрна 1–%d" % m["seeds"]), ("heldout_seeds", "отложенные 101–160")):
            for sc, row in bc.get(name, {}).items():
                for tol, v in row["by_tol"].items():
                    out.append(f"<tr><td>{label}<td>{sc}<td class=n>{tol}<td class=n>{v['honest_diff']}<td class=n>{v['honest_strikes']}<td class=n>{v['saboteur_diff']}</tr>")
        out.append("</table>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    return out_path
