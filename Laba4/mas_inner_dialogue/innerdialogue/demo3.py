"""Демонстрация лабораторной №3: одна серия эпизодов при пяти условиях рядом (HTML)."""
from __future__ import annotations
import html
from .engine import run_series3
from .lab3 import CONDITIONS, CONDITION_TITLES
from .profiles import AGENTS, PROFILES
from .world import SCENARIOS
from .demo import CSS, RU

PATH = {"consensus_margin": "согласие без переговоров", "timeout_no_consensus": "тупик, решения нет",
        "negotiated": "договорённость", "arbitrated": "арбитраж"}


def build(profile_key="ruminative", scenario_key="moderate_risk", seed=1, episodes=6, budget=3.0, path="demo_lab3.html"):
    out = [f"<!doctype html><meta charset=utf-8><title>Демонстрация лабораторной 3</title><style>{CSS}</style>",
           "<h1>Одна серия эпизодов при разных механизмах разрешения конфликтов</h1>",
           f"<p class=note>Профиль: {html.escape(PROFILES[profile_key].title)}; сценарий: {html.escape(SCENARIOS[scenario_key].title)}; "
           f"зерно серии {seed}; бюджет внимания {budget}; эпизодов в серии {episodes}. Агенты и их наблюдения одинаковы, "
           f"различаются только включённые механизмы. Это иллюстрация одной серии, а не результат исследования.</p>"]
    summary = []
    blocks = []
    for cond in CONDITIONS:
        rows = run_series3(profile_key, scenario_key, seed, episodes, cond, budget=budget)
        summary.append((cond, rows))
        body = []
        for r in rows:
            body.append(f"<tr><td class=n>{r['episode']}</td><td>{html.escape(str(r['decision']))}</td>"
                        f"<td>{PATH.get(r['reason_final'], r['reason_final'])}</td><td class=n>{r['ticks']}</td>"
                        f"<td class=n>{r['regret']:.3f}</td><td class=n>{r['welfare_egal']:.2f}</td>"
                        f"<td class=n>{r['repeat_viol']} / {r['dominance_viol']}</td><td class=n>{r['sanctions']}</td>"
                        f"<td>{', '.join(f'{RU[a]} {r[f'rep_{a}']:.2f}' for a in AGENTS)}</td></tr>")
        blocks.append(f"<h2>{CONDITION_TITLES[cond]}</h2><table><tr><th>Эпизод<th>Решение<th>Как принято<th>Тактов"
                      f"<th>Потери качества<th>Наименьшая полезность агента<th>Нарушения норм (повтор / внимание)<th>Санкций"
                      f"<th>Репутации в конце эпизода</tr>{''.join(body)}</table>")
    n = len(summary[0][1])
    out.append("<h2>Сводка по серии</h2><table><tr><th>Условие<th>Эпизодов без решения<th>Среднее время<th>Средние потери качества"
               "<th>Нарушений норм на эпизод<th>Санкций на эпизод</tr>")
    for cond, rows in summary:
        m = lambda k: sum(r[k] for r in rows) / n
        out.append(f"<tr><td>{CONDITION_TITLES[cond]}<td class=n>{int(sum(r['defer'] for r in rows))} из {n}<td class=n>{m('ticks'):.1f}"
                   f"<td class=n>{m('regret'):.3f}<td class=n>{(m('repeat_viol') + m('dominance_viol')):.1f}<td class=n>{m('sanctions'):.1f}</tr>")
    out.append("</table>")
    out += blocks
    out.append("<p class=small>Нарушения норм: повтор позиции без новых оснований и доля внимания выше порога в окне. "
               "Репутация — по бета-модели, 0,5 — нейтральная.</p>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    return path
