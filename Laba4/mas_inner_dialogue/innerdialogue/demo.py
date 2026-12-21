"""Демонстрационная HTML-страница: один и тот же эпизод под тремя механизмами распределения внимания."""
from __future__ import annotations
import html
from .engine import run_episode, summarize
from .mechanisms import MECHANISMS
from .messages import Perf, Status
from .profiles import AGENTS, get_profile
from .world import SCENARIOS

RU = {"critic": "Критик", "guardian": "Опекун", "explorer": "Исследователь", "rationalizer": "Рационализатор",
      "memory": "Память", "ego": "Эго", "env": "Среда"}
CSS = """
:root{--bg:#fff;--fg:#1c1c1c;--mut:#666;--line:#d0d0d0;--head:#eee}
@media (prefers-color-scheme:dark){:root{--bg:#1b1b1b;--fg:#e6e6e6;--mut:#a0a0a0;--line:#444;--head:#2a2a2a}}
body{background:var(--bg);color:var(--fg);font:14px/1.45 "DejaVu Sans",Arial,sans-serif;margin:24px;max-width:1200px}
h1{font-size:20px}h2{font-size:16px;margin-top:28px}p.note{color:var(--mut)}
table{border-collapse:collapse;width:100%;margin:8px 0 18px}th,td{border:1px solid var(--line);padding:4px 8px;text-align:left;vertical-align:top}
th{background:var(--head)}td.n{text-align:right}.small{font-size:12px;color:var(--mut)}
"""


def _tick_rows(res):
    k = res["kernel"]
    by_tick = {}
    for m in k.msgs.values():
        if m.granted_tick is not None and m.sender != "env" and m.perf not in (Perf.DECIDE, Perf.SITUATION):
            by_tick.setdefault(m.granted_tick, []).append(m)
    alloc = {e["tick"]: e for e in k.events if e["kind"] == "allocate"}
    rows = []
    for s in res["snapshots"]:
        t = s["tick"]
        got = "<br>".join(f"{RU[m.sender]}: {m.perf.value}" + (f" {m.option}" if m.option else "")
                          + (f" ({m.strength:.2f})" if m.perf in (Perf.PROPOSE, Perf.OBJECT) else "")
                          for m in by_tick.get(t, [])) or "—"
        a = alloc.get(t, {})
        extra = ""
        if "price" in a:
            extra = f"цена {a['price']:.2f}; ставок {len(a['bids'])}; мест {a['slots']}"
        elif "rounds" in a:
            extra = f"раундов {len(a['rounds'])}"
        elif "ranking" in a:
            extra = f"заявок в очереди {len(a['ranking'])}"
        ctl = ", ".join(f"{k_} {v}" for k_, v in sorted(s["control"].items())) or "—"
        conf = ",".join(s["open_conflicts"]) or "—"
        rows.append(f"<tr><td class=n>{t}</td><td>{got}</td><td>{html.escape(extra)}</td><td>{ctl}</td>"
                    f"<td>{conf}</td><td class=n>{s['arousal']:.2f}</td></tr>")
    return "\n".join(rows)


def build(profile_key="ruminative", scenario_key="moderate_risk", seed=1, budget=3.0, path="demo.html"):
    prof = get_profile(profile_key, budget=budget)
    runs = {m: run_episode(prof, SCENARIOS[scenario_key], seed, mechanism=m) for m in MECHANISMS}
    sums = {m: summarize(r) for m, r in runs.items()}
    out = [f"<!doctype html><meta charset=utf-8><title>Демонстрация механизмов</title><style>{CSS}</style>",
           "<h1>Один эпизод — три механизма распределения внимания</h1>",
           f"<p class=note>Профиль: {html.escape(prof.title)}; сценарий: {html.escape(SCENARIOS[scenario_key].title)}; "
           f"зерно {seed}; бюджет внимания {budget}. Агенты и их наблюдения одинаковы, различается только способ "
           f"распределения внимания. Это иллюстрация одного прогона, а не результат исследования.</p>",
           "<h2>Сводка</h2><table><tr><th>Механизм<th>Решение<th>Тактов<th>Всего сообщений<th>Управляющих<th>"
           "Внимание на координацию<th>Потери качества</tr>"]
    for m, s in sums.items():
        ctl = ", ".join(f"{k} {v}" for k, v in sorted(s["control_by_type"].items()))
        out.append(f"<tr><td>{MECHANISMS[m].title}<td>{s['decision']} ({s['reason']})<td class=n>{s['ticks']}"
                   f"<td class=n>{s['total_msgs']}<td>{s['control_msgs']} ({ctl})<td class=n>{s['coord_attention']:.1f}"
                   f"<td class=n>{s['regret']:.3f}</tr>")
    out.append("</table>")
    for m, r in runs.items():
        out.append(f"<h2>{MECHANISMS[m].title}</h2><table><tr><th>Такт<th>Получили внимание<th>Работа механизма<th>"
                   f"Управляющие сообщения<th>Открытые конфликты<th>Возбуждение</tr>{_tick_rows(r)}</table>")
    out.append("<p class=small>Позиции: PROPOSE — за вариант, OBJECT — против; в скобках сила позиции. "
               "BID — заявка или ставка, CFP — объявление, AWARD — присуждение, PROPOSAL — предложение исполнителя, "
               "ACCEPT и REJECT — принятие и отказ, DIRECTIVE — указание диспетчера.</p>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    return path
