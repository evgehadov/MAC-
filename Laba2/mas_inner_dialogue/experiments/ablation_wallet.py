"""Пост-фактум проверка объяснения (не из протокола): аукцион без ограничения кошельков.
Профиль «повторяющегося мышления», B = 3,0, зёрна 1..300, три сценария. Запуск: python experiments/ablation_wallet.py"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from innerdialogue.engine import run_episode, summarize
from innerdialogue.profiles import get_profile
from innerdialogue.world import SCENARIOS
import analyze_lab2 as al

prof = get_profile("ruminative", budget=3.0)
variants = {"dispatch": ("dispatch", {}), "auction": ("auction", {}),
            "auction_nolimit": ("auction", {"income": 1e6, "start": 1e6, "cap": 1e9})}
rows = []
for name, (mech, params) in variants.items():
    for sc in SCENARIOS:
        for seed in range(1, 301):
            s = summarize(run_episode(prof, SCENARIOS[sc], seed, mechanism=mech, mech_params=params))
            rows.append(dict(variant=name, scenario=sc, seed=seed, ticks=s["ticks"], defer=s["defer"],
                             repeat_share=s["repeat_share"], coord_attention=s["coord_attention"],
                             share_critic=s["attention_share"]["critic"]))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(al.RES, "ablation_wallet.csv"), index=False)
out = []
for m in ("ticks", "defer", "repeat_share", "coord_attention", "share_critic"):
    base = df[df.variant == "dispatch"].pivot_table(index="scenario", columns="seed", values=m).sort_index().values
    line = f"{m:16s} dispatch={base.mean():.4f}"
    for v in ("auction", "auction_nolimit"):
        X = df[df.variant == v].pivot_table(index="scenario", columns="seed", values=m).sort_index().values
        e, lo, hi = al.boot_ci(X - base)
        line += f" | {v}={X.mean():.4f} (разность к dispatch {e:+.4f} [{lo:+.4f}; {hi:+.4f}])"
    out.append(line); print(line)
open(os.path.join(al.RES, "ablation_wallet.txt"), "w", encoding="utf-8").write("\n".join(out))
