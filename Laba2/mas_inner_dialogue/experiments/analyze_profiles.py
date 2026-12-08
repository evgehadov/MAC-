"""Дополнительный анализ: парные разности по профилям (усреднение по трём сценариям). Поисковый, не из протокола."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_lab2 import cube, boot_ci, RES, METRICS  # noqa: E402

df = pd.read_csv(os.path.join(RES, "lab2_episodes.csv"))
rows = []
for B in (3.0, 2.0, 1.5):
    for pr in sorted(df.profile.unique()):
        sub = df[df.profile == pr]
        for v in ("auction", "cnp"):
            for m in ("ticks", "defer", "regret", "coord_attention", "repeat_share", "total_msgs", "control_msgs"):
                A, _ = cube(sub, v, m, B); C0, _ = cube(sub, "dispatch", m, B)
                est, lo, hi = boot_ci(A - C0)
                rows.append(dict(budget=B, profile=pr, contrast=f"{v} - dispatch", metric=m, diff=est, ci_lo=lo,
                                 ci_hi=hi, control_mean=C0.mean()))
t = pd.DataFrame(rows)
t.to_csv(os.path.join(RES, "table_profile_paired.csv"), index=False)
x = t[(t.budget == 3.0) & t.metric.isin(["ticks", "defer", "repeat_share", "coord_attention"])]
print(x.round(4).to_string())
