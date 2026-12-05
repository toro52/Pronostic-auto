"""Rejoue l'outil quinté sur tous les quintés d'une période (modèle appris avant la période)."""
import sys
from math import comb
import numpy as np, pandas as pd
from positionnel_lib import ajuster_positions, utilites, simuler_arrivees, X
import quinte
deb, fin, fold = sys.argv[1], sys.argv[2], sys.argv[3]
feat = pd.read_parquet("data/features.parquet", columns=["course_id", "num", "log_p_marche", "mouvement"])
mas = pd.read_parquet("data/masses.parquet")
def prep(p):
    p = p[p.fold == fold].merge(feat, on=["course_id", "num"], how="left").merge(mas, on=["course_id", "num"], how="left")
    p["log_sp_part"] = np.log(p["sp_part"]); return p.sort_values(["course_id", "num"]).reset_index(drop=True)
cal, te = prep(pd.read_parquet("data/exp_v3_calib.parquet")), prep(pd.read_parquet("data/exp_v3_pred.parquet"))
pos = ajuster_positions(cal)
rap = pd.read_parquet("data/rapports.parquet"); tq = quinte.table_quinte(rap)
te = te[(te.date >= deb) & (te.date <= fin) & te.course_id.isin(tq)]
L = []
for cid, g in te.groupby("course_id"):
    arr = simuler_arrivees(utilites(pos, g), n=50_000); nums = g.num.astype(int).to_numpy()
    pt5 = np.array([(arr == i).any(1).mean() for i in range(len(g))])
    ordre = list(nums[np.argsort(-pt5)])
    a = g.sort_values("place_num").num.astype(int).tolist()[:5]
    row = dict(date=cid[:10], course=cid[11:], arrivee="-".join(map(str, a)), top8="-".join(map(str, ordre[:8])),
               rang_des_5=",".join(str(ordre.index(x) + 1) for x in a))
    t = tq[cid]
    for n in (5, 6, 7, 8):
        s = set(ordre[:n]); from itertools import combinations
        combis = [tuple(ordre[:5])] if n == 5 else list(combinations(ordre[:n], 5))
        row[f"Q{n}"] = set(a) <= s; row[f"gain{n}"] = sum(quinte.gain(c, t) for c in combis); row[f"mise{n}"] = len(combis)
        row[f"T{n}"] = set(a[:3]) <= s; row[f"Qa{n}"] = set(a[:4]) <= s
    row["2sur4_top2"] = len(set(ordre[:2]) & set(a[:4])) == 2
    row["div_desordre"] = t["des"][1] if t["des"] else np.nan
    L.append(row)
r = pd.DataFrame(L); r.to_csv(f"data/test_{deb}_{fin}.csv", index=False)
print(r[["date", "course", "arrivee", "top8", "rang_des_5", "Q8", "div_desordre"]].to_string(index=False))
print(f"\n{len(r)} quintés")
for n in (5, 6, 7, 8):
    print(f"champ {n} ({comb(n,5)} comb.) : quinté désordre {r[f'Q{n}'].mean():.0%} ({r[f'Q{n}'].sum()}), quarté désordre {r[f'Qa{n}'].mean():.0%}, "
          f"tiercé désordre {r[f'T{n}'].mean():.0%} | mises {r[f'mise{n}'].sum()} €, gains quinté+ {r[f'gain{n}'].sum():.0f} €, ROI {r[f'gain{n}'].sum()/r[f'mise{n}'].sum()-1:+.0%}")
print(f"2 sur 4 avec les 2 premiers : {r['2sur4_top2'].mean():.0%}")
