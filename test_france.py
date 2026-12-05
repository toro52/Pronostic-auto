"""Outil (formule par place) rejoué sur toutes les courses françaises de 8 partants et plus, 2025-2026,
comparé aux cotes seules (Harville). Réussite par discipline et par pari, selon le nombre de chevaux pris."""
import numpy as np, pandas as pd
from positionnel_lib import ajuster_positions, utilites, simuler_arrivees, X
feat = pd.read_parquet("data/features.parquet", columns=["course_id", "num", "log_p_marche", "mouvement"])
mas = pd.read_parquet("data/masses.parquet")
def prep(p):
    p = p.merge(feat, on=["course_id", "num"], how="left").merge(mas, on=["course_id", "num"], how="left")
    p["log_sp_part"] = np.log(p["sp_part"]); return p.sort_values(["course_id", "num"]).reset_index(drop=True)
cal, te = prep(pd.read_parquet("data/exp_v3_calib.parquet")), prep(pd.read_parquet("data/exp_v3_pred.parquet"))
L = []
for fold in sorted(te.fold.unique()):
    pos = ajuster_positions(cal[cal.fold == fold])
    for cid, g in te[te.fold == fold].groupby("course_id"):
        if len(g) < 8: continue
        a = g.sort_values("place_num").num.astype(int).tolist()[:5]
        if g.place_num.le(5).sum() < 5: continue
        nums = g.num.astype(int).to_numpy()
        arr = simuler_arrivees(utilites(pos, g), n=4000)
        pt5 = np.array([(arr == i).any(1).mean() for i in range(len(g))])
        for meth, ordre in (("outil", list(nums[np.argsort(-pt5)])), ("cotes", list(nums[np.argsort(-g.p_marche.to_numpy())]))):
            r = dict(course_id=cid, spe=g.specialite.iloc[0], meth=meth, nb=len(g))
            for n in range(2, 9):
                s = set(ordre[:n])
                r[f"t{n}"] = set(a[:3]) <= s; r[f"q4_{n}"] = set(a[:4]) <= s; r[f"q5_{n}"] = set(a) <= s
                r[f"d24_{n}"] = len(set(a[:4]) & s) >= 2 if n == 2 else np.nan
                r[f"cp_{n}"] = len(set(a[:3]) & s) >= 2 if n == 2 else np.nan
            r["sg1"] = ordre[0] == a[0]; r["sp1"] = ordre[0] in a[:3]
            L.append(r)
    print(fold, flush=True)
r = pd.DataFrame(L); r.to_parquet("data/test_france.parquet")
def tab(d):
    o = d.groupby("meth").agg(courses=("sg1", "size"), gagnant_1er=("sg1", "mean"), place_1er=("sp1", "mean"),
        couple_place_2=("cp_2", "mean"), deux_sur_4_2=("d24_2", "mean"), tierce_3=("t3", "mean"), tierce_5=("t5", "mean"),
        quarte_4=("q4_4", "mean"), quarte_6=("q4_6", "mean"), quinte_5=("q5_5", "mean"), quinte_7=("q5_7", "mean"), quinte_8=("q5_8", "mean"))
    return o
print("\n## Toutes courses françaises\n", (tab(r).T * 1).round(3).to_string())
for s, d in r.groupby("spe"):
    print(f"\n## {s}\n", tab(d).T.round(3).to_string())
