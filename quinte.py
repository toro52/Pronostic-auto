"""Évaluation spécifique Quinté+ : réussite (ordre, désordre, bonus) et ROI réel aux rapports définitifs.

Stratégies par course quinté, chevaux classés par probabilité décroissante d'une colonne :
- « 1 combinaison » : les 5 premiers, dans l'ordre de probabilité
- « champ réduit N » : toutes les combinaisons de 5 parmi les N premiers (C(N,5) mises de 1 €)
"""
from __future__ import annotations
import re
from itertools import combinations
import numpy as np
import pandas as pd

def _n(s): return tuple(int(x) for x in re.findall(r"\d+", str(s)))

def table_quinte(rap: pd.DataFrame) -> dict:
    q = rap[rap.type_pari.isin(["QUINTE_PLUS", "E_QUINTE_PLUS"])]
    out = {}
    for r in q.itertuples():
        t = out.setdefault(r.course_id, {"ordre": None, "des": None, "b4": {}, "b3": {}})
        div = float(r.dividende_1e) / 100 if pd.notna(r.dividende_1e) else 0.0
        lib = str(r.libelle).lower()
        if r.type_pari.startswith("E_") and t["ordre"] is not None and "ordre" in lib: continue
        if "ordre" in lib and "désordre" not in lib and "desordre" not in lib:
            t["ordre"] = (_n(r.combinaison), div)
        elif "sordre" in lib:
            t["des"] = (frozenset(_n(r.combinaison)), div)
        elif "bonus 4" in lib:
            t["b4"][frozenset(_n(r.combinaison))] = div
        elif "bonus 3" in lib:
            t["b3"][frozenset(_n(r.combinaison))] = div
    return out

def gain(combi: tuple, t: dict) -> float:
    s = frozenset(combi)
    if t["ordre"] and tuple(combi) == t["ordre"][0]: return t["ordre"][1]
    if t["des"] and s == t["des"][0]: return t["des"][1]
    for k, v in t["b4"].items():
        if k <= s: return v
    for k, v in t["b3"].items():
        if k <= s: return v
    return 0.0

def evaluer(pred: pd.DataFrame, tq: dict, col: str, champs=(5, 6, 7, 8)) -> pd.DataFrame:
    lignes = []
    for cid, c in pred[pred.course_id.isin(tq.keys())].groupby("course_id"):
        t = tq[cid]
        if not t["des"]: continue
        nums = c.sort_values(col, ascending=False)["num"].astype(int).tolist()
        top5 = t["des"][0]
        for n in champs:
            pick = nums[:n]
            combis = [tuple(x) for x in combinations(pick, 5)]
            if n == 5: combis = [tuple(pick)]
            g = sum(gain(x, t) for x in combis)
            lignes.append(dict(course_id=cid, date=c["date"].iloc[0], N=n, mises=len(combis), gains=g,
                               ordre=int(n == 5 and t["ordre"] and tuple(pick) == t["ordre"][0]),
                               desordre=int(top5 <= set(pick)),
                               nb_dans_top5=len(top5 & set(nums[:5]))))
    return pd.DataFrame(lignes)

def resume(df: pd.DataFrame, rng=np.random.default_rng(0)) -> pd.DataFrame:
    out = []
    for n, d in df.groupby("N"):
        g = d.groupby("date")[["mises", "gains"]].sum(); ix = np.arange(len(g))
        bo = [g.gains.iloc[x].sum() / g.mises.iloc[x].sum() - 1 for x in (rng.choice(ix, len(ix)) for _ in range(1000))]
        out.append(dict(N=n, courses=len(d), mise_par_course=d.mises.mean(),
                        ordre=d.ordre.mean() if n == 5 else np.nan, desordre=d.desordre.mean(),
                        chevaux_du_top5_trouves=d.nb_dans_top5.mean(),
                        roi=d.gains.sum() / d.mises.sum() - 1,
                        roi_ic95=f"[{np.percentile(bo, 2.5):+.0%}, {np.percentile(bo, 97.5):+.0%}]"))
    return pd.DataFrame(out)

if __name__ == "__main__":
    import sys
    pred = pd.read_parquet(sys.argv[1]); rap = pd.read_parquet("data/rapports.parquet")
    tq = table_quinte(rap)
    for col in sys.argv[2:]:
        print(f"\n### {col}"); print(resume(evaluer(pred, tq, col)).round(3).to_string(index=False))
