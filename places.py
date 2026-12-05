"""Simple placé « valeur » : P(top 3) du modèle (Stern) comparée à celle du marché (Stern sur les cotes)."""
import sys, numpy as np, pandas as pd
from backtest import table_rapports
marche = sys.argv[1]; l2, l3 = float(sys.argv[2]), float(sys.argv[3])
p = pd.read_parquet(f"data/pred_test_{marche}.parquet"); rap = pd.read_parquet("data/rapports.parquet")
tab = table_rapports(rap)
rng = np.random.default_rng(0)
def p_top3(q, n_sim=4000):
    """P(top 3) par simulation Plackett-Luce avec exposants λ (Stern discount)."""
    q = np.clip(q, 1e-9, 1); k = len(q); cnt = np.zeros(k)
    for lam in (1.0, l2, l3):
        pass
    w = [q, q**l2, q**l3]
    for _ in range(1):
        pris = np.zeros((n_sim, k), bool)
        for r in range(3):
            ww = np.where(pris, 0, w[r]); ww = ww / ww.sum(1, keepdims=True)
            u = rng.random((n_sim, 1)); idx = (ww.cumsum(1) < u).sum(1).clip(max=k-1)
            pris[np.arange(n_sim), idx] = True
        cnt = pris.mean(0)
    return cnt
rows = []
for cid, c in p.groupby("course_id", sort=False):
    if len(c) < 8 or (cid, "SIMPLE_PLACE") not in tab: continue
    pm, pk = p_top3(c.p_modele.to_numpy()), p_top3(c.p_marche.to_numpy())
    t = tab[(cid, "SIMPLE_PLACE")]
    for (_, h), a, b in zip(c.iterrows(), pm, pk):
        rows.append((h.date, a, b, t.get((int(h.num),), 0.0), h.cote))
d = pd.DataFrame(rows, columns=["date", "pm", "pk", "div", "cote"])
print(f"marché {marche}")
print("| ratio P_modèle/P_marché > | filtre cote | Paris | ROI | IC95 |\n|---|---|---|---|---|")
for s in (1.1, 1.2, 1.3, 1.5):
    for cmax in (10, 1000):
        b = d[(d.pm / d.pk > s) & (d.cote <= cmax) & (d.pm > 0.2)]
        if len(b) < 50: continue
        g = b.groupby("date").agg(m=("div", "size"), r=("div", "sum")); ix = np.arange(len(g))
        bo = [(g.r.iloc[x].sum() / g.m.iloc[x].sum()) - 1 for x in (rng.choice(ix, len(ix)) for _ in range(1000))]
        print(f"| {s} | ≤{cmax} | {len(b)} | {b['div'].mean()-1:+.1%} | [{np.percentile(bo,2.5):+.1%}, {np.percentile(bo,97.5):+.1%}] |")
