"""Formule par place réutilisable (voir positionnel.py pour la validation)."""
import numpy as np, pandas as pd
from model import LogitConditionnel
X = ["score", "log_p_marche", "mouvement", "log_sp_part", "sp_sur_sg", "dsq_pop", "q_pop"]

def ajuster_positions(c: pd.DataFrame, cols=X):
    c = c.sort_values(["course_id", "num"]).reset_index(drop=True); ms = []
    for r in range(1, 6):
        ok = c.groupby("course_id")["place_num"].transform(lambda s: (s == r).sum() == 1)
        d = c[ok & ~(c.place_num < r)]
        ms.append(LogitConditionnel(l2=0.01).fit(d[cols].to_numpy(), d["course_id"], (d.place_num == r).to_numpy()))
    return ms

def utilites(ms, g, cols=X):
    return np.vstack([m.utilite(g[cols].to_numpy()) for m in ms])

def simuler_arrivees(U, n=100_000, rng=np.random.default_rng(0)):
    """Tire n arrivées (indices des 5 premiers) selon le Plackett-Luce par place."""
    k = U.shape[1]; res = np.full((n, 5), -1); pris = np.zeros((n, k), bool)
    for r in range(min(5, k)):
        g = U[r][None, :] + rng.gumbel(size=(n, k)); g[pris] = -np.inf
        i = g.argmax(1); res[:, r] = i; pris[np.arange(n), i] = True
    return res
