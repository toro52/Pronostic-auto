"""« Formule d'ordre d'arrivée » évoluée : Plackett-Luce à coefficients propres à chaque place.

Harville suppose que le même score sert pour la 1re, la 2e… la 5e place. Stern corrige avec un seul
exposant par place. Ici, pour chaque place r = 1..5, un logit conditionnel distinct apprend sur la
période de calibration (parmi les chevaux encore non classés) le poids de chaque information :
score du modèle, cote, mouvement de cote, masses d'enjeux (placé vs gagnant, 2sur4, quinté), presse.
Usage : python positionnel.py VARIANTE [avec_presse]"""
import sys
import numpy as np, pandas as pd
from model import LogitConditionnel, _debuts
import quinte

v = sys.argv[1]; presse = len(sys.argv) > 2
feat = pd.read_parquet("data/features.parquet", columns=["course_id", "num", "log_p_marche", "mouvement"])
mas = pd.read_parquet("data/masses.parquet")
def prep(p):
    p = p.merge(feat, on=["course_id", "num"], how="left").merge(mas, on=["course_id", "num"], how="left")
    p["log_sp_part"] = np.log(p["sp_part"])
    p["log_p_modele"] = np.log(p["p_modele"].clip(1e-6))
    if presse:
        c = pd.read_parquet("data/consensus.parquet")
        p = p.merge(c, on=["course_id", "num"], how="left")
        p = p[p.course_id.isin(c.course_id)]
        p[["presse_score", "presse_cite", "presse_1er"]] = p[["presse_score", "presse_cite", "presse_1er"]].fillna(0); p["presse_rang_pmu"] = p["presse_rang_pmu"].fillna(9)
    return p.sort_values(["course_id", "num"]).reset_index(drop=True)
cal, te = prep(pd.read_parquet(f"data/exp_{v}_calib.parquet")), prep(pd.read_parquet(f"data/exp_{v}_pred.parquet"))
if presse:  # consensus disponible seulement depuis juillet 2026 : calibration juil.-août, test sept.-oct.
    tout = te[te.fold == "2026-07-01"]
    cal, te = tout[tout.date < "2026-09-01"], tout[tout.date >= "2026-09-01"]
    if len(sys.argv) > 3: presse = False  # même découpage, sans la presse (comparaison équitable)
X = ["score", "log_p_marche", "mouvement", "log_sp_part", "sp_sur_sg", "dsq_pop", "q_pop"]
if presse: X += ["presse_score", "presse_cite", "presse_1er", "presse_rang_pmu"]

def fit_positions(c, cols):
    ms = []
    for r in range(1, 6):
        ok = c.groupby("course_id")["place_num"].transform(lambda s: (s == r).sum() == 1)
        d = c[ok & ~(c.place_num < r)]
        ms.append(LogitConditionnel(l2=0.01).fit(d[cols].to_numpy(), d["course_id"], (d.place_num == r).to_numpy()))
    return ms

rng = np.random.default_rng(0)
def simuler(U, n=3000):
    """U : (5, k) utilités par place → P(top5) par cheval, et P(gagnant)."""
    k = U.shape[1]; pris = np.zeros((n, k), bool); top = np.zeros(k)
    for r in range(min(5, k)):
        g = U[r][None, :] + rng.gumbel(size=(n, k)); g[pris] = -np.inf
        i = g.argmax(1); pris[np.arange(n), i] = True
    return pris.mean(0)

def ll_ordre(U, pl):
    ll = 0.0; rest = np.ones(len(pl), bool)
    for r in range(1, 6):
        j = np.flatnonzero(pl == r)
        if len(j) != 1: return np.nan
        u = U[r - 1][rest]; ll += U[r - 1][j[0]] - (np.log(np.exp(u - u.max()).sum()) + u.max())
        rest[j[0]] = False
    return ll

def stern_U(p, l2, l3):
    lp = np.log(np.clip(p, 1e-9, 1)); return np.vstack([lp, l2 * lp, l3 * lp, l3 * lp, l3 * lp])

res = []
for fold in sorted(te.fold.unique()):
    c, t = cal[cal.fold == fold], te[te.fold == fold].copy()
    ms = fit_positions(c, X)
    lm = fit_positions(c, ["log_p_marche"])  # marché seul, avec coefficients par place (Stern « marché »)
    for cid, g in t.groupby("course_id", sort=False):
        if len(g) < 8: continue
        pl = g.place_num.to_numpy()
        U = {"marché (Harville)": stern_U(g.p_marche.to_numpy(), 1, 1),
             "marché (par place)": np.vstack([m.utilite(g[["log_p_marche"]].to_numpy()) for m in lm]),
             "modèle + Stern": stern_U(g.p_modele.to_numpy(), g.lam2.iloc[0], g.lam3.iloc[0]),
             "formule par place": np.vstack([m.utilite(g[X].to_numpy()) for m in ms])}
        for nom, u in U.items():
            pt5 = simuler(u)
            res.append(dict(course_id=cid, date=g.date.iloc[0], methode=nom, ll=ll_ordre(u, pl),
                            **{f"pt5_{n}": x for n, x in zip(g.num.astype(int), pt5)}))
    print(fold, "coef 1re place :", dict(zip(X, ms[0].beta.round(3))), "| 5e :", dict(zip(X, ms[4].beta.round(3))), flush=True)
r = pd.DataFrame(res)
# P(top5) → colonnes par cheval pour l'évaluation des combinaisons
long = r.melt(id_vars=["course_id", "date", "methode", "ll"], var_name="k", value_name="pt5").dropna(subset=["pt5"])
long["num"] = long.k.str[4:].astype(int)
long = long.merge(te[["course_id", "num", "place_num"]], on=["course_id", "num"])
tq = quinte.table_quinte(pd.read_parquet("data/rapports.parquet"))
out = []
for meth, d in long.groupby("methode"):
    piv = d[["course_id", "date", "num", "pt5"]]
    # réussite sur toutes les courses de 8 partants et plus
    hits = {n: [] for n in (5, 6, 7, 8)}; trouv = []
    for cid, g in d.groupby("course_id"):
        top5 = set(g.num[g.place_num <= 5]); 
        if len(top5) != 5: continue
        o = g.sort_values("pt5", ascending=False).num.tolist()
        trouv.append(len(top5 & set(o[:5])))
        for n in hits: hits[n].append(top5 <= set(o[:n]))
    q = quinte.resume(quinte.evaluer(piv.rename(columns={"pt5": "s"}), tq, "s"))
    out.append(dict(methode=meth, courses=len(trouv), ll_ordre_top5=-r[r.methode == meth].ll.mean(),
                    trouves_sur5=np.mean(trouv), **{f"desordre_N{n}": np.mean(h) for n, h in hits.items()},
                    quinte_courses=int(q.courses.iloc[0]), **{f"quinte_N{n}": x for n, x in zip(q.N, q.desordre)},
                    **{f"quinte_roi_N{n}": x for n, x in zip(q.N, q.roi)}))
o = pd.DataFrame(out).set_index("methode").T
print(o.round(4).to_string())
o.to_csv(f"data/positionnel_{v}{'_presse' if presse else ''}.csv")
