"""Validation glissante (walk-forward) : plusieurs périodes de test successives, toujours apprises sur le passé.
python experience.py VARIANTE [VARIANTE...]   (variantes : v2, v3, v3m)
Résultats : data/exp_<variante>_pred.parquet (prédictions de test) et tableau récapitulatif."""
import sys, time
import numpy as np, pandas as pd
from pathlib import Path
from features import construire
from model import ModeleHippique
import quinte

V3 = ["log_alloc", "hv", "pen", "alloc_diff", "hv_diff", "poids_diff", "gains_vs_alloc", "ch_dist_", "ch_terr_",
      "pere_terr_", "jk_hippo_", "ent_hippo_"]
CACHE = Path("data/features.parquet")
if CACHE.exists():
    df = pd.read_parquet(CACHE); feats = open("data/features.txt").read().split()
else:
    t = time.time(); df, feats = construire(pd.read_parquet("data/partants.parquet"))
    df = df[df.cote_ok].reset_index(drop=True)
    df.drop(columns=[c for c in df.columns if df[c].dtype == object and c not in
                     ("course_id", "nom", "specialite", "hippodrome", "jockey", "entraineur", "cote_ref")]).to_parquet(CACHE)
    open("data/features.txt", "w").write(" ".join(feats)); print(f"features {time.time()-t:.0f}s", flush=True)
    df = pd.read_parquet(CACHE)
MASSES = Path("data/masses.parquet")
debuts = pd.to_datetime(["2025-01-01", "2025-04-01", "2025-07-01", "2025-10-01", "2026-01-01", "2026-04-01", "2026-07-01", "2026-11-01"])
tq = quinte.table_quinte(pd.read_parquet("data/rapports.parquet"))

def run(variante):
    d = df
    fs = [f for f in feats if variante != "v2" or not any(f.startswith(x) for x in V3)]
    extra = ["mouvement"]
    if variante == "v3m":
        m_ = pd.read_parquet(MASSES); d = d.merge(m_, on=["course_id", "num"], how="left")
        extra += [c for c in m_.columns if c not in ("course_id", "num")]
    preds, calibs = [], []
    for a, b in zip(debuts[:-1], debuts[1:]):
        cal0 = a - pd.Timedelta(days=150)
        tr, ca, te = d[d.date < cal0], d[(d.date >= cal0) & (d.date < a)], d[(d.date >= a) & (d.date < b)]
        m = ModeleHippique(fs, extra_combi=extra, stern=True,
                           pertinence="top3" if variante == "v2" else "top5").fit(tr, ca)
        p = m.predire(te).join(te[["date", "gagne", "place_num", "specialite"]])
        p["lam2"], p["lam3"] = m.lambdas
        p["fold"] = str(a.date())
        pc = m.predire(ca).join(ca[["date", "gagne", "place_num", "specialite"]]); pc["fold"] = str(a.date())
        calibs.append(pc)
        preds.append(p); print(variante, a.date(), f"λ={m.lambdas[0]:.2f},{m.lambdas[1]:.2f}", flush=True)
    p = pd.concat(preds); p.to_parquet(f"data/exp_{variante}_pred.parquet")
    pd.concat(calibs).to_parquet(f"data/exp_{variante}_calib.parquet")
    w = p[p.gagne == 1]
    ll = {c: float(-np.log(w[c].clip(1e-6)).mean()) for c in ("p_marche", "p_fond", "p_modele")}
    print(f"\n## {variante} — {p.course_id.nunique()} courses test — log-loss {ll}")
    print(quinte.resume(quinte.evaluer(p, tq, "p_modele")).round(3).to_string(index=False), flush=True)

for v in sys.argv[1:]:
    run(v)
