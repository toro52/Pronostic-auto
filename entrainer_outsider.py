"""Formule « outsider du podium » (test 07/11/2026 : apprentissage mensuel 2025-26, 18 641 courses).
Parmi les outsiders (6e favori du matin et au-delà, 8 partants et plus), estime la chance de finir dans les 3.
Outsider choisi : top 3 dans 28,2 % des cas contre 23,7 % pour le moins coté des outsiders ;
moins mal payé sur les courses ouvertes (SG −9 %, SP −10 %) que sur les lisibles (−24 %).
Usage : python entrainer_outsider.py FEATURES.parquet  → data/outsider_lgb.txt + data/outsider_cols.json
(À relancer une fois par mois.)"""
import sys, json, pandas as pd, lightgbm as lgb
F = pd.read_parquet(sys.argv[1]); F = F[F.pays == "FRA"]
F = F[F.groupby("course_id").place_num.transform(lambda s: (s <= 3).sum()) >= 3]
F = F[F.groupby("course_id").num.transform("size") >= 8]
F["rref"] = F.groupby("course_id").cote_ref.rank(method="first")
F = F[F.rref >= 6]
EXCL = {"place_num", "gagne", "top3", "reunion", "course", "num", "cote", "cote_ref", "place", "nb", "cheval_id", "p_marche",
        "rang_cote", "cote_ok", "ref_ok", "rref", "reduction_km", "heure"}   # reduction_km = temps de la course elle-même (fuite)
cols = [c for c in F.columns if F[c].dtype.kind in "fib" and c not in EXCL]
m = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.08, num_leaves=63, min_child_samples=300, subsample=0.8, subsample_freq=1,
                       colsample_bytree=0.7, verbose=-1).fit(F[cols], (F.place_num <= 3).astype(int))
m.booster_.save_model("data/outsider_lgb.txt"); json.dump(cols, open("data/outsider_cols.json", "w"))
print("formule outsider entraînée :", len(F), "outsiders,", len(cols), "variables, jusqu'au", F.date.max())
