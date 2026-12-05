"""Modèles de probabilité de victoire *au sein de chaque course*.

1. LightGBM (lambdarank) apprend un score « fondamental » à partir des variables hippiques,
   SANS les cotes : on veut une opinion indépendante du marché.
2. Un logit conditionnel (softmax par course) calibre ce score en probabilités.
3. Combinaison à la Benter : un second logit conditionnel mélange le score fondamental et
   log(probabilité du marché). Le modèle final ne gagne de l'argent que s'il apporte une
   information que les cotes n'ont pas.
4. Harville : probabilités d'ordres d'arrivée (couplé, tiercé, quarté, quinté) à partir des
   probabilités de victoire.
"""
from __future__ import annotations

from itertools import permutations

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _softmax_groupes(u: np.ndarray, g: np.ndarray) -> np.ndarray:
    """g : indices de début de chaque course (données triées par course)."""
    m = np.maximum.reduceat(u, g)
    e = np.exp(u - np.repeat(m, np.diff(np.append(g, len(u)))))
    s = np.add.reduceat(e, g)
    return e / np.repeat(s, np.diff(np.append(g, len(u))))


def _debuts(course_ids: pd.Series) -> np.ndarray:
    c = course_ids.to_numpy()
    return np.flatnonzero(np.r_[True, c[1:] != c[:-1]])


class LogitConditionnel:
    """Softmax par course, régularisation L2. X doit être trié par course."""

    def __init__(self, l2: float = 1.0):
        self.l2 = l2

    def fit(self, X: np.ndarray, course_ids: pd.Series, gagne: np.ndarray):
        X = np.asarray(X, float)
        self.mu, self.sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-9
        Z = np.nan_to_num((X - self.mu) / self.sd)
        g = _debuts(course_ids)
        y = np.asarray(gagne, float)
        n_courses = len(g)

        def f(beta):
            p = _softmax_groupes(Z @ beta, g)
            ll = (y * np.log(p + 1e-12)).sum()
            grad = Z.T @ (y - p)
            return (-ll + self.l2 * beta @ beta) / n_courses, (-grad + 2 * self.l2 * beta) / n_courses

        r = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B")
        self.beta = r.x
        return self

    def utilite(self, X):
        return np.nan_to_num((np.asarray(X, float) - self.mu) / self.sd) @ self.beta

    def predict_proba(self, X, course_ids):
        return _softmax_groupes(self.utilite(X), _debuts(course_ids))


class ModeleHippique:
    def __init__(self, features: list[str], extra_combi: list[str] | None = None, stern: bool = False,
                 pertinence: str = "top3"):
        self.pertinence = pertinence
        self.features = features
        self.extra_combi = extra_combi or []  # ex. mouvement des cotes matin → départ
        self.stern = stern
        self.lambdas = (1.0, 1.0)

    def fit(self, train: pd.DataFrame, calib: pd.DataFrame):
        # pertinence pour le ranking : 1er > 2e-3e > 4e-5e > reste
        pl = train["place_num"].fillna(99)
        if self.pertinence == "top5":  # ordre fin des 5 premiers (objectif quinté)
            rel = np.select([pl == 1, pl == 2, pl == 3, pl == 4, pl == 5], [6, 4, 3, 2, 1], 0)
        else:
            rel = np.select([pl == 1, pl <= 3, pl <= 5], [3, 2, 1], 0)
        self.gbm = lgb.LGBMRanker(n_estimators=400, learning_rate=0.03, num_leaves=31,
                                  min_child_samples=50, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, verbose=-1)
        self.gbm.fit(train[self.features], rel, group=train.groupby("course_id", sort=False).size().to_numpy())
        # calibration et combinaison sur une période distincte (évite le surapprentissage)
        s = self.gbm.predict(calib[self.features])
        self.calib_fond = LogitConditionnel(l2=0.01).fit(s[:, None], calib["course_id"], calib["gagne"])
        Xc = np.c_[s, calib["log_p_marche"], calib[self.extra_combi].fillna(0).to_numpy()]
        self.combi = LogitConditionnel(l2=0.01).fit(Xc, calib["course_id"], calib["gagne"])
        if self.stern:
            p = self.combi.predict_proba(Xc, calib["course_id"])
            self.lambdas = tuple(ajuster_lambda(calib, p, rang) for rang in (2, 3))
        return self

    def predire(self, df: pd.DataFrame) -> pd.DataFrame:
        s = self.gbm.predict(df[self.features])
        out = df[["course_id", "num", "nom", "cote", "p_marche"]].copy()
        out["score"] = s
        out["p_fond"] = self.calib_fond.predict_proba(s[:, None], df["course_id"])
        Xc = np.c_[s, df["log_p_marche"], df[self.extra_combi].fillna(0).to_numpy()]
        out["p_modele"] = self.combi.predict_proba(Xc, df["course_id"])
        out["valeur"] = out["p_modele"] * out["cote"]  # > 1 : cheval sous-coté selon le modèle
        return out

    def importances(self) -> pd.Series:
        return pd.Series(self.gbm.feature_importances_, self.features).sort_values(ascending=False)


def ajuster_lambda(df: pd.DataFrame, p: np.ndarray, rang: int) -> float:
    """Correction de Harville (Stern / Lo-Bacon-Shone) : parmi les chevaux non encore classés,
    P(i finit `rang`-ième) ∝ p_i^λ. λ < 1 ⇒ les favoris sont moins dominants pour les places.
    λ est estimé par maximum de vraisemblance sur les arrivées observées."""
    d = pd.DataFrame({"c": df["course_id"].to_numpy(), "pl": df["place_num"].to_numpy(), "lp": np.log(np.clip(p, 1e-9, 1))})
    ok = d.groupby("c")["pl"].transform(lambda s: (s == rang).sum() == 1)
    d = d[ok & ~(d["pl"] < rang)]  # on retire les chevaux déjà classés devant
    m = LogitConditionnel(l2=0.0).fit(d[["lp"]].to_numpy(), d["c"], (d["pl"] == rang).to_numpy())
    return float(m.beta[0] / m.sd[0])


def harville(p: dict[int, float], k: int, top: int = 20, lambdas=(1.0, 1.0)) -> list[tuple[tuple[int, ...], float]]:
    """Probabilités des ordres d'arrivée des k premiers (Harville, avec correction de Stern
    optionnelle : exposants λ2, λ3 pour les 2e et 3e places, λ3 ensuite). Retourne les `top` plus probables."""
    nums = sorted(p, key=p.get, reverse=True)[: max(k + 6, 10)]  # élagage des outsiders
    puiss = [1.0, lambdas[0]] + [lambdas[1]] * 10
    pw = [{h: p[h] ** puiss[r] for h in p} for r in range(k)]
    tot = [sum(x.values()) for x in pw]
    res = []
    for perm in permutations(nums, k):
        prob = 1.0
        for r, h in enumerate(perm):
            reste = tot[r] - sum(pw[r][x] for x in perm[:r])
            if reste <= 1e-12:
                prob = 0.0
                break
            prob *= pw[r][h] / reste
        res.append((perm, prob))
    res.sort(key=lambda x: -x[1])
    return res[:top]


def harville_desordre(p: dict[int, float], k: int, top: int = 10, lambdas=(1.0, 1.0)):
    """Combinaisons dans le désordre (trio, tiercé/quarté/quinté désordre)."""
    agg: dict[frozenset, float] = {}
    for perm, pr in harville(p, k, top=10_000, lambdas=lambdas):
        key = frozenset(perm)
        agg[key] = agg.get(key, 0) + pr
    return sorted(((tuple(sorted(k_)), v) for k_, v in agg.items()), key=lambda x: -x[1])[:top]
