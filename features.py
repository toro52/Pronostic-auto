"""Transformation de l'expertise hippique en variables numériques.

Toutes les statistiques « historiques » (jockey, entraîneur, cheval) sont calculées
point-in-time : pour une course du jour J, on n'utilise que les courses strictement
antérieures à J. C'est indispensable pour que le backtest soit honnête.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# --- Musique -----------------------------------------------------------------
# Ex. "1a 3a Da (25) 0a 2m" : chiffre = place (0 = au-delà de la 9e), lettre majuscule =
# incident (D disqualifié, A arrêté, T tombé, R rétrogradé/refus), minuscule = discipline
# (a attelé, m monté, p plat, h haies, s steeple, c cross).
_TOK = re.compile(r"(\d|[A-Z])([a-z])")
FAUTES = set("DATR")


def parse_musique(m: str | None, n: int = 6) -> dict:
    if not isinstance(m, str) or not m.strip():
        return dict(mus_n=0, mus_moy=np.nan, mus_der=np.nan, mus_vict=np.nan,
                    mus_top3=np.nan, mus_fautes=np.nan, mus_tendance=np.nan)
    m = re.sub(r"\(\d+\)", " ", m)  # marqueurs d'année
    toks = _TOK.findall(m)[:n]
    if not toks:
        return dict(mus_n=0, mus_moy=np.nan, mus_der=np.nan, mus_vict=np.nan,
                    mus_top3=np.nan, mus_fautes=np.nan, mus_tendance=np.nan)
    vals, fautes = [], 0
    for res, _disc in toks:
        if not res.isdigit():  # D, A, T, R et autres lettres = non classé
            fautes += 1
            vals.append(12.0)
        else:
            v = int(res)
            vals.append(10.0 if v == 0 else float(v))
    v = np.array(vals)
    # poids décroissants : la course la plus récente compte le plus
    w = 0.75 ** np.arange(len(v))
    tendance = (v[len(v) // 2:].mean() - v[: max(1, len(v) // 2)].mean()) if len(v) >= 2 else 0.0
    return dict(mus_n=len(v), mus_moy=float((v * w).sum() / w.sum()), mus_der=v[0],
                mus_vict=float((v == 1).mean()), mus_top3=float((v <= 3).mean()),
                mus_fautes=fautes / len(v), mus_tendance=float(tendance))


# --- Statistiques glissantes point-in-time -------------------------------------
def stats_historiques(df: pd.DataFrame, cle: list[str], prefixe: str, k: float = 20.0) -> pd.DataFrame:
    """Taux de victoire / podium lissés (bayésien) d'une entité avant la date de course."""
    g = (df.groupby(cle + ["date"], dropna=False)
           .agg(n=("gagne", "size"), v=("gagne", "sum"), p=("top3", "sum"))
           .reset_index().sort_values("date"))
    for c in ("n", "v", "p"):
        g[c + "_cum"] = g.groupby(cle, dropna=False)[c].cumsum() - g[c]  # strictement avant
    base_v = df["gagne"].mean()
    base_p = df["top3"].mean()
    g[f"{prefixe}_n"] = g["n_cum"]
    g[f"{prefixe}_tx_vict"] = (g["v_cum"] + k * base_v) / (g["n_cum"] + k)
    g[f"{prefixe}_tx_top3"] = (g["p_cum"] + k * base_p) / (g["n_cum"] + k)
    return g[cle + ["date", f"{prefixe}_n", f"{prefixe}_tx_vict", f"{prefixe}_tx_top3"]]


def historique_cheval(df: pd.DataFrame) -> pd.DataFrame:
    d = df.sort_values(["cheval_id", "date"])
    grp = d.groupby("cheval_id")
    prev_date = grp["date"].shift(1)
    out = pd.DataFrame(index=d.index)
    out["jours_repos"] = (d["date"] - prev_date).dt.days
    out["place_prec"] = grp["place_num"].shift(1)
    out["dist_prec_diff"] = d["distance"] - grp["distance"].shift(1)
    out["meme_hippo_prec"] = (d["hippodrome"] == grp["hippodrome"].shift(1)).astype(float)
    # moyenne des places sur les 5 dernières courses connues dans NOS données
    out["place_moy5_hist"] = grp["place_num"].transform(lambda s: s.shift(1).rolling(5, 1).mean())
    return out.loc[df.index]


# --- Vitesse (trot) : réductions kilométriques point-in-time --------------------
def vitesse_trot(df: pd.DataFrame) -> pd.DataFrame:
    """Réduction kilométrique (ms/km) des courses précédentes du cheval, corrigée de la piste.

    - rk_rel : retard sur le gagnant de la course (s/km), indépendant de la piste
    - rk_adj : réduction moins le « standard » hippodrome × tranche de distance × spécialité
      calculé uniquement avec les courses antérieures (pas de triche)
    """
    rk = pd.to_numeric(df["reduction_km"], errors="coerce").where(lambda x: x > 50000) / 1000
    d = pd.DataFrame({"rk": rk, "date": df["date"], "course_id": df["course_id"],
                      "cheval_id": df["cheval_id"],
                      "piste": df["hippodrome"].astype(str) + "_" + (df["distance"] // 400).astype(str)
                      + "_" + df["specialite"].astype(str)})
    d["rk_rel"] = d["rk"] - d.groupby("course_id")["rk"].transform("min")
    # standard de piste : moyenne des réductions des jours précédents
    j = d.dropna(subset=["rk"]).groupby(["piste", "date"])["rk"].agg(["sum", "count"]).reset_index()
    j = j.sort_values("date")
    for c in ("sum", "count"):
        j[c + "_av"] = j.groupby("piste")[c].cumsum() - j[c]
    j["std_piste"] = (j["sum_av"] / j["count_av"]).where(j["count_av"] >= 20)
    d = d.merge(j[["piste", "date", "std_piste"]], on=["piste", "date"], how="left").set_index(df.index)
    d["rk_adj"] = d["rk"] - d["std_piste"]
    d = d.sort_values(["cheval_id", "date"])
    g = d.groupby("cheval_id")
    out = pd.DataFrame(index=d.index)
    for c in ("rk_rel", "rk_adj"):
        prev = g[c].shift(1)
        out[c + "_prec"] = prev
        out[c + "_moy3"] = prev.groupby(d["cheval_id"]).transform(lambda s: s.rolling(3, 1).mean())
        out[c + "_best5"] = prev.groupby(d["cheval_id"]).transform(lambda s: s.rolling(5, 1).min())
    return out.loc[df.index]


def forme_recente(df: pd.DataFrame, cle: str, prefixe: str, jours: int = 60, k: float = 10.0) -> pd.DataFrame:
    """Taux de victoire d'un jockey/entraîneur sur les `jours` derniers jours (avant la date)."""
    g = df.groupby([cle, "date"]).agg(n=("gagne", "size"), v=("gagne", "sum")).reset_index()
    g = g.sort_values([cle, "date"]).set_index("date")
    roll = (g.groupby(cle)[["n", "v"]].rolling(f"{jours}D", closed="left").sum()
              .reset_index().fillna(0))
    base = df["gagne"].mean()
    roll[f"{prefixe}_n{jours}"] = roll["n"]
    roll[f"{prefixe}_tx{jours}"] = (roll["v"] + k * base) / (roll["n"] + k)
    return roll[[cle, "date", f"{prefixe}_n{jours}", f"{prefixe}_tx{jours}"]]


# --- Variables relatives à la course ------------------------------------------
def relatif(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    g = df.groupby("course_id")
    out = {}
    for c in cols:
        moy, et = g[c].transform("mean"), g[c].transform("std")
        out[c + "_z"] = (df[c] - moy) / et.replace(0, np.nan)
        out[c + "_rang"] = g[c].rank(pct=True)
    return pd.DataFrame(out, index=df.index)


DEFERRE = {"DEFERRE_ANTERIEURS_POSTERIEURS": 2, "DEFERRE_ANTERIEURS": 1, "DEFERRE_POSTERIEURS": 1,
           "PROTEGE_ANTERIEURS_POSTERIEURS": 0.5, "PROTEGE_ANTERIEURS": 0.25, "PROTEGE_POSTERIEURS": 0.25}


def construire(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    df = df[df["statut"].fillna("PARTANT").eq("PARTANT")]
    df["date"] = pd.to_datetime(df["date"])
    df["place_num"] = pd.to_numeric(df["place"], errors="coerce")
    df["gagne"] = (df["place_num"] == 1).astype(int)
    df["top3"] = (df["place_num"] <= 3).astype(int)
    df["nb"] = df.groupby("course_id")["num"].transform("size")
    df["cheval_id"] = df["nom"].str.upper().str.strip() + "_" + (
        df["date"].dt.year - pd.to_numeric(df["age"], errors="coerce")).astype("Int64").astype(str)

    mus = pd.DataFrame([parse_musique(m) for m in df["musique"]], index=df.index)
    df = pd.concat([df, mus], axis=1)

    nbc = pd.to_numeric(df["nb_courses"], errors="coerce")
    df["car_tx_vict"] = pd.to_numeric(df["nb_victoires"], errors="coerce") / nbc.replace(0, np.nan)
    df["car_tx_place"] = pd.to_numeric(df["nb_places"], errors="coerce") / nbc.replace(0, np.nan)
    df["gains_par_course"] = np.log1p(pd.to_numeric(df["gains_carriere"], errors="coerce") / nbc.replace(0, np.nan))
    df["log_gains_annee"] = np.log1p(pd.to_numeric(df["gains_annee"], errors="coerce"))
    df["nb_courses"] = nbc
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["poids"] = pd.to_numeric(df["poids"], errors="coerce")
    df["poids_rel"] = df["poids"] - df.groupby("course_id")["poids"].transform("mean")
    hd = pd.to_numeric(df["handicap_distance"], errors="coerce")
    df["recul"] = hd - hd.groupby(df["course_id"]).transform("min")
    df["corde_num"] = pd.to_numeric(df["corde_num"], errors="coerce")
    df["corde_rel"] = df["corde_num"] / df["nb"]
    df["deferre_n"] = df["deferre"].map(DEFERRE).fillna(0)
    df["oeilleres_f"] = df["oeilleres"].notna() & ~df["oeilleres"].astype(str).str.contains("SANS")
    df["oeilleres_f"] = df["oeilleres_f"].astype(float)
    df["jockey_change_f"] = df["jockey_change"].fillna(False).astype(float)
    df["femelle"] = (df["sexe"] == "FEMELLES").astype(float)
    df["hongre"] = (df["sexe"] == "HONGRES").astype(float)
    df["inedit_f"] = df["inedit"].fillna(False).astype(float)

    # Marché : probabilité implicite normalisée par course (enlève la marge du PMU)
    cote = pd.to_numeric(df["cote"], errors="coerce").where(lambda c: c > 1)
    # cotes complètes pour toute la course (souvent absentes sur les courses étrangères)
    df["cote_ok"] = cote.notna().groupby(df["course_id"]).transform("all")
    cote = cote.fillna(pd.to_numeric(df["cote_ref"], errors="coerce").where(lambda c: c > 1))
    df["cote"] = cote.fillna(cote.groupby(df["course_id"]).transform("max") * 1.5).fillna(50)
    inv = 1 / df["cote"]
    df["p_marche"] = inv / inv.groupby(df["course_id"]).transform("sum")
    df["log_p_marche"] = np.log(df["p_marche"])
    df["rang_cote"] = df.groupby("course_id")["cote"].rank()
    cref = pd.to_numeric(df["cote_ref"], errors="coerce").where(lambda c: c > 1)
    df["ref_ok"] = cref.notna().groupby(df["course_id"]).transform("all")
    invr = 1 / cref.fillna(50)
    df["log_p_ref"] = np.log(invr / invr.groupby(df["course_id"]).transform("sum"))
    # mouvement des cotes entre le matin et le départ (argent « informé »), 0 si inconnu
    df["mouvement"] = (df["log_p_marche"] - df["log_p_ref"]).where(df["ref_ok"], 0.0)

    # Historiques point-in-time
    for cle, pref in ((["jockey"], "jk"), (["entraineur"], "ent"),
                      (["jockey", "entraineur"], "duo"),
                      (["jockey", "specialite"], "jk_spe"),
                      (["pere", "specialite"], "pere_spe"),
                      (["cheval_id", "hippodrome"], "ch_hippo")):
        df = df.merge(stats_historiques(df, cle, pref), on=cle + ["date"], how="left")
    df = df.join(historique_cheval(df))
    df = df.join(vitesse_trot(df))
    for cle, pref in (("jockey", "jk"), ("entraineur", "ent")):
        df = df.merge(forme_recente(df, cle, pref), on=[cle, "date"], how="left")

    # --- v3 : classe de la course, valeur handicap, aptitudes distance / terrain ---------------
    df["log_alloc"] = np.log1p(pd.to_numeric(df["allocation"], errors="coerce"))
    hv = pd.to_numeric(df["handicap_valeur"], errors="coerce")
    df["hv"] = hv
    df["pen"] = pd.to_numeric(df["penetrometre"], errors="coerce")
    t = df["terrain"].astype(str).str.upper()
    df["terrain_cat"] = np.select([t.str.contains("LOURD|COLLANT"), t.str.contains("SOUPLE|TRES SOUPLE"),
                                   t.str.contains("BON")], ["lourd", "souple", "bon"], "autre")
    df["dist_cat"] = (pd.to_numeric(df["distance"], errors="coerce") // 400).astype("Int64").astype(str)
    d = df.sort_values(["cheval_id", "date"])
    g = d.groupby("cheval_id")
    df["alloc_diff"] = (d["log_alloc"] - g["log_alloc"].shift(1)).reindex(df.index)  # descente/montée de catégorie
    df["hv_diff"] = (d["hv"] - g["hv"].shift(1)).reindex(df.index)                   # évolution de la valeur handicap
    df["poids_diff"] = (d["poids"] - g["poids"].shift(1)).reindex(df.index)
    df["gains_vs_alloc"] = np.log1p(pd.to_numeric(df["gains_carriere"], errors="coerce")) - df["log_alloc"]
    for cle, pref in ((["cheval_id", "dist_cat"], "ch_dist"), (["cheval_id", "terrain_cat"], "ch_terr"),
                      (["pere", "terrain_cat"], "pere_terr"), (["jockey", "hippodrome"], "jk_hippo"),
                      (["entraineur", "hippodrome"], "ent_hippo")):
        df = df.merge(stats_historiques(df, cle, pref), on=cle + ["date"], how="left")

    df["spe_code"] = df["specialite"].astype("category").cat.codes
    df["terrain_code"] = df["terrain"].astype("category").cat.codes

    base = ["mus_n", "mus_moy", "mus_der", "mus_vict", "mus_top3", "mus_fautes", "mus_tendance",
            "car_tx_vict", "car_tx_place", "gains_par_course", "log_gains_annee", "nb_courses",
            "age", "poids_rel", "recul", "corde_num", "corde_rel", "deferre_n", "oeilleres_f",
            "jockey_change_f", "femelle", "hongre", "inedit_f",
            "jk_tx_vict", "jk_tx_top3", "jk_n", "ent_tx_vict", "ent_tx_top3", "ent_n",
            "duo_tx_vict", "duo_n", "jk_spe_tx_vict", "pere_spe_tx_top3", "ch_hippo_tx_top3",
            "jours_repos", "place_prec", "dist_prec_diff", "place_moy5_hist",
            "distance", "nb", "spe_code", "terrain_code",
            "rk_rel_prec", "rk_rel_moy3", "rk_rel_best5", "rk_adj_prec", "rk_adj_moy3", "rk_adj_best5",
            "jk_tx60", "jk_n60", "ent_tx60", "ent_n60",
            "log_alloc", "hv", "pen", "alloc_diff", "hv_diff", "poids_diff", "gains_vs_alloc",
            "ch_dist_tx_top3", "ch_dist_n", "ch_terr_tx_top3", "ch_terr_n", "pere_terr_tx_top3",
            "jk_hippo_tx_vict", "ent_hippo_tx_vict"]
    rel_cols = ["hv", "gains_vs_alloc", "ch_dist_tx_top3", "mus_moy", "car_tx_vict", "gains_par_course", "log_gains_annee", "rk_adj_moy3", "rk_rel_moy3", "jk_tx60",
                "jk_tx_vict", "ent_tx_vict", "jours_repos", "age"]
    df = df.join(relatif(df, rel_cols))
    feats = base + [c + s for c in rel_cols for s in ("_z", "_rang")]
    df = df.sort_values(["date", "course_id", "num"]).reset_index(drop=True)
    return df, feats
