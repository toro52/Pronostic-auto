"""Variables ajoutées à la formule de base (refonte du 09/11/2026), toutes connues avant la course :
- d4_1re : premier déferré des 4 pieds (au moins 3 courses avant, jamais D4 auparavant) ;
- avis_n : avis de l'entraîneur PMU (−1 négatif, 0 neutre, +1 positif ; trot) ;
- h_n, h_tx, h_op, f_n, f_op : confrontations directes passées avec les adversaires du jour
  (f_* = contre les 3 favoris du matin).
Les variables de marché (cote du matin, mouvement, rang) sont déjà dans features.parquet.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

AVIS = Path("/mnt/project-files/hippisme/data/avis.parquet")  # historique persistant
NOUVELLES = ["d4_1re", "avis_n", "h_n", "h_tx", "h_op", "f_n", "f_op"]
MARCHE = ["log_p_ref", "mouvement", "rang_ref"]


def d4_premiere(df: pd.DataFrame) -> pd.Series:
    d = df[["cheval_id", "date", "deferre"]].copy()
    d["d4"] = d.deferre.eq("DEFERRE_ANTERIEURS_POSTERIEURS")
    d = d.sort_values(["cheval_id", "date"], kind="stable")
    g = d.groupby("cheval_id", sort=False)
    avant = g.d4.transform(lambda s: s.shift(fill_value=False).cummax())
    nb = g.cumcount()
    out = (d.d4 & ~avant & (nb >= 3)).astype(float)
    out[d.cheval_id.isna()] = np.nan
    return out.reindex(df.index)


def confrontations(df: pd.DataFrame) -> pd.DataFrame:
    """Bilan des duels passés contre les adversaires présents dans la course.
    Un duel passé compte si au moins l'un des deux a été classé ; la course du jour n'est
    jamais utilisée pour ses propres variables (aucune information sur son résultat)."""
    a = df.loc[df.cheval_id.notna(), ["course_id", "date", "cheval_id", "place_num", "cote_ref"]].copy()
    a["pos"] = a.place_num.fillna(99)
    a["rref"] = a.groupby("course_id").cote_ref.rank(method="first")
    b = a[["course_id", "date", "cheval_id", "pos"]]
    p = b.merge(b, on=["course_id", "date"], suffixes=("", "_o"))
    p = p[p.cheval_id != p.cheval_id_o]
    p["v"] = ~((p.pos == 99) & (p.pos_o == 99))
    p["w"] = ((p.pos < p.pos_o) & p.v).astype(np.int32)
    p["v"] = p.v.astype(np.int32)
    p = p.sort_values(["cheval_id", "cheval_id_o", "date"], kind="stable")
    g = p.groupby(["cheval_id", "cheval_id_o"], sort=False)
    p["n_av"] = g.v.cumsum() - p.v
    p["w_av"] = g.w.cumsum() - p.w
    p = p[p.n_av > 0]
    p["op_net"] = np.sign(2 * p.w_av - p.n_av)
    fav = a.loc[a.rref <= 3, ["course_id", "cheval_id"]].rename(columns={"cheval_id": "cheval_id_o"})
    agg = p.groupby(["course_id", "cheval_id"]).agg(h_n=("n_av", "sum"), h_w=("w_av", "sum"), h_op=("op_net", "mean"))
    pf = p.merge(fav, on=["course_id", "cheval_id_o"]).groupby(["course_id", "cheval_id"]).agg(f_n=("n_av", "sum"), f_op=("op_net", "sum"))
    out = agg.join(pf, how="left")
    out["h_tx"] = out.h_w / out.h_n
    return out.drop(columns="h_w").reset_index()


def avis_historique() -> pd.DataFrame:
    if AVIS.exists():
        return pd.read_parquet(AVIS)
    return pd.DataFrame(columns=["course_id", "num", "avis"])


def enregistrer_avis(rows: list[tuple[str, int, str]]) -> None:
    """Ajoute les avis du jour à l'historique (le dernier relevé de la journée l'emporte)."""
    if not rows: return
    n = pd.DataFrame(rows, columns=["course_id", "num", "avis"])
    a = pd.concat([avis_historique(), n], ignore_index=True)
    a["num"] = a.num.astype(int)
    a.drop_duplicates(["course_id", "num"], keep="last").to_parquet(AVIS)


def ajouter(df: pd.DataFrame, avis_jour: dict | None = None) -> pd.DataFrame:
    df = df.copy()
    df["d4_1re"] = d4_premiere(df)
    av = avis_historique()
    if avis_jour:
        av = pd.concat([av, pd.DataFrame([(c, n, v) for (c, n), v in avis_jour.items()], columns=["course_id", "num", "avis"])])
    av = av.assign(num=av.num.astype(int)).drop_duplicates(["course_id", "num"], keep="last")
    av["avis_n"] = av.avis.map({"NEGATIF": -1.0, "NEUTRE": 0.0, "POSITIF": 1.0})
    df = df.drop(columns=[c for c in NOUVELLES[1:] if c in df.columns])
    num = df["num"].astype(int)
    df = df.assign(_num=num).merge(av[["course_id", "num", "avis_n"]].rename(columns={"num": "_num"}), on=["course_id", "_num"], how="left").drop(columns="_num")
    df = df.merge(confrontations(df), on=["course_id", "cheval_id"], how="left")
    df["rang_ref"] = df.groupby("course_id").cote_ref.rank(method="min")
    return df


FORMULE = Path("/mnt/project-files/hippisme/data/formule.json")
COMPARATIF = Path("/mnt/project-files/hippisme/data/comparatif")


def formule_active() -> str:
    """« refonte » ou « ancienne », choisi chaque semaine par garde_fou.py (refonte par défaut)."""
    try:
        import json
        return json.loads(FORMULE.read_text()).get("formule", "refonte")
    except Exception:
        return "refonte"


def comparatif(d, m, feats_autre, passe, cal0, jour_df, formule: str) -> None:
    """Classe les courses du jour avec l'autre formule (entraînée une fois par jour, mise en cache) et
    enregistre les deux classements dans data/comparatif/AAAA-MM-JJ.json pour le bilan quotidien."""
    import json, pickle
    from model import ModeleHippique
    cache = COMPARATIF / f"autre_formule_{formule}_{d.isoformat()}.pkl"  # sur le dossier partagé : réutilisé par toutes les mises à jour du jour
    COMPARATIF.mkdir(exist_ok=True)
    for vieux in COMPARATIF.glob("autre_formule_*.pkl"):
        if vieux != cache: vieux.unlink(missing_ok=True)
    if cache.exists():
        autre = pickle.loads(cache.read_bytes())
    else:
        autre = ModeleHippique(feats_autre, extra_combi=["mouvement"], pertinence="top5").fit(
            passe[passe.date < cal0], passe[passe.date >= cal0])
        cache.write_bytes(pickle.dumps(autre))
    x = jour_df
    if x.empty: return
    a, b = m.predire(x), autre.predire(x)
    out = {}
    for cid, g in a.groupby("course_id"):
        h = b[b.course_id == cid]
        out[cid] = {formule: g.sort_values("p_modele", ascending=False).num.astype(int).tolist(),
                    ("ancienne" if formule == "refonte" else "refonte"): h.sort_values("p_modele", ascending=False).num.astype(int).tolist()}
    COMPARATIF.mkdir(exist_ok=True)
    (COMPARATIF / f"{d.isoformat()}.json").write_text(json.dumps(out))
