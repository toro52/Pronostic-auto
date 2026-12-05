"""Outil quinté du jour : probabilités d'arrivée avec la formule par place (Plackett-Luce à coefficients
propres à chaque place : score du modèle, cotes, mouvement de cote, masses d'enjeux PMU).

    python quinte_du_jour.py --date 2026-11-02 [--course R1C3]

À relancer peu avant le départ : les cotes et les masses bougent jusqu'au bout.
Sortie : data/quinte_AAAA-MM-JJ.md"""
from __future__ import annotations
import argparse, json
from collections import Counter
from datetime import date
from pathlib import Path
import numpy as np, pandas as pd
from collect import jour, _get, BASE, RAW
from features import construire
from model import ModeleHippique
from positionnel_lib import ajuster_positions, utilites, simuler_arrivees
import masses as M

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--date", default=date.today().isoformat()); ap.add_argument("--course")
    a = ap.parse_args(); d = date.fromisoformat(a.date); ds = d.strftime("%d%m%Y")
    hist = pd.read_parquet("data/partants.parquet"); hist = hist[pd.to_datetime(hist.date) < pd.Timestamp(d)]
    lignes, _ = jour(d, avec_arrivee=False, use_cache=False)
    auj = pd.DataFrame(lignes)
    cibles = auj[auj.quinte] if not a.course else auj[auj.course_id.str.endswith(a.course)]
    if cibles.empty: raise SystemExit("Pas de quinté trouvé ce jour-là.")
    auj = auj[auj.course_id.isin(cibles.course_id)].assign(place=np.nan)
    df, feats = construire(pd.concat([hist, auj], ignore_index=True))
    jour_df = df[df.date == pd.Timestamp(d)].copy()
    sans_cote = pd.to_numeric(jour_df["cote_ref"], errors="coerce").isna().mean()
    if sans_cote > 0.5:
        raise SystemExit("Les cotes PMU ne sont pas encore publiées pour cette course : relancer le jour même "
                         "(idéalement juste avant le départ), sinon les probabilités n'ont pas de sens.")
    passe = df[(df.date < pd.Timestamp(d)) & df.cote_ok]
    cal0 = pd.Timestamp(d) - pd.Timedelta(days=150)
    tr, ca = passe[passe.date < cal0], passe[passe.date >= cal0]
    m = ModeleHippique(feats, extra_combi=["mouvement"], stern=True, pertinence="top5").fit(tr, ca)
    # masses d'enjeux : historiques pour la calibration, en direct pour aujourd'hui
    mas_hist = pd.read_parquet("data/masses.parquet")
    for cid in jour_df.course_id.unique():
        r, c = cid.split("_")[1][1:].split("C")
        _get(f"{BASE}/{ds}/R{r}/C{c}/combinaisons", RAW / ds / f"R{r}C{c}_combi.json", use_cache=False)
    mas_auj = M.lire([RAW / ds / f"{cid.split('_')[1]}_combi.json" for cid in jour_df.course_id.unique()])
    def prep(x, mas):
        p = m.predire(x).join(x[["date", "place_num", "log_p_marche", "mouvement"]])
        p = p.merge(mas, on=["course_id", "num"], how="left"); p["log_sp_part"] = np.log(pd.to_numeric(p["sp_part"], errors="coerce").astype(float))
        for col in ("sp_sur_sg", "dsq_pop", "q_pop"): p[col] = pd.to_numeric(p[col], errors="coerce").astype(float)
        return p.sort_values(["course_id", "num"]).reset_index(drop=True)
    pc, pj = prep(ca, mas_hist), prep(jour_df, mas_auj)
    pos = ajuster_positions(pc)
    out = [f"# Quinté du {d.strftime('%d/%m/%Y')}",
           "Probabilités calculées avec la formule par place (modèle + cotes + masses d'enjeux PMU). "
           "Relancer peu avant le départ. Rappel du backtest sur 667 quintés : le désordre est trouvé "
           "≈ 1 % des fois avec 5 chevaux, ≈ 10 % avec 7, ≈ 18 % avec 8. Aucune garantie.\n"]
    js = {"date": d.isoformat(), "courses": []}
    for cid, g in pj.groupby("course_id"):
        info = jour_df[jour_df.course_id == cid].iloc[0]
        U = utilites(pos, g); arr = simuler_arrivees(U, n=200_000)
        nums = g.num.astype(int).to_numpy()
        p1 = np.bincount(arr[:, 0], minlength=len(g)) / len(arr)
        pt5 = np.array([(arr == i).any(1).mean() for i in range(len(g))])
        g = g.assign(p1=p1, pt5=pt5).sort_values("pt5", ascending=False)
        jc = {"course": cid.split("_")[1], "hippodrome": info.hippodrome, "specialite": info.specialite,
              "distance": int(info.distance), "heure": str(info.get("heure", "")), "partants": len(g),
              "chevaux": [dict(num=int(h.num), nom=h.nom, cote=float(h.cote), p1=float(h.p1), pt5=float(h.pt5),
                               place_vs_gagnant=None if pd.isna(h.sp_sur_sg) else float(h.sp_sur_sg)) for h in g.itertuples()],
              "champs": []}
        js["courses"].append(jc)
        out.append(f"## {cid.split('_')[1]} — {info.hippodrome}, {info.specialite}, {int(info.distance)} m, {len(g)} partants\n")
        out.append("| Rang | N° | Cheval | Cote | P(gagner) | P(dans les 5) | Argent placé vs gagnant |\n|---|---|---|---|---|---|---|")
        for i, h in enumerate(g.itertuples(), 1):
            sig = "" if pd.isna(h.sp_sur_sg) else ("▲ placé très joué" if h.sp_sur_sg > 0.4 else ("▼" if h.sp_sur_sg < -0.1 else ""))
            out.append(f"| {i} | {h.num} | {h.nom} | {h.cote:.1f} | {h.p1:.1%} | {h.pt5:.0%} | {sig} |")
        ordre = g.num.astype(int).tolist(); sets = [frozenset(nums[r]) for r in arr]
        out.append("\n**Champs réduits** (chevaux pris dans l'ordre du tableau) :\n")
        out.append("| Chevaux | Quinté désordre | Quarté désordre | Tiercé désordre | 2 sur 4 |\n|---|---|---|---|---|")
        idx = {n: i for i, n in enumerate(nums)}
        for n in (3, 4, 5, 6, 7, 8):
            s = np.zeros(len(nums), bool); s[[idx[x] for x in ordre[:n]]] = True
            dedans = s[arr]  # (sims, 5) : chaque cheval de l'arrivée est-il dans le champ ?
            q5 = dedans.all(1).mean() if n >= 5 else np.nan
            q4 = dedans[:, :4].all(1).mean() if n >= 4 else np.nan
            q3 = dedans[:, :3].all(1).mean()
            d24 = (dedans[:, :4].sum(1) >= 2).mean()
            fmt = lambda x: "—" if np.isnan(x) else f"{x:.1%}"
            out.append(f"| {n} : {'-'.join(map(str, ordre[:n]))} | {fmt(q5)} | {fmt(q4)} | {fmt(q3)} | {d24:.0%} |")
            jc["champs"].append(dict(n=n, chevaux=[int(x) for x in ordre[:n]], quinte=None if np.isnan(q5) else float(q5),
                                     quarte=None if np.isnan(q4) else float(q4), tierce=float(q3), deux_sur_quatre=float(d24)))
        cnt = Counter(sets).most_common(5)
        jc["combinaisons"] = [dict(chevaux=sorted(int(x) for x in k), p=v / len(sets)) for k, v in cnt]
        out.append("\n**Combinaisons les plus probables (désordre)** : " +
                   "; ".join(f"{'-'.join(map(str, sorted(k)))} ({v/len(sets):.2%})" for k, v in cnt))
        ordres = Counter(tuple(nums[r]) for r in arr).most_common(3)
        out.append("\n**Ordres les plus probables** : " + "; ".join(f"{'-'.join(map(str, k))} ({v/len(arr):.3%})" for k, v in ordres) + "\n")
    f = Path("data") / f"quinte_{d.isoformat()}.md"; f.write_text("\n".join(out)); print("\n".join(out))
    Path("data/quinte_du_jour.json").write_text(json.dumps(js, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
