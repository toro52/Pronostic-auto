"""Pronostics du jour pour toutes les courses françaises (quinté en tête).

    python pronostic_jour.py --date 2026-11-02

Formule par place (Plackett-Luce à coefficients propres à chaque place : score du modèle, cotes,
mouvement de cote, masses d'enjeux PMU). Une course sans cotes publiées est signalée et sautée.
Sortie : data/pronostic_du_jour.json (lu par page_quinte.py)."""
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
import nouvelles_vars as nv


MAUVAIS = {"DISQUALIFIE", "ARRETE", "TOMBE", "DISTANCE", "DEROBE", "RESTE_AU_POTEAU",
           "DISQUALIFIE_POUR_ALLURE_IRREGULIERE", "DISQUALIFIE_POTEAU_GALOP"}


def excuses(ds, r, c, alloc):
    """Excuse visible de la dernière course (performances détaillées PMU) : incident, terrain lourd,
    distance supplémentaire (2e échelon) ou course nettement mieux dotée. Test 2023-26 : un « soutenu »
    SANS excuse visible fait +20 % en simple gagnant, AVEC excuse −2 % (le public connaît l'explication)."""
    f = RAW / ds / f"R{r}C{c}_perf.json"
    try:
        j = _get(f"https://online.turfinfo.api.pmu.fr/rest/client/61/programme/{ds}/R{r}/C{c}/performances-detaillees/pretty", f)
    except Exception:
        return {}
    out = {}
    for pa in (j or {}).get("participants", []):
        cc = (pa.get("coursesCourues") or [None])[0]
        if not cc: continue
        me = next((x for x in cc.get("participants", []) if x.get("itsHim")), {}) or {}
        why = []
        if ((me.get("place") or {}).get("statusArrivee")) in MAUVAIS: why.append("incident")
        if any(k in (cc.get("etatTerrain") or "") for k in ("ourd", "Collant", "Très souple")): why.append("terrain lourd")
        if me.get("distanceParcourue") and cc.get("distance") and me["distanceParcourue"] > cc["distance"]: why.append("distance en plus")
        try:
            if alloc and cc.get("allocation") and np.log(cc["allocation"] / alloc) > 0.3: why.append("course de meilleur niveau")
        except Exception: pass
        out[int(pa.get("numPmu"))] = ", ".join(why)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--date", default=date.today().isoformat())
    a = ap.parse_args(); d = date.fromisoformat(a.date); ds = d.strftime("%d%m%Y")
    hist = pd.read_parquet("data/partants.parquet"); hist = hist[pd.to_datetime(hist.date) < pd.Timestamp(d)]
    auj = pd.DataFrame(jour(d, avec_arrivee=False, use_cache=False)[0])
    auj = auj[auj.pays == "FRA"].assign(place=np.nan)
    if auj.empty: raise SystemExit("Aucune course française ce jour-là.")
    df, feats = construire(pd.concat([hist, auj], ignore_index=True))
    # Refonte du 09/11/2026 : déferré 4 pieds 1re fois, avis entraîneur, confrontations et marché (cote du matin,
    # mouvement) DANS la formule. Test 22 353 courses FR 2025-26 : meilleure que l'ancienne en 2025 et en 2026.
    # Le choix ancienne/refonte est fait chaque semaine par garde_fou.py (data/formule.json).
    avis_jour = {}
    for f in (RAW / ds).glob("R*C*_participants.json"):
        try:
            for q in json.loads(f.read_text()).get("participants", []):
                if q.get("avisEntraineur"): avis_jour[(f"{d.isoformat()}_{f.name.split('_')[0]}", int(q["numPmu"]))] = q["avisEntraineur"]
        except Exception: pass
    try: nv.enregistrer_avis([(c, n, v) for (c, n), v in avis_jour.items()])
    except Exception as ex: print("avis non archivés :", ex)
    df = nv.ajouter(df, avis_jour)
    feats_anc = list(feats)
    formule = nv.formule_active()
    if formule == "refonte": feats = feats + nv.NOUVELLES + nv.MARCHE
    print("formule :", formule)
    jour_df = df[df.date == pd.Timestamp(d)].copy()
    passe = df[(df.date < pd.Timestamp(d)) & df.cote_ok]
    cal0 = pd.Timestamp(d) - pd.Timedelta(days=150)
    m = ModeleHippique(feats, extra_combi=["mouvement"], stern=True, pertinence="top5").fit(
        passe[passe.date < cal0], passe[passe.date >= cal0])
    try: nv.comparatif(d, m, feats_anc, passe, cal0, jour_df, formule)
    except Exception as ex: print("comparatif indisponible :", ex)
    fich = []
    for cid in jour_df.course_id.unique():
        r, c = cid.split("_")[1][1:].split("C")
        f = RAW / ds / f"R{r}C{c}_combi.json"
        _get(f"{BASE}/{ds}/R{r}/C{c}/combinaisons", f, use_cache=False); fich.append(f)
    mas_auj = M.lire([f for f in fich if f.exists()])

    def prep(x, mas):
        p = m.predire(x).join(x[["date", "place_num", "log_p_marche", "mouvement", "cote_ref"]])
        p = p.merge(mas, on=["course_id", "num"], how="left")
        p["log_sp_part"] = np.log(pd.to_numeric(p["sp_part"], errors="coerce").astype(float))
        for col in ("sp_sur_sg", "dsq_pop", "q_pop"): p[col] = pd.to_numeric(p[col], errors="coerce").astype(float)
        return p.sort_values(["course_id", "num"]).reset_index(drop=True)
    mas_hist = pd.read_parquet("data/masses.parquet"); recent = passe[passe.date >= cal0]
    pos = ajuster_positions(prep(recent, mas_hist))
    # formule spécialisée quinté : recalibrée sur les courses de type quinté (14 partants et plus, ou quinté)
    # test 2025-26 sur 667 quintés : meilleure lecture de l'ordre (log-vraisemblance +0,04 par course, IC95 [0,01 ; 0,08])
    gros = recent[(pd.to_numeric(recent.nb_partants, errors="coerce") >= 14) | (recent.quinte == True)]
    pos_q = ajuster_positions(prep(gros, mas_hist))
    pj = prep(jour_df, mas_auj)

    prog = json.loads((RAW / ds / "programme.json").read_text())
    noms = {}; paris = {}
    for reu in prog["programme"]["reunions"]:
        for cc in reu.get("courses", []):
            paris[(reu["numOfficiel"], cc["numOrdre"])] = sorted({x.get("typePari", "").removeprefix("E_") for x in cc.get("paris", [])})
            noms[(reu["numOfficiel"], cc["numOrdre"])] = ((reu.get("hippodrome") or {}).get("libelleCourt", ""), cc.get("libelleCourt") or cc.get("libelle", ""))
    js = {"date": d.isoformat(), "courses": []}
    for cid, g in pj.groupby("course_id"):
        info = jour_df[jour_df.course_id == cid].iloc[0]
        c = {"course": cid.split("_")[1], "reunion": int(info.reunion), "num_course": int(info.course),
             "hippodrome": noms.get((int(info.reunion), int(info.course)), (info.hippodrome, ""))[0] or info.hippodrome,
             "nom_course": noms.get((int(info.reunion), int(info.course)), ("", ""))[1], "specialite": info.specialite, "distance": int(info.distance),
             "heure": str(info.get("heure", "")), "partants": len(g), "quinte": bool(info.quinte),
             "paris": paris.get((int(info.reunion), int(info.course)), [])}
        js["courses"].append(c)
        if pd.to_numeric(g["cote_ref"], errors="coerce").isna().mean() > 0.5 and pd.to_numeric(g["cote"], errors="coerce").eq(50).mean() > 0.5:
            c["sans_cotes"] = True; continue
        n_sim = 200_000 if c["quinte"] else 40_000
        arr = simuler_arrivees(utilites(pos_q if c["quinte"] else pos, g), n=n_sim); nums = g.num.astype(int).to_numpy()
        k = len(g)
        p1 = np.bincount(arr[:, 0], minlength=k) / n_sim
        pt3 = np.array([(arr[:, :3] == i).any(1).mean() for i in range(k)])
        pt5 = np.array([(arr == i).any(1).mean() for i in range(k)])
        g = g.assign(p1=p1, pt3=pt3, pt5=pt5)
        # formule « sans cotes » (forme, jockey, entraîneur…) : rang utilisé pour repérer les outsiders oubliés
        g["rang_fond"] = g["p_fond"].rank(ascending=False, method="first").astype(int)
        g["mus_moy"] = jour_df.set_index(["course_id", "num"])["mus_moy"].reindex(pd.MultiIndex.from_arrays([g.course_id, g.num])).to_numpy()
        cle = "pt5" if k >= 8 else "pt3"
        g = g.sort_values(cle, ascending=False)
        c["cle"] = cle
        c["chevaux"] = [dict(num=int(h.num), nom=h.nom, cote=float(h.cote), p1=float(h.p1), pt3=float(h.pt3), pt5=float(h.pt5),
                             place_vs_gagnant=None if pd.isna(h.sp_sur_sg) else float(h.sp_sur_sg),
                             p_fond=float(h.p_fond), rang_fond=int(h.rang_fond),
                             mus_moy=None if pd.isna(h.mus_moy) else float(h.mus_moy), mouvement=None if pd.isna(h.mouvement) else float(h.mouvement)) for h in g.itertuples()]
        ordre = g.num.astype(int).tolist(); idx = {n: i for i, n in enumerate(nums)}
        c["champs"] = []
        for n in range(3, min(8, k - 1) + 1):
            s = np.zeros(k, bool); s[[idx[x] for x in ordre[:n]]] = True
            dedans = np.where(arr >= 0, s[np.clip(arr, 0, None)], True)
            c["champs"].append(dict(n=n, chevaux=ordre[:n],
                quinte=float(dedans.all(1).mean()) if n >= 5 and k >= 8 else None,
                quarte=float(dedans[:, :4].all(1).mean()) if n >= 4 and k >= 6 else None,
                tierce=float(dedans[:, :3].all(1).mean()),
                deux_sur_quatre=float((dedans[:, :4].sum(1) >= 2).mean())))
        # paris simples conseillés
        top2 = set(ordre[:2])
        c["deux_sur_quatre_top2"] = float(np.mean([len(top2 & set(nums[r[:4]])) >= 2 for r in arr[:20000]]))
        c["couple_place_top2"] = float(np.mean([top2 <= set(nums[r[:3]]) for r in arr[:20000]]))
        if c["quinte"]:
            sets = [frozenset(nums[r]) for r in arr]
            c["combinaisons"] = [dict(chevaux=sorted(int(x) for x in kk), p=v / len(sets)) for kk, v in Counter(sets).most_common(5)]
    for c in js["courses"]:
        if "chevaux" not in c or c["specialite"] not in ("PLAT", "TROT_MONTE"): continue
        alloc = pd.to_numeric(jour_df[jour_df.course_id == f"{d.isoformat()}_{c['course']}"].allocation, errors="coerce").max()
        ex = excuses(ds, c["reunion"], c["num_course"], None if pd.isna(alloc) else float(alloc))
        for x in c["chevaux"]:
            if x["num"] in ex: x["excuse"] = ex[x["num"]]
    # Déferré des 4 pieds pour la 1re fois (trot) : test 2023-26 France, 8 764 cas, gagne plus souvent que les chevaux
    # de même cote dans chaque tranche ; avec une cote du matin 15-60 : simple gagnant +23 % (2 488 cas ; 2023 −31 %,
    # 2024 +30 %, 2025 +57 %, 2026 +17 %) contre −32 % pour les autres trotteurs de même cote. Gain porté par les gros rapports.
    hf = hist[hist.pays == "FRA"] if "pays" in hist.columns else hist
    deja_d4 = set(hf.loc[hf.deferre.eq("DEFERRE_ANTERIEURS_POSTERIEURS"), "nom"])
    nb_av = hf.groupby("nom").size()
    dj = jour_df.set_index(["course_id", "num"])
    for c in js["courses"]:
        if "chevaux" not in c or not c["specialite"].startswith("TROT"): continue
        cid = f"{d.isoformat()}_{c['course']}"
        for x in c["chevaux"]:
            try: r = dj.loc[(cid, x["num"])]
            except KeyError: continue
            if r.get("deferre") == "DEFERRE_ANTERIEURS_POSTERIEURS" and x["nom"] not in deja_d4 and nb_av.get(x["nom"], 0) >= 3:
                x["d4_1re"] = True
    # Avis de l'entraîneur (API PMU, trot) : test 08/11 France 2023-26 : NEGATIF à cote ≥ 15 gagne 35 à 60 % moins
    # souvent que sa cote (ratio 0,41-0,65 ; SG −47/−68 %) ; POSITIF n'apporte rien au-delà de la cote.
    avis = {}
    for c in js["courses"]:
        f = RAW / ds / f'R{c["reunion"]}C{c["num_course"]}_participants.json'
        try:
            for q in json.loads(f.read_text()).get("participants", []):
                if q.get("avisEntraineur"): avis[(c["course"], int(q["numPmu"]))] = q["avisEntraineur"]
        except Exception: pass
        for x in c.get("chevaux", []):
            v = avis.get((c["course"], x["num"]))
            if v: x["avis"] = v
    # Formule « outsider du podium » (entrainer_outsider.py, test 07/11 : top 3 28 % contre 24 % pour le moins coté des outsiders)
    try:
        import lightgbm as lgb
        bo = lgb.Booster(model_file="data/outsider_lgb.txt"); oc = json.loads(Path("data/outsider_cols.json").read_text())
        for c in js["courses"]:
            if "chevaux" not in c or len(c["chevaux"]) < 8: continue
            cid = f"{d.isoformat()}_{c['course']}"
            g = jour_df[jour_df.course_id == cid].copy()
            g["rref"] = pd.to_numeric(g.cote_ref, errors="coerce").rank(method="first")
            g = g[g.rref >= 6]
            g = g[[avis.get((c["course"], int(n))) != "NEGATIF" for n in g.num]]
            if g.empty: continue
            X = g.reindex(columns=oc).apply(pd.to_numeric, errors="coerce").astype(float)
            g["p_out"] = bo.predict(X)
            best = int(g.loc[g.p_out.idxmax(), "num"]); pm = dict(zip(g.num.astype(int), g.p_out))
            for x in c["chevaux"]:
                if x["num"] in pm: x["p_out"] = float(pm[x["num"]])
                if x["num"] == best: x["outsider_f"] = True
    except Exception as ex:
        print("formule outsider indisponible :", ex)
    # Style de course d'après les commentaires d'après-course PMU (archivés par collect_commentaires.py, depuis le 02/10/2026).
    # Affichage seulement : pas encore testé sur l'historique (archive trop courte).
    try:
        import re
        cm = pd.read_parquet("/mnt/project-files/hippisme/data/commentaires.parquet")
        cm = cm[cm.date < d.isoformat()].sort_values("date", ascending=False)
        PAT = [("au milieu", r"sillage|dans la foulée|derrière l.animat|derrière les animat"),
               ("attentiste", r"lanterne rouge"),
               ("meneur", r"animat|en tête|a mené|de bout en bout|a pris la tête|aux commandes|au commandement|fuyard|aux avant-postes"),
               ("attentiste", r"attentis|dernière ligne|en queue|à l.arrière|dans les derniers|dernier tiers|loin derrière|en retrait"),
               ("au milieu", r"deuxième ligne|troisième ligne|quatrième ligne|au milieu|dans le peloton|wagon|en embuscade|deux au carré")]
        def sty(t):
            t = t.lower()
            for k, rx in PAT:
                if re.search(rx, t): return k
            return None
        par = {n: g.head(3) for n, g in cm.groupby("nom")}
        for c in js["courses"]:
            for x in c.get("chevaux", []):
                g = par.get(x["nom"])
                if g is None: continue
                st = [s for s in map(sty, g.txt) if s]
                if st:
                    k = max(set(st), key=st.count)
                    x["style"] = k + (f" ({st.count(k)}/{len(g)})" if len(g) > 1 else "")
                r0 = g.iloc[0]
                x["comm"] = f'{r0.date[8:10]}/{r0.date[5:7]} : {r0.txt}'
    except Exception as ex:
        print("commentaires indisponibles :", ex)
    js["courses"].sort(key=lambda c: (not c["quinte"], c["reunion"], c["num_course"]))
    Path("data/pronostic_du_jour.json").write_text(json.dumps(js, ensure_ascii=False, indent=1))
    print(len(js["courses"]), "courses,", sum(1 for c in js["courses"] if c.get("sans_cotes")), "sans cotes")


if __name__ == "__main__":
    main()
