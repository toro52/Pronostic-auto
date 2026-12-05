"""Consensus presse PMU (pronostics-detailles > avis : liste ordonnée de chaque journaliste) + sélection PMU.
Variables par cheval : presse_score (points de Borda moyens), presse_cite (part des journalistes qui le citent),
presse_1er (part qui le mettent en tête), presse_rang_pmu (rang dans la sélection DATAHIPPIQUE, 9 sinon).
Disponible seulement sur les derniers mois (depuis juillet 2026)."""
import json
from pathlib import Path
import pandas as pd
lignes = []
for f in Path("data/raw").glob("*/R*_pronostics-detailles.json"):
    t = f.read_text()
    if not t: continue
    d = json.loads(t); ds = f.parent.name; cid = f"{ds[4:]}-{ds[2:4]}-{ds[:2]}_{f.name.split('_')[0]}"
    avis = [a.get("pronostics", []) for a in d.get("avis", []) if a.get("pronostics")]
    if not avis: continue
    sc, cite, prem = {}, {}, {}
    for liste in avis:
        L = len(liste)
        for pos, x in enumerate(liste):
            n = x["numPmu"]; sc[n] = sc.get(n, 0) + (8 - min(pos, 8)) / 8; cite[n] = cite.get(n, 0) + 1
            if pos == 0: prem[n] = prem.get(n, 0) + 1
    sel = {}
    fp = f.with_name(f.name.replace("pronostics-detailles", "pronostics"))
    if fp.exists() and fp.read_text():
        for x in json.loads(fp.read_text()).get("selection", []):
            sel[x["num_partant"]] = x["rang"]
    J = len(avis)
    for n in set(sc) | set(sel):
        lignes.append(dict(course_id=cid, num=int(n), presse_score=sc.get(n, 0) / J, presse_cite=cite.get(n, 0) / J,
                           presse_1er=prem.get(n, 0) / J, presse_rang_pmu=sel.get(n, 9), nb_journalistes=J))
c = pd.DataFrame(lignes); c.to_parquet("data/consensus.parquet", index=False)
print(len(c), c.course_id.nunique(), c.nb_journalistes.describe().round(1).to_dict()); print(c.describe().round(3))
