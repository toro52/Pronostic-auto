"""Met à jour l'historique (partants, rapports, masses d'enjeux) jusqu'à la veille de la date donnée.
python mise_a_jour.py [--jusqu_a AAAA-MM-JJ]  (par défaut : hier)"""
import argparse
from datetime import date, timedelta
from pathlib import Path
import pandas as pd
import collect
from collect import BASE, RAW, _get
import masses as M

ap = argparse.ArgumentParser(); ap.add_argument("--jusqu_a", default=(date.today() - timedelta(days=1)).isoformat())
a = ap.parse_args(); fin = date.fromisoformat(a.jusqu_a)
P, R, MS = Path("data/partants.parquet"), Path("data/rapports.parquet"), Path("data/masses.parquet")
part, rap, mas = pd.read_parquet(P), pd.read_parquet(R), pd.read_parquet(MS)
d = date.fromisoformat(part.date.max()) + timedelta(days=1)
L, Rr, fich = [], [], []
while d <= fin:
    l, r = collect.jour(d); L += l; Rr += r
    ds = d.strftime("%d%m%Y")
    for x in {(y["reunion"], y["course"]) for y in l if y["pays"] == "FRA"}:
        f = RAW / ds / f"R{x[0]}C{x[1]}_combi.json"
        _get(f"{BASE}/{ds}/R{x[0]}/C{x[1]}/combinaisons", f); fich.append(f)
    print(d, len(l), "partants", flush=True); d += timedelta(days=1)
if L:
    pd.concat([part, pd.DataFrame(L)], ignore_index=True).to_parquet(P, index=False)
    pd.concat([rap, pd.DataFrame(Rr)], ignore_index=True).to_parquet(R, index=False)
    pd.concat([mas, M.lire([f for f in fich if f.exists()])], ignore_index=True).to_parquet(MS, index=False)
print("historique jusqu'au", pd.read_parquet(P, columns=["date"]).date.max())
