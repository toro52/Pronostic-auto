"""Données complémentaires PMU par course (France) :
- combinaisons : enjeux par combinaison pour chaque type de pari (masses SG, SP, couplé, trio, quinté…)
- pronostics + pronostics-detailles : sélection de la presse et synthèse « consensus » (points),
  conservés par le PMU seulement sur les derniers mois.
Usage : python collect_extra.py NB_THREADS"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from collect import BASE, RAW, _get

p = pd.read_parquet("data/partants.parquet", columns=["date", "reunion", "course", "pays"])
c = p[p.pays == "FRA"].drop_duplicates(["date", "reunion", "course"])
taches = []
for r in c.itertuples():
    ds = pd.Timestamp(r.date).strftime("%d%m%Y")
    taches.append((f"{BASE}/{ds}/R{r.reunion}/C{r.course}/combinaisons", RAW / ds / f"R{r.reunion}C{r.course}_combi.json"))
    if r.date >= "2026-05-01":
        for e in ("pronostics", "pronostics-detailles"):
            taches.append((f"{BASE}/{ds}/R{r.reunion}/C{r.course}/{e}", RAW / ds / f"R{r.reunion}C{r.course}_{e}.json"))
print(len(taches), "requêtes", flush=True)
t0 = time.time()
def f(t): _get(*t, pause=0.1)
with ThreadPoolExecutor(int(sys.argv[1])) as ex:
    for i, _ in enumerate(ex.map(f, taches)):
        if i % 5000 == 0: print(i, f"{time.time()-t0:.0f}s", flush=True)
print("FINI", flush=True)
