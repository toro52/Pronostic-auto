"""Collecte des performances détaillées PMU (5 dernières courses de chaque partant : temps, écarts,
terrain, allocation, corde, réduction km, distance parcourue) pour toutes les courses françaises.
Sortie compacte : data/perf/perf.parquet (une ligne par partant × course passée)."""
import json, urllib.request, pandas as pd, concurrent.futures as cf, os, sys, time
OUT = "/home/user/hippisme/data/perf"
p = pd.read_parquet("/home/user/hippisme/data/partants.parquet", columns=["course_id", "pays", "date"])
cs = p[p.pays.eq("FRA")].drop_duplicates("course_id").course_id.tolist()
def get(cid):
    d, rc = cid.split("_"); r, c = rc[1:].split("C")
    ds = d[8:10] + d[5:7] + d[0:4]
    u = f"https://online.turfinfo.api.pmu.fr/rest/client/61/programme/{ds}/R{r}/C{c}/performances-detaillees/pretty"
    for k in range(3):
        try:
            j = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30)); break
        except Exception:
            time.sleep(2 * (k + 1)); j = None
    rows = []
    for pa in (j or {}).get("participants", []):
        for i, cc in enumerate(pa.get("coursesCourues", [])):
            me = next((x for x in cc.get("participants", []) if x.get("itsHim")), None)
            if not me: continue
            dp = me.get("distanceAvecPrecedent") or {}
            pl = me.get("place") or {}
            rows.append(dict(course_id=cid, num=pa.get("numPmu"), k=i, date_p=cc.get("date"), hippo=cc.get("hippodrome"),
                discipline=cc.get("discipline"), allocation=cc.get("allocation"), distance=cc.get("distance"),
                nb=cc.get("nbParticipants"), temps1=cc.get("tempsDuPremier"), terrain=cc.get("etatTerrain"),
                place=pl.get("place"), place_raw=pl.get("rawValue"), statut=pl.get("statusArrivee"),
                ecart=dp.get("knownValue"), ecart_raw=dp.get("rawValue"), corde=me.get("corde"), poids=me.get("poidsJockey"),
                rk=me.get("reductionKilometrique"), dist_parc=me.get("distanceParcourue"), jockey=me.get("nomJockey"),
                oeil=me.get("oeillere"), rk_1=next((x.get("reductionKilometrique") for x in cc.get("participants", []) if (x.get("place") or {}).get("place") == 1), None)))
    return rows
done = set()
chunks = sorted(f for f in os.listdir(OUT) if f.startswith("chunk_"))
for f in chunks: done |= set(pd.read_parquet(f"{OUT}/{f}", columns=["course_id"]).course_id)
todo = [c for c in cs if c not in done]
print(len(cs), "courses,", len(todo), "à faire", flush=True)
B = 2000
for b in range(0, len(todo), B):
    with cf.ThreadPoolExecutor(16) as ex: res = [r for rr in ex.map(get, todo[b:b + B]) for r in rr]
    pd.DataFrame(res).to_parquet(f"{OUT}/chunk_{len(chunks) + b // B:04d}.parquet"); print(b + B, flush=True)
print("FINI")
