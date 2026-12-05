"""Téléchargement parallèle (par journée) dans le cache data/raw, plus récent d'abord."""
import sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
import collect

debut, fin, n = date.fromisoformat(sys.argv[1]), date.fromisoformat(sys.argv[2]), int(sys.argv[3])
jours = [fin - timedelta(days=i) for i in range((fin - debut).days + 1)]
t0 = time.time(); fait = 0
with ThreadPoolExecutor(n) as ex:
    fs = {ex.submit(collect.jour, d): d for d in jours}
    for f in as_completed(fs):
        fait += 1
        try:
            l, r = f.result(); msg = f"{len(l)} partants"
        except Exception as e:
            msg = f"ERREUR {e!r}"
        print(f"[{fait}/{len(jours)} {time.time()-t0:.0f}s] {fs[f]} {msg}", flush=True)
