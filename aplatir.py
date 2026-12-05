"""Aplatit le cache data/raw (journées complètes du log) en parquet. Usage: python aplatir.py OUTDIR [--jours log]"""
import re, sys
from datetime import date
from pathlib import Path
import pandas as pd
import collect
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
jours = sorted({date.fromisoformat(m) for m in re.findall(r"\] (\d{4}-\d\d-\d\d) \d+ partants", open("telechargement.log").read())})
L, R = [], []
for d in jours:
    l, r = collect.jour(d); L += l; R += r
pd.DataFrame(L).to_parquet(out / "partants.parquet", index=False)
pd.DataFrame(R).to_parquet(out / "rapports.parquet", index=False)
print(len(jours), "jours", len(L), "lignes", len(R), "rapports")
