"""Variables de « masses d'enjeux » PMU par cheval (à partir des fichiers *_combi.json, enjeux finaux au départ).
- sp_part : part du cheval dans la masse simple placé (12 chevaux les plus joués, sinon NaN)
- sp_sur_sg : log(part SP / part SG) : argent « placé » relativement à l'argent « gagnant »
- dsq_pop : part des enjeux 2sur4 des 12 couples les plus joués qui contiennent le cheval
- q_pop : présence dans les 12 combinaisons quinté+ les plus jouées (pondérée par les enjeux)"""
import json
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("data/raw")


def lire(fichiers) -> pd.DataFrame:
  lignes = []
  for f in fichiers:
      t = f.read_text()
      if not t: continue
      d = json.loads(t)
      ds = f.parent.name; date = f"{ds[4:]}-{ds[2:4]}-{ds[:2]}"
      rc = f.name.split("_")[0]
      cid = f"{date}_{rc}"
      parts = {}
      for c in d.get("combinaisons", []):
          tot = c.get("totalEnjeu") or 0
          if not tot: continue
          typ = c["pariType"]; acc = {}
          for z in c.get("listeCombinaisons", []):
              for n in z["combinaison"]:
                  acc[n] = acc.get(n, 0) + z["totalEnjeu"] / tot
          parts[typ] = acc
      nums = set().union(*[set(v) for v in parts.values()]) if parts else set()
      for n in nums:
          sg, sp = parts.get("SIMPLE_GAGNANT", {}).get(n), parts.get("SIMPLE_PLACE", {}).get(n)
          lignes.append(dict(course_id=cid, num=n, sp_part=sp,
                             sp_sur_sg=np.log(sp / sg) if sp and sg else np.nan,
                             dsq_pop=parts.get("DEUX_SUR_QUATRE", {}).get(n, 0.0) if "DEUX_SUR_QUATRE" in parts else np.nan,
                             q_pop=parts.get("QUINTE_PLUS", {}).get(n, 0.0) if "QUINTE_PLUS" in parts else np.nan))
  m = pd.DataFrame(lignes, columns=["course_id", "num", "sp_part", "sp_sur_sg", "dsq_pop", "q_pop"])
  m["num"] = m["num"].astype(int)
  return m


if __name__ == "__main__":
    m = lire(RAW.glob("*/R*_combi.json"))
    m.to_parquet("data/masses.parquet", index=False)
    print(len(m), m.describe().round(3).to_string())
