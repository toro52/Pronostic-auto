"""Archive les commentaires d'après-course PMU (champ commentaireApresCourse).
L'API ne les garde qu'environ 30 jours : ce script est lancé chaque jour par routine.sh
et ajoute les jours manquants à data/commentaires.parquet (date, course_id, num, nom, place, txt).
Usage : python collect_commentaires.py [--jours 30]
"""
import argparse, time
from datetime import date, timedelta
from pathlib import Path
import pandas as pd, requests

SRC = Path('/mnt/project-files/hippisme/data/commentaires.parquet')
B = 'https://online.turfinfo.api.pmu.fr/rest/client/1/programme'
S = requests.Session(); S.headers['User-Agent'] = "Mozilla/5.0 (projet perso d'analyse hippique)"

def get(u):
    for i in range(3):
        try:
            r = S.get(u, timeout=20)
            if r.status_code == 200: return r.json()
            return None
        except Exception: time.sleep(2)

AVIS = []  # avis de l'entraîneur relevés au passage (historique pour la formule, cf. nouvelles_vars.py)

def jour(d):
    ds = d.strftime('%d%m%Y'); out = []
    p = get(f'{B}/{ds}')
    if not p: return out
    for r in p['programme']['reunions']:
        for c in r['courses']:
            rc = f"R{r['numOfficiel']}C{c['numOrdre']}"
            x = get(f'{B}/{ds}/{rc[:rc.index("C")]}/{rc[rc.index("C"):]}/participants')
            time.sleep(0.15)
            for q in (x or {}).get('participants', []):
                if q.get('avisEntraineur'): AVIS.append((f'{d.isoformat()}_{rc}', int(q.get('numPmu')), q['avisEntraineur']))
                t = (q.get('commentaireApresCourse') or {}).get('texte')
                if t: out.append((d.isoformat(), f'{d.isoformat()}_{rc}', q.get('numPmu'), q.get('nom'), q.get('ordreArrivee'), t))
    return out

if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--jours', type=int, default=30); a = a.parse_args()
    old = pd.read_parquet(SRC) if SRC.exists() else pd.DataFrame(columns=['date','course_id','num','nom','place','txt'])
    deja = set(old.date.astype(str))
    rows = []
    for k in range(a.jours, 0, -1):
        d = date.today() - timedelta(days=k)
        if d.isoformat() in deja: continue
        o = jour(d); print(d, len(o)); rows += o
    new = pd.DataFrame(rows, columns=['date','course_id','num','nom','place','txt'])
    tout = pd.concat([old, new]).drop_duplicates(['course_id','num'])
    tout.to_parquet(SRC); print('total', len(tout))
    try:
        from nouvelles_vars import enregistrer_avis; enregistrer_avis(AVIS); print('avis', len(AVIS))
    except Exception as e: print('avis non enregistrés', e)
