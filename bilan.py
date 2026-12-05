import json, requests, sys
ds = sys.argv[1]; iso = f"{ds[4:]}-{ds[2:4]}-{ds[:2]}"
d = json.load(open(f'/mnt/project-files/hippisme/data/predictions_jour/{iso}.json'))
prog = requests.get(f"https://online.turfinfo.api.pmu.fr/rest/client/1/programme/{ds}", timeout=20).json()
arr = {}
for r in prog['programme']['reunions']:
    for c in r['courses']:
        if c.get('ordreArrivee'): arr[f"R{r['numOfficiel']}C{c['numOrdre']}"] = [x[0] for x in c['ordreArrivee']]
S = {k: 0 for k in ["n", "g", "p", "fg", "fp", "d24", "fd24", "t5", "n5"]}; lignes = []
for c in d['courses']:
    a = arr.get(c['course'])
    if not a or 'chevaux' not in c or len(a) < 4: continue
    o = [x['num'] for x in c['chevaux']]; fav = [x['num'] for x in sorted(c['chevaux'], key=lambda x: x['cote'])]
    ch5 = next((x['chevaux'] for x in c['champs'] if x['n'] == 5), None)
    S['n'] += 1; S['g'] += o[0] == a[0]; S['p'] += o[0] in a[:3]; S['fg'] += fav[0] == a[0]; S['fp'] += fav[0] in a[:3]
    S['d24'] += len(set(o[:2]) & set(a[:4])) >= 2; S['fd24'] += len(set(fav[:2]) & set(a[:4])) >= 2
    if ch5: S['n5'] += 1; S['t5'] += set(a[:3]) <= set(ch5)
    q = ""
    if c['quinte']:
        ch = {x['n']: set(x['chevaux']) for x in c['champs']}
        q = f" QUINTE arrivée {a[:5]} top8 {sorted(ch.get(8, []))} couvert8={set(a[:5]) <= ch.get(8, set())} couvert7={set(a[:5]) <= ch.get(7, set())} tierce5={set(a[:3]) <= ch.get(5, set())}"
    lignes.append(f"{c['course']} {c['hippodrome']} arr {a[:4]} outil {o[:4]} fav {fav[0]}{q}")
print("\n".join(lignes)); print(S)
