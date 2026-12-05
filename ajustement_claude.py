"""Test figé « Ajustement Claude » : Claude relit chaque course française peu avant le départ et peut
déplacer des chevaux dans le classement de la formule. Règles : ANALYSE_CLAUDE.md (ne jamais les modifier).

    python3 ajustement_claude.py dossier [--fenetre 75]   # courses à analyser maintenant, en texte
    python3 ajustement_claude.py geler proposition.json   # valide et gèle l'avis de Claude
    python3 ajustement_claude.py bilan [AAAA-MM-JJ]       # formule vs Claude sur les courses arrivées
"""
from __future__ import annotations
import argparse, gzip, json, math, sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

PROJET = Path("/mnt/project-files/hippisme/data")
BASE = PROJET if PROJET.exists() else Path("data")  # projet Claude, sinon copie locale
AJ, INST = BASE / "ajustements", BASE / "instantanes"
PARIS = timezone(timedelta(hours=1))
MAX_SAUT, DELAI_MIN = 2, 5  # rangs gagnés/perdus au plus ; gel au plus tard 5 min avant le départ


def maintenant_ms():
    return datetime.now(timezone.utc).timestamp() * 1000


def charger(chemin="data/pronostic_du_jour.json"):
    return json.loads(Path(chemin).read_text())


def geles(date):
    f = AJ / f"{date}.json"
    return json.loads(f.read_text()) if f.exists() else {}


def cotes_matin(date):
    """Cote de chaque cheval au premier instantané du jour (pronostic de 11h13)."""
    fs = sorted(INST.glob(f"{date}_*.json.gz"))
    if not fs: return {}
    d = json.load(gzip.open(fs[0]))
    return {c["course"]: {x["num"]: x["cote"] for x in c.get("chevaux", [])} for c in d["courses"]}


def a_analyser(J, fenetre_min, t=None):
    t = maintenant_ms() if t is None else t
    deja = geles(J["date"])
    return [c for c in J["courses"] if c.get("chevaux") and not c.get("sans_cotes") and c["course"] not in deja
            and t + DELAI_MIN * 60e3 < int(c["heure"]) <= t + fenetre_min * 60e3]


def dossier(args):
    J = charger(); matin = cotes_matin(J["date"])
    cs = a_analyser(J, args.fenetre)
    if not cs:
        print("RIEN_A_ANALYSER"); return
    for c in cs:
        h = datetime.fromtimestamp(int(c["heure"]) / 1000, PARIS).strftime("%Hh%M")
        print(f"\n### {c['course']} · {h} · {c['hippodrome']} · {c['specialite']} {c['distance']} m · {c['partants']} partants{' · QUINTÉ' if c['quinte'] else ''}")
        print("rang | n° | cheval | cote matin→maintenant | gagner | podium | rang sans cotes | avis entraîneur | style | dernier commentaire")
        m = matin.get(c["course"], {})
        for i, x in enumerate(c["chevaux"], 1):
            cm = m.get(x["num"]); cote = f"{cm}→{x['cote']}" if cm and cm != x["cote"] else f"{x['cote']}"
            print(f"{i} | {x['num']} | {x['nom']} | {cote} | {x['p1']*100:.1f} % | {x['pt3']*100:.0f} % | {x.get('rang_fond', '-')} | "
                  f"{x.get('avis') or '-'} | {x.get('style') or '-'} | {x.get('comm') or '-'}")
    print(f"\nA_ANALYSER {' '.join(c['course'] for c in cs)}")


def verifier(c, p, t):
    """Erreur (texte) si la proposition enfreint les règles, sinon None."""
    formule = [x["num"] for x in c["chevaux"]]; ordre = p.get("ordre", [])
    if sorted(ordre) != sorted(formule): return "l'ordre doit contenir exactement les partants de la formule"
    if int(c["heure"]) - t < DELAI_MIN * 60e3: return "trop tard, départ dans moins de 5 min ou déjà parti"
    raisons = {int(k): v for k, v in (p.get("raisons") or {}).items()}
    for i, n in enumerate(ordre):
        saut = formule.index(n) - i
        if abs(saut) > MAX_SAUT: return f"le n°{n} bouge de {abs(saut)} rangs (maximum {MAX_SAUT})"
        # un cheval qui monte (ou recule de 2) est un choix : raison obligatoire ; reculer d'1 rang peut être subi
        if (saut > 0 or saut <= -2) and not str(raisons.get(n, "")).strip(): return f"le n°{n} bouge sans raison écrite"
    return None


def geler(args):
    J = charger(); cs = {c["course"]: c for c in J["courses"]}
    prop = json.loads(Path(args.fichier).read_text()); t = maintenant_ms()
    deja = geles(J["date"]); ok = 0
    for cid, p in prop.items():
        if cid in deja: print(f"{cid} : déjà gelé, ignoré"); continue
        if cid not in cs or not cs[cid].get("chevaux"): print(f"{cid} : course inconnue"); continue
        err = verifier(cs[cid], p, t)
        if err: print(f"{cid} : REFUSÉ, {err}"); continue
        deja[cid] = {"gel": datetime.now(PARIS).strftime("%Y-%m-%dT%H:%M"), "quinte": cs[cid]["quinte"],
                     "formule": [x["num"] for x in cs[cid]["chevaux"]], "ordre": p["ordre"],
                     "raisons": {str(k): v for k, v in (p.get("raisons") or {}).items() if str(v).strip()},
                     "avis": str(p.get("avis", "")).strip()}
        ok += 1
    AJ.mkdir(parents=True, exist_ok=True)
    (AJ / f"{J['date']}.json").write_text(json.dumps(deja, ensure_ascii=False, indent=1))
    print(f"GEL_OK {ok} course(s)")


def arrivees(date):
    import requests
    ds = date[8:10] + date[5:7] + date[:4]
    p = requests.get(f"https://online.turfinfo.api.pmu.fr/rest/client/1/programme/{ds}", timeout=20).json()
    return {f"R{r['numOfficiel']}C{c['numOrdre']}": [x[0] for x in c["ordreArrivee"]]
            for r in p["programme"]["reunions"] for c in r["courses"] if c.get("ordreArrivee")}


def score(ordre, arr, k):
    """Chevaux du top k de l'ordre présents dans les k premiers de l'arrivée (+1 si le 1er gagne)."""
    return len(set(ordre[:k]) & set(arr[:k])) + (ordre[0] == arr[0])


def bilan(args):
    diffs, jours = [], sorted(AJ.glob("*.json"))
    if args.date: jours = [f for f in jours if f.stem >= args.date]
    for f in jours:
        g = json.loads(f.read_text())
        if not g: continue
        try: arr = arrivees(f.stem)
        except Exception as ex: print(f"{f.stem} : arrivées indisponibles ({ex})"); continue
        for cid, a in g.items():
            if cid in arr and a["ordre"] != a["formule"]:
                k = 5 if a["quinte"] else 3
                diffs.append(score(a["ordre"], arr[cid], k) - score(a["formule"], arr[cid], k))
    n = len(diffs)
    if n < 2: print(f"BILAN {n} course(s) modifiée(s) arrivée(s), trop peu pour conclure"); return
    moy = sum(diffs) / n; sd = math.sqrt(sum((d - moy) ** 2 for d in diffs) / (n - 1)) or 1e-9
    z = moy / (sd / math.sqrt(n))
    etat = ("VERDICT GAGNÉ" if z >= 2 else "VERDICT non prouvé") if n >= 300 else ("ARRÊT ANTICIPÉ" if n >= 100 and z <= -2 else "en cours")
    print(f"BILAN {n}/300 courses modifiées · Claude {'+' if moy >= 0 else ''}{moy:.3f} point/course vs formule · "
          f"mieux {sum(d > 0 for d in diffs)} / pire {sum(d < 0 for d in diffs)} / égal {sum(d == 0 for d in diffs)} · z {z:+.2f} · {etat}")


def _auto_test():
    c = {"heure": str(int(maintenant_ms() + 3600e3)), "chevaux": [{"num": n} for n in (5, 3, 8, 1)], "quinte": False}
    assert verifier(c, {"ordre": [5, 3, 8, 1]}, maintenant_ms()) is None
    assert verifier(c, {"ordre": [3, 5, 8, 1], "raisons": {"3": "cote en forte baisse"}}, maintenant_ms()) is None
    assert "sans raison" in verifier(c, {"ordre": [3, 5, 8, 1]}, maintenant_ms())
    assert "rangs" in verifier(c, {"ordre": [1, 5, 3, 8], "raisons": {"1": "x", "5": "x", "3": "x", "8": "x"}}, maintenant_ms())
    assert "exactement" in verifier(c, {"ordre": [5, 3, 8]}, maintenant_ms())
    assert "trop tard" in verifier({**c, "heure": str(int(maintenant_ms()))}, {"ordre": [5, 3, 8, 1]}, maintenant_ms())
    assert score([5, 3, 8], [5, 8, 2], 3) == 3 and score([3, 5, 8], [5, 8, 2], 3) == 2
    print("AUTO_TEST_OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("dossier"); s.add_argument("--fenetre", type=int, default=75); s.set_defaults(f=dossier)
    s = sp.add_parser("geler"); s.add_argument("fichier"); s.set_defaults(f=geler)
    s = sp.add_parser("bilan"); s.add_argument("date", nargs="?"); s.set_defaults(f=bilan)
    s = sp.add_parser("test"); s.set_defaults(f=lambda a: _auto_test())
    a = ap.parse_args(); a.f(a)
