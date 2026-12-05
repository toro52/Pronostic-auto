import math
"""Page HTML « Pronostics du jour » (quinté en tête puis toutes les courses françaises) + suivi des résultats.
python page_jour.py SORTIE.html"""
import json, sys, html
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pandas as pd

PARIS = timezone(timedelta(hours=1))
J = json.loads(Path("data/pronostic_du_jour.json").read_text())
Path("data/predictions_jour").mkdir(exist_ok=True)
# Suivi honnête : pour une course déjà partie, on garde le pronostic enregistré AVANT son départ
# (une relance après la course verrait les cotes finales) ; on n'enregistre jamais une course partie.
fp = Path(f"data/predictions_jour/{J['date']}.json")
maintenant_ms = datetime.now(timezone.utc).timestamp() * 1000
anciens = {c["course"]: c for c in json.loads(fp.read_text())["courses"]} if fp.exists() else {}
garde = []
for c in J["courses"]:
    try: parti = int(c["heure"]) <= maintenant_ms
    except Exception: parti = False
    if parti:
        if c["course"] in anciens: garde.append(anciens[c["course"]])
    else:
        garde.append(c)
fp.write_text(json.dumps({"date": J["date"], "courses": garde}, ensure_ascii=False))
_g = {c["course"]: c for c in garde}
J["courses"] = [_g.get(c["course"], c) for c in J["courses"]]
# arrivées du jour, lues en direct
ARR = {}
try:
    import requests
    _d = J["date"]; _ds = _d[8:10] + _d[5:7] + _d[:4]
    _prog = requests.get(f"https://online.turfinfo.api.pmu.fr/rest/client/1/programme/{_ds}", timeout=20).json()
    for _r in _prog["programme"]["reunions"]:
        for _c in _r["courses"]:
            if _c.get("ordreArrivee"):
                ARR[f"R{_r['numOfficiel']}C{_c['numOrdre']}"] = [x[0] for x in _c["ordreArrivee"]]
except Exception as ex:
    print("arrivées indisponibles :", ex)
SPE = {"PLAT": "Plat", "TROT_ATTELE": "Trot attelé", "TROT_MONTE": "Trot monté", "OBSTACLE": "Obstacle"}
FR = {"Monday": "lundi", "Tuesday": "mardi", "Wednesday": "mercredi", "Thursday": "jeudi", "Friday": "vendredi", "Saturday": "samedi", "Sunday": "dimanche",
      "January": "janvier", "February": "février", "March": "mars", "April": "avril", "May": "mai", "June": "juin", "July": "juillet",
      "August": "août", "September": "septembre", "October": "octobre", "November": "novembre", "December": "décembre"}
def pct(x, d=0): return "—" if x is None else f"{x*100:.{d}f} %".replace(".", ",")
def e(s): return html.escape(str(s))
def heure(c):
    try: return datetime.fromtimestamp(int(c["heure"]) / 1000, PARIS).strftime("%Hh%M")
    except Exception: return ""
def tag(x):
    if x.get("outsider_f"): return f'<span class="tag up">outsider de la formule ({x["p_out"]*100:.0f} % podium)</span>' + tag({k: v for k, v in x.items() if k != "outsider_f"})
    if x.get("d4_1re"): return '<span class="tag up">déferré 4 pieds 1re fois</span>' + tag({k: v for k, v in x.items() if k != "d4_1re"})
    if x.get("avis") == "NEGATIF": return '<span class="tag down">avis entraîneur négatif</span>' + tag({k: v for k, v in x.items() if k != "avis"})
    if x.get("comm"):
        return f'<details class="comm"><summary>{e(x.get("style") or "commentaire")}</summary>{e(x["comm"])}</details>' + tag({k: v for k, v in x.items() if k not in ("comm", "style")})
    v = x.get("place_vs_gagnant")
    if v is None: return ""
    if v > 0.4: return '<span class="tag up">placé très joué</span>'
    if v < -0.1: return '<span class="tag down">placé délaissé</span>'
    return ""

# --- suivi -------------------------------------------------------------------------------------
part = pd.read_parquet("data/partants.parquet", columns=["course_id", "num", "place"])
part["pl"] = pd.to_numeric(part.place, errors="coerce")
arrivees = {cid: g.sort_values("pl").num.astype(int).tolist()[:5] for cid, g in part.dropna(subset=["pl"]).groupby("course_id") }
stats, quintes = [], []
for f in sorted(Path("data/predictions_jour").glob("*.json")) + sorted(Path("data/predictions").glob("*.json")):
    p = json.loads(f.read_text())
    for c in p["courses"]:
        a = arrivees.get(f"{p['date']}_{c['course']}")
        if not a or len(a) < 3 or "chevaux" not in c: continue
        ordre = [x["num"] for x in c["chevaux"]]
        champ = {ch["n"]: set(ch["chevaux"]) for ch in c["champs"]}
        if f.parent.name == "predictions_jour":
            stats.append(dict(sp=ordre[0] in a[:3], sg=ordre[0] == a[0], d24=len(set(ordre[:2]) & set(a[:4])) >= 2,
                              t5=set(a[:3]) <= champ.get(5, set()) if 5 in champ else None))
        if c.get("quinte", True) and len(a) == 5 and 8 in champ:
            quintes.append(dict(date=p["date"], hippo=c["hippodrome"], arrivee=a, q8=set(a) <= champ[8], q7=set(a) <= champ.get(7, set()),
                                t5=set(a[:3]) <= champ.get(5, set())))
quintes = list({q["date"]: q for q in quintes}.values()); quintes.sort(key=lambda q: q["date"], reverse=True)

def table_chevaux(c, n=None, classe_top=8):
    cle = c["cle"]; mx = max(x[cle] for x in c["chevaux"]) or 1
    lab = "Dans les 5" if cle == "pt5" else "Dans les 3"
    rows = []
    for i, x in enumerate(c["chevaux"][:n] if n else c["chevaux"], 1):
        rows.append(f'''<tr class="{'in8' if i <= classe_top else ''}"><td class="rk">{i}</td><td><span class="num">{x['num']}</span></td>
<td class="nom">{e(x['nom'])} {tag(x)}</td><td class="r" data-l="Cote :">{f"{x['cote']:.1f}".replace(".", ",")}</td><td class="r" data-l="Gagner :">{pct(x['p1'],1)}</td>
<td class="barcell" data-l="{lab} :"><div class="bar"><i style="width:{x[cle]/mx*100:.0f}%"></i></div><span>{pct(x[cle])}</span></td></tr>''')
    return f'''<div class="scroll"><table class="tab ch-tab"><thead><tr><th>Rang</th><th>N°</th><th>Cheval</th><th class="r">Cote</th><th class="r">Gagner</th><th>{lab}</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>'''

def table_champs(c):
    rows = "".join(f'''<tr><td class="nom"><b>{ch['n']} chevaux :</b> <span class="mono">{'-'.join(map(str, ch['chevaux']))}</span></td>
<td class="r" data-l="Quinté désordre :">{pct(ch['quinte'],1)}</td><td class="r" data-l="Quarté désordre :">{pct(ch['quarte'],1)}</td><td class="r" data-l="Tiercé désordre :">{pct(ch['tierce'],1)}</td><td class="r" data-l="2 sur 4 :">{pct(ch['deux_sur_quatre'])}</td></tr>''' for ch in c["champs"])
    return f'''<div class="scroll"><table class="tab ch-tab champs"><thead><tr><th>Chevaux pris</th><th class="r">Quinté désordre</th><th class="r">Quarté désordre</th><th class="r">Tiercé désordre</th><th class="r">2 sur 4</th></tr></thead><tbody>{rows}</tbody></table></div>'''

# Lisibilité : somme des chances de gagner des 3 premiers de l'outil. Seuils = quartiles du backtest 2025-26
# (26 000 courses) : le quart « lisible » perd le moins (2 sur 4 des 2 premiers ≈ −9 %), le quart « ouverte » le plus.
def lisibilite(c):
    if c.get("sans_cotes") or "chevaux" not in c: return None
    s = sum(x["p1"] for x in c["chevaux"][:3])
    return ("Lisible", "lis-ok") if s >= 0.74 else ("Moyenne", "lis-moy") if s >= 0.577 else ("Ouverte", "lis-ko")
def badge(c):
    l = lisibilite(c)
    return f' <span class="lis {l[1]}">Course {l[0].lower()}</span>' if l else ""

# Pari conseillé selon le type de course (tests 2025-26 sur rapports réels) :
# ouverte → on passe ; trot attelé → simple placé du 1er choix (≈ −2 %, le plus proche de l'équilibre) ;
# lisible → 2 sur 4 des deux premiers (≈ −9 %) + trio/tiercé à 1 € en bonus ; sinon simple placé.
def propose(c, t):
    # paris proposés par le PMU sur la course (inconnu pour les anciennes sauvegardes → on suppose oui)
    return not c.get("paris") or t in c["paris"]
NP = ' <small>(non proposé sur cette course)</small>'

def conseil(c):
    l = lisibilite(c)
    if not l: return ""
    o = [x["num"] for x in c["chevaux"]]
    if l[0] == "Ouverte":
        txt = "On passe : course trop ouverte, tous les paris y ont fortement perdu dans les tests."
    elif c["specialite"] == "TROT_ATTELE" and l[0] != "Lisible":
        txt = f'Simple placé <b class="mono">{o[0]}</b> ({pct(c["chevaux"][0]["pt3"])} d\'être dans les 3). En trot attelé, c\'est le pari le plus proche de l\'équilibre.'
    elif l[0] == "Lisible" and c.get("paris") and "DEUX_SUR_QUATRE" not in c["paris"]:
        # pas de 2 sur 4 proposé sur cette course (fréquent en plat à Chantilly, Deauville…)
        txt = (f'Pas de 2 sur 4 sur cette course : simple placé <b class="mono">{o[0]}</b> ({pct(c["chevaux"][0]["pt3"])} d\'être dans les 3)'
               + (f' ou couplé placé <b class="mono">{o[0]}-{o[1]}</b> ({pct(c["couple_place_top2"])})' if "COUPLE_PLACE" in c["paris"] and c.get("couple_place_top2") else "") + '.')
    elif l[0] == "Lisible":
        bonus = "tiercé" if c["quinte"] else "trio"
        if c.get("paris") and not ({"TRIO", "TIERCE"} & set(c["paris"])): bonus = None
        txt = (f'2 sur 4 <b class="mono">{o[0]}-{o[1]}</b> ({pct(c["deux_sur_quatre_top2"])})'
               + (f' ou simple placé <b class="mono">{o[0]}</b> ({pct(c["chevaux"][0]["pt3"])})' if c["specialite"] == "TROT_ATTELE" else "")
               + (f'. En bonus, {bonus} désordre à 1 € <b class="mono">{o[0]}-{o[1]}-{o[2]}</b>.' if bonus else '.'))
    else:
        txt = f'Simple placé <b class="mono">{o[0]}</b> ({pct(c["chevaux"][0]["pt3"])} d\'être dans les 3), petite mise.'
    return f'<p class="conseil {l[1]}"><b>Pari conseillé :</b> {txt}</p>'

# Ticket concret par course : paris, chevaux et coût, recalculé à chaque mise à jour (cotes du moment).
MISE = {"SP": 2, "SG": 2, "2/4": 3, "TRIO": 1, "TIERCE": 1, "QUINTE": 2, "D4": 1}
def ticket(c):
    """Liste de (texte, coût, conditionnel). Règles issues des tests 2023-26 : 2 sur 4 sur les lisibles,
    simple placé en trot attelé, simple gagnant sur les soutenus (de préférence sans excuse visible),
    quinté en 5 chevaux à 2 € (le 5e remplacé par un soutenu sans excuse s'il y en a un)."""
    l = lisibilite(c); T = []
    if not l: return T
    o = [x["num"] for x in c["chevaux"]]
    sout = [x for x in soutenus(c) if x.get("excuse", "") == ""]
    of = next((x["num"] for x in c["chevaux"] if x.get("outsider_f")), None)
    if c["quinte"]:
        cinq = o[:5]
        if sout and sout[0]["num"] not in cinq: cinq = o[:4] + [sout[0]["num"]]
        elif of is not None and of not in cinq: cinq = o[:4] + [of]
        T.append((f'Quinté désordre <b class="mono">{"-".join(map(str, cinq))}</b>' + (" (avec le soutenu)" if sout and sout[0]["num"] in cinq and sout[0]["num"] not in o[:5] else " (avec l'outsider de la formule)" if of in cinq and of not in o[:5] else ""), MISE["QUINTE"], False, lambda a, s=set(cinq): s == set(a[:5])))
        # option « 2 bases + 4 compléments » (4 combinaisons, 8 €) : test 08/11 sur 1 032 quintés 2024-26, ordre de la formule :
        # quinté trouvé 3,7 %, un gain (bonus compris) 38 %, rendement −16 % (favoris : −37 %)
        b2, c4 = o[:2], o[2:6]
        T.append((f'Option quinté <b>2 bases + 4</b> : bases <b class="mono">{b2[0]}-{b2[1]}</b>, compléments <b class="mono">{"-".join(map(str, c4))}</b>', 8, True,
                  lambda a, b=set(b2), cc=set(c4): (b <= set(a[:5]) and len(cc & set(a[:5])) >= 2) or set(a[:3]) <= b | cc))   # gain = quinté ou bonus (4 sur 5, 3)
    if l[0] == "Lisible":
        if propose(c, "DEUX_SUR_QUATRE"): T.append((f'2 sur 4 <b class="mono">{o[0]}-{o[1]}</b>', MISE["2/4"], False, lambda a, s=set(o[:2]): s <= set(a[:4])))
        else: T.append((f'Simple placé <b class="mono">{o[0]}</b>', MISE["SP"], False, lambda a, n=o[0]: n in a[:3]))
        b = "TIERCE" if c["quinte"] else "TRIO"
        if propose(c, b): T.append((f'{"Tiercé" if b == "TIERCE" else "Trio"} désordre <b class="mono">{o[0]}-{o[1]}-{o[2]}</b> (bonus)', MISE[b], False, lambda a, s=set(o[:3]): s == set(a[:3])))
    elif l[0] != "Ouverte" and c["specialite"] == "TROT_ATTELE":
        T.append((f'Simple placé <b class="mono">{o[0]}</b>', MISE["SP"], False, lambda a, n=o[0]: n in a[:3]))
    # « 2 favoris + l'outsider de la formule » en trio (tiercé sur le quinté), test 07/11 sur 2025-26 avec les vrais rapports :
    # courses moyennes −12 % (réussite 3,8 %, 23 € en moyenne), lisibles −14 %, ouvertes −30 % → seulement sur les moyennes.
    if l[0] == "Moyenne" and of is not None and of not in o[:2]:
        b = "TIERCE" if c["quinte"] else "TRIO"
        if propose(c, b): T.append((f'{"Tiercé" if b == "TIERCE" else "Trio"} désordre <b class="mono">{o[0]}-{o[1]}-{of}</b> (2 favoris + outsider de la formule)', MISE[b], False, lambda a, s=frozenset([o[0], o[1], of]): s == set(a[:3])))
    # Déferré 4 pieds 1re fois (trot), cote du matin 15-60 : SG +23 % sur 2023-26 (gros rapports rares → 1 € seulement)
    for x in c["chevaux"]:
        ref = x["cote"] * math.exp(x.get("mouvement") or 0)
        if x.get("d4_1re") and 15 <= ref < 60:
            T.append((f'Simple gagnant <b class="mono">{x["num"]}</b> (déferré 4 pieds 1re fois, cote {x["cote"]:.0f})', MISE["D4"], False, lambda a, n=x["num"]: a[:1] == [n]))
    for x in sout:
        T.append((f'Simple gagnant <b class="mono">{x["num"]}</b> (soutenu sans excuse, cote {x["cote"]:.1f})', MISE["SG"], False, lambda a, n=x["num"]: a[:1] == [n]))
    for x, r, sl in candidats(c):
        if x.get("excuse", "") == "":
            T.append((f'Simple gagnant <b class="mono">{x["num"]}</b> <b>seulement si cote sous {sl:.1f}</b> au départ', MISE["SG"], True, lambda a, n=x["num"]: a[:1] == [n]))
    return T

def bloc_ticket(c):
    T = ticket(c)
    if not T: return '<p class="ticket"><b>Ticket :</b> rien à jouer sur cette course.</p>'
    fixe = sum(m for _, m, k, _f in T if not k); cond = sum(m for _, m, k, _f in T if k)
    li = "".join(f'<li>{t} : <b>{m} €</b>{" <small>(si condition)</small>" if k else ""}</li>' for t, m, k, _f in T)
    return f'<div class="ticket"><b>Ticket conseillé : {fixe} €{f" + {cond} € si conditions" if cond else ""}</b><ul>{li}</ul></div>'

# Outsiders oubliés (test 2025-26) : top 2 de la formule SANS cotes, délaissé par les parieurs.
# Trot attelé, cote finale 8-30 : simple gagnant +12,7 % ; autres disciplines, cote 15-60 : +30 %.
# Avec la cote du matin l'avantage disparaît : il faut que la cote soit encore dans la fourchette au départ.
def outsiders(c):
    if c.get("sans_cotes") or "chevaux" not in c: return []
    lo, hi = (8, 30) if c["specialite"] == "TROT_ATTELE" else (15, 60)
    return [(x, lo, hi) for x in c["chevaux"] if x.get("rang_fond", 99) <= 2 and lo <= x["cote"] < hi]
# Outsider soutenu (analyse « à l'envers » 2025-26) : cote 8-30, musique dans le quart le plus mauvais
# (moyenne pondérée ≥ 7,34) et cote qui a baissé de plus de 15 % depuis le matin → SG +3 % (2025), +6 % (2026).
# Revu le 05/11 sur 2023-2026 (France) : plat +10,6 %, trot monté +58 %, ensemble +17 % [IC +4 ; +32], positif chaque
# année ; trot attelé −6 % et obstacle −5 % → retirés.
def soutenus(c):
    if c.get("sans_cotes") or "chevaux" not in c or c["specialite"] not in ("PLAT", "TROT_MONTE"): return []
    return [x for x in c["chevaux"] if 8 <= x["cote"] < 30 and (x.get("mus_moy") or 0) >= 7.34 and (x.get("mouvement") or 0) > 0.15]

# Candidats « soutenus » : même profil (plat / trot monté, mauvaise musique) avec une cote du matin 8-35,
# pas encore en baisse. Seuil = cote du matin × e^-0,15 ≈ −14 % : à jouer seulement si la cote passe dessous au départ.
def exc(x):
    """★ si aucune excuse visible à la dernière course (profil le plus rentable : +20 % sur 2023-26)."""
    if "excuse" not in x: return ""
    return ' <b class="etoile">★ sans excuse visible</b>' if not x["excuse"] else f' <small>(excuse connue : {e(x["excuse"])}, moins intéressant)</small>'

def candidats(c):
    if c.get("sans_cotes") or "chevaux" not in c or c["specialite"] not in ("PLAT", "TROT_MONTE"): return []
    s = {x["num"] for x in soutenus(c)}; out = []
    for x in c["chevaux"]:
        if x["num"] in s or (x.get("mus_moy") or 0) < 7.34: continue
        ref = x["cote"] * math.exp(x.get("mouvement") or 0)   # cote du matin (approx.)
        if 8 <= ref < 35: out.append((x, ref, ref * math.exp(-0.15)))
    return out

try:  # test figé « Ajustement Claude » (ANALYSE_CLAUDE.md) : avis gelés avant le départ
    from ajustement_claude import geles
    CLAUDE = geles(J["date"])
except Exception:
    CLAUDE = {}

def bloc_claude(c):
    a = CLAUDE.get(c["course"])
    if not a: return ""
    k = 5 if c["quinte"] else 3
    if a["ordre"] == a["formule"]:
        return f'<p class="note">🤖 Claude (gelé {a["gel"][11:].replace(":", "h")}) : pas de changement. {e(a.get("avis", ""))}</p>'
    nom = {x["num"]: x["nom"] for x in c["chevaux"]}
    raisons = "".join(f'<li><b class="mono">{n}</b> {e(nom.get(int(n), ""))} : {e(r)}</li>' for n, r in a["raisons"].items())
    return (f'<div class="outsider"><b>🤖 Ordre ajusté par Claude</b> <small>(gelé à {a["gel"][11:].replace(":", "h")}, en test)</small> : '
            f'<b class="mono">{"-".join(map(str, a["ordre"][:k]))}</b> <small>(formule : {"-".join(map(str, a["formule"][:k]))})</small>'
            f'{"<p class=note>" + e(a["avis"]) + "</p>" if a.get("avis") else ""}<ul>{raisons}</ul>'
            '<p class="note">Test en cours : à suivre, pas à jouer tant que le verdict n\'est pas tombé.</p></div>')

def bloc_outsiders(c):
    o = outsiders(c); s = soutenus(c); k = candidats(c)
    if not o and not s and not k: return ""
    li = "".join(f'<li><span class="num">{x["num"]}</span> {e(x["nom"])} : cote actuelle {x["cote"]:.1f} → à jouer en simple gagnant <b>seulement si la cote est encore entre {lo} et {hi} juste avant le départ</b>.</li>'.replace(".0 ", " ") for x, lo, hi in o)
    h = ""
    if o: h += f'<div class="outsider"><b>Outsider oublié :</b><ul>{li}</ul><p class="note">Cheval classé dans les 2 premiers par la formule sans cotes (forme, jockey, entraîneur), mais délaissé par les parieurs. Piste en test : positive sur 2025-2026, pas encore confirmée en réel.</p></div>'
    if s:
        ls = "".join(f'<li><span class="num">{x["num"]}</span> {e(x["nom"])}{exc(x)} : cote {x["cote"]:.1f}, mauvaise musique mais cote en baisse depuis le matin → simple gagnant si la cote est encore entre 8 et 30 et toujours en baisse au départ.</li>' for x in s)
        h += f'<div class="outsider"><b>Outsider soutenu :</b><ul>{ls}</ul><p class="note">Profil « mauvaise musique + argent qui arrive », plat et trot monté : +17 % en simple gagnant sur 2023-2026. Piste en test.</p></div>'
    if k:
        lk = "".join(f'<li><span class="num">{x["num"]}</span> {e(x["nom"])}{exc(x)} : cote du matin {r:.1f} → simple gagnant <b>seulement si la cote passe sous {sl:.1f}</b> juste avant le départ.</li>' for x, r, sl in k)
        h += f'<div class="outsider"><b>Candidat soutenu :</b><ul>{lk}</ul><p class="note">Mauvaise musique en plat / trot monté. Si l\'argent arrive au dernier moment (cote sous le seuil), il devient « soutenu » : +17 % en simple gagnant sur 2023-2026. Sinon, on passe.</p></div>'
    return h

def entete(c, h2=True):
    titre = f"<h2>{e(c['hippodrome'])}</h2>" if h2 else f"<h4>{c['course'][c['course'].index('C'):]} · {e(c.get('nom_course',''))}</h4>"
    return f'''<header class="ch"><div><p class="eyebrow">{c['course']}{' · Quinté+' if c['quinte'] else ''}{badge(c)}</p>{titre}</div>
<dl><div><dt>Départ :</dt><dd>{heure(c)}</dd></div><div><dt>Discipline :</dt><dd>{SPE.get(c['specialite'], c['specialite'])}</dd></div>
<div><dt>Distance :</dt><dd>{c['distance']} m</dd></div><div><dt>Partants :</dt><dd>{c['partants']}</dd></div></dl></header>'''

def bloc_arrivee(c):
    a = ARR.get(c["course"])
    if not a or "chevaux" not in c or c.get("sans_cotes"): return ""
    o = [x["num"] for x in c["chevaux"]]; rang = {n: i for i, n in enumerate(o, 1)}
    cote = {x["num"]: x["cote"] for x in c["chevaux"]}
    k = 5 if c["quinte"] else 3
    def nom(n): return next((x["nom"] for x in c["chevaux"] if x["num"] == n), "")
    def place(n): return f"{a.index(n) + 1}{'er' if a.index(n) == 0 else 'e'}" if n in a else "non placé"
    cell_o = "".join(f'<td class="{"ok" if n in a[:k] else "ko"}">{n}</td>' for n in o[:k])
    cell_a = "".join(f'<td class="{"ok" if rang.get(n, 99) <= k else "ko"}">{n}</td>' for n in a[:k])
    tete = "".join(f"<th>{i}{'er' if i == 1 else 'e'}</th>" for i in range(1, k + 1))
    bien = [f'<b class="mono">{n}</b> {e(nom(n))} ({place(n)}, {rang[n]}{"er" if rang[n] == 1 else "e"} de l\'outil)' for n in a[:k] if rang.get(n, 99) <= k]
    rate = [f'<b class="mono">{n}</b> {e(nom(n))} ({place(n)}, seulement {rang[n]}e de l\'outil, cote {cote[n]:.1f})' if n in rang else f'<b class="mono">{n}</b> ({place(n)}, non classé par l\'outil)' for n in a[:k] if rang.get(n, 99) > k]
    sur = [f'<b class="mono">{n}</b> {e(nom(n))} ({rang[n]}{"er" if rang[n] == 1 else "e"} de l\'outil → {place(n)})' for n in o[:k] if n not in a[:k]]
    T = ticket(c); res = ""
    if T:
        res = "<p><b>Ticket :</b> " + " · ".join(f'{t} : ' + ('<span class="chip ok">gagné</span>' if f(a) else '<span class="chip ko">perdu</span>') + (" <small>(si joué)</small>" if kk else "") for t, m, kk, f in T) + "</p>"
    return (f'<div class="arrivee"><h3>Outil / arrivée : <span class="mono">{"-".join(map(str, a[:5]))}</span></h3>'
            f'<table class="cmp"><tr><th></th>{tete}</tr><tr><td>Outil</td>{cell_o}</tr><tr><td>Arrivée</td>{cell_a}</tr></table>'
            + (f'<p>✅ <b>Bien compris :</b> {" · ".join(bien)}</p>' if bien else "")
            + (f'<p>❌ <b>Pas vu :</b> {" · ".join(rate)}</p>' if rate else "")
            + (f'<p>⚠️ <b>Surestimé :</b> {" · ".join(sur)}</p>' if sur else "")
            + res + '</div>')

blocs_q, reunions = [], {}
for c in J["courses"]:
    if c.get("sans_cotes"):
        corps = '<p class="note">Cotes pas encore publiées : le pronostic apparaîtra à la prochaine mise à jour.</p>'
    elif c["quinte"]:
        combis = "".join(f'<li><span class="mono">{"-".join(map(str, k["chevaux"]))}</span> <small>{pct(k["p"],2)}</small></li>' for k in c.get("combinaisons", []))
        corps = f'''<h3>Classement par chance de finir dans les 5</h3>{table_chevaux(c)}
<p class="note">Les 8 premiers (fond teinté) forment le champ réduit conseillé. « Placé très joué » : les parieurs du simple placé misent beaucoup plus sur ce cheval que ceux du gagnant, un bon signe pour les places.</p>
<h3>Champs réduits</h3>{table_champs(c)}<p class="note">Probabilité que l'arrivée soit entièrement couverte par les chevaux pris. 8 chevaux = 56 combinaisons au quinté.</p>
<h3>Combinaisons les plus probables</h3><ol class="combis">{combis}</ol>'''
    else:
        o = [x["num"] for x in c["chevaux"]]; ch5 = next((x for x in c["champs"] if x["n"] == 5), None)
        reperes = [f'Simple placé : <b class="mono">{o[0]}</b> ({pct(c["chevaux"][0]["pt3"])} d\'être dans les 3)',
                   f'2 sur 4 : <b class="mono">{o[0]}-{o[1]}</b> ({pct(c["deux_sur_quatre_top2"])})' + ('' if propose(c, "DEUX_SUR_QUATRE") else NP),
                   f'Couplé placé : <b class="mono">{o[0]}-{o[1]}</b> ({pct(c["couple_place_top2"])})' + ('' if propose(c, "COUPLE_PLACE") else NP)]
        if ch5: reperes.append(f'Tiercé/trio avec 5 chevaux : <b class="mono">{"-".join(map(str, ch5["chevaux"]))}</b> ({pct(ch5["tierce"])})')
        corps = table_chevaux(c, n=6, classe_top=0) + '<ul class="reperes">' + "".join(f"<li>{r}</li>" for r in reperes) + "</ul>"
    html_c = f'<section class="course" id="{c["course"].lower()}" data-r="{c["reunion"]}">{entete(c, h2=True)}{bloc_arrivee(c)}{bloc_claude(c)}{conseil(c)}{bloc_ticket(c)}{bloc_outsiders(c)}{corps}</section>'
    if c["quinte"]: blocs_q.append(html_c)
    else: reunions.setdefault((c["reunion"], c["hippodrome"]), []).append(html_c)

# menus déroulants : réunion puis course (les données sont dans la page, le script n'affiche que la course choisie)
menu = {}
for c in J["courses"]:
    r = menu.setdefault(c["reunion"], {"nom": c["hippodrome"], "courses": []})
    r["courses"].append({"id": c["course"].lower(), "label": f"{'★ ' if (lisibilite(c) or ('',))[0] == 'Lisible' else ''}{c['course'][c['course'].index('C'):]} · {heure(c)} · {c.get('nom_course','')}{' · QUINTÉ+' if c['quinte'] else ''}{' · arrivée ' + '-'.join(map(str, ARR[c['course']][:5])) if c['course'] in ARR else ''}"})
for r in menu.values(): r["courses"].sort(key=lambda x: int(x["id"].split("c")[1]))
defaut = next((c["course"].lower() for c in J["courses"] if c["quinte"]), J["courses"][0]["course"].lower())
blocs_r = "".join(''.join(v) for _, v in sorted(reunions.items()))
script = """<script>
const MENU = %s, DEFAUT = "%s";
const selR = document.getElementById("sel-reunion"), selC = document.getElementById("sel-course");
function remplirCourses(r, choix) {
  selC.innerHTML = "";
  for (const c of MENU[r].courses) { const o = new Option(c.label, c.id); selC.add(o); }
  selC.value = choix && MENU[r].courses.some(c => c.id === choix) ? choix : MENU[r].courses[0].id;
}
function montrer(id) {
  document.querySelectorAll("section.course").forEach(s => { s.hidden = s.id !== id; });
}
function aller(id) {
  const s = document.getElementById(id); if (!s) id = DEFAUT;
  const r = document.getElementById(id).dataset.r;
  selR.value = r; remplirCourses(r, id); montrer(id);
}
for (const [r, v] of Object.entries(MENU)) selR.add(new Option("R" + r + " · " + v.nom, r));
selR.addEventListener("change", () => { remplirCourses(selR.value); location.hash = selC.value; });
selC.addEventListener("change", () => { location.hash = selC.value; });
addEventListener("hashchange", () => aller(location.hash.slice(1)));
document.getElementById("btn-quinte").addEventListener("click", () => { location.hash = DEFAUT; });
aller(location.hash.slice(1) || DEFAUT);
</script>""" % (json.dumps(menu, ensure_ascii=False), defaut)

if stats:
    s = pd.DataFrame(stats)
    st = f'''<div class="kpis"><div><b>{len(s)}</b><span>courses suivies</span></div><div><b>{pct(s.sg.mean())}</b><span>1er choix gagnant</span></div>
<div><b>{pct(s.sp.mean())}</b><span>1er choix placé</span></div><div><b>{pct(s.d24.mean())}</b><span>2 sur 4 avec les 2 premiers</span></div>
<div><b>{pct(s.t5.dropna().astype(float).mean())}</b><span>tiercé couvert avec 5 chevaux</span></div></div>'''
else:
    st = '<p class="note">Le suivi de toutes les courses commence avec cette journée.</p>'
rq = "".join(f'''<tr><td>{datetime.fromisoformat(q['date']).strftime('%d/%m')}</td><td>{e(q['hippo'])}</td><td class="mono">{'-'.join(map(str, q['arrivee']))}</td>
<td><span class="chip {'ok' if q['q8'] else 'ko'}">{'oui' if q['q8'] else 'non'}</span></td><td><span class="chip {'ok' if q['q7'] else 'ko'}">{'oui' if q['q7'] else 'non'}</span></td>
<td><span class="chip {'ok' if q['t5'] else 'ko'}">{'oui' if q['t5'] else 'non'}</span></td></tr>''' for q in quintes[:30])
suivi = f'''<section class="suivi" id="suivi"><h2>Suivi des résultats</h2>{st}
<h3>Quintés</h3><div class="scroll"><table class="tab"><thead><tr><th>Date</th><th>Hippodrome</th><th>Arrivée</th><th>Quinté avec 8</th><th>Quinté avec 7</th><th>Tiercé avec 5</th></tr></thead><tbody>{rq}</tbody></table></div></section>'''

lign = []
for c in sorted(J["courses"], key=lambda c: str(c.get("heure", ""))):
    if (lisibilite(c) or ("",))[0] != "Lisible": continue
    o = [x["num"] for x in c["chevaux"]]; fini = c["course"] in ARR
    res = ""
    if fini:
        a = ARR[c["course"]]
        res = f' <span class="chip {"ok" if len(set(o[:2]) & set(a[:4])) >= 2 else "ko"}">2 sur 4 {"gagné" if len(set(o[:2]) & set(a[:4])) >= 2 else "perdu"}</span>'
        if not propose(c, "DEUX_SUR_QUATRE"):
            res = f' <span class="chip {"ok" if o[0] in a[:3] else "ko"}">placé {"gagné" if o[0] in a[:3] else "perdu"}</span>'
    lign.append(f'<li><a href="#{c["course"].lower()}">{c["course"]} · {heure(c)} · {e(c["hippodrome"])}</a> : {f'2 sur 4 <b class="mono">{o[0]}-{o[1]}</b> ({pct(c["deux_sur_quatre_top2"])}) · ' if propose(c, "DEUX_SUR_QUATRE") else ''}simple placé <b class="mono">{o[0]}</b> ({pct(c["chevaux"][0]["pt3"])}){res}</li>')
pan = []; tf = tc = 0
for c in sorted(J["courses"], key=lambda c: str(c.get("heure", ""))):
    if c["course"] in ARR: continue
    T = ticket(c)
    if not T: continue
    f_ = sum(m for _, m, k, _f in T if not k); k_ = sum(m for _, m, k, _f in T if k); tf += f_; tc += k_
    pan.append(f'<li><a href="#{c["course"].lower()}">{c["course"]} · {heure(c)} · {e(c["hippodrome"])}</a> : ' + " · ".join(f'{t} ({m} €{" si condition" if k else ""})' for t, m, k, _f in T) + '</li>')
panier = (f'<section class="suivi lisibles"><h2>Panier du jour (courses à venir) : {tf} € + {tc} € si conditions</h2><ul class="reperes">{"".join(pan)}</ul>'
    '<p class="note">Recalculé à chaque mise à jour avec les dernières cotes. « Si condition » : à jouer uniquement si la cote affichée juste avant le départ est sous le seuil. Mises minimales : simple 2 €, 2 sur 4 3 €, trio/tiercé 1 €, quinté 2 €. Seul le simple gagnant sur les soutenus a été gagnant sur 2023-26 ; le reste perd moins que la moyenne mais perd.</p></section>') if pan else ""
encadre_lisibles = panier + ((f'<section class="suivi lisibles"><h2>Courses lisibles du jour</h2><ul class="reperes">{"".join(lign)}</ul>'
    '<p class="note">Courses où l\'outil est le plus sûr de lui (★ dans le menu). Sur 2025-2026, c\'est là que les paris perdent le moins : 2 sur 4 des deux premiers ≈ −9 %, simple placé du 1er choix ≈ −5 %. Aucun pari n\'y a été gagnant sur la durée.</p></section>') if lign else "")
lo_ = []
for c in sorted(J["courses"], key=lambda c: str(c.get("heure", ""))):
    for x, lo, hi in outsiders(c):
        res = ""
        if c["course"] in ARR:
            a = ARR[c["course"]]; pl = a.index(x["num"]) + 1 if x["num"] in a else None
            res = f' <span class="chip {"ok" if pl == 1 else "ko"}">{"gagné" if pl == 1 else (f"{pl}e" if pl else "non classé")}</span>'
        lo_.append(f'<li><a href="#{c["course"].lower()}">{c["course"]} · {heure(c)} · {e(c["hippodrome"])}</a> : <b class="mono">{x["num"]}</b> {e(x["nom"])}, à jouer si cote entre {lo} et {hi} au départ{res}</li>')
for c in sorted(J["courses"], key=lambda c: str(c.get("heure", ""))):
    for x in soutenus(c):
        res = ""
        if c["course"] in ARR:
            a = ARR[c["course"]]; pl = a.index(x["num"]) + 1 if x["num"] in a else None
            res = f' <span class="chip {"ok" if pl == 1 else "ko"}">{"gagné" if pl == 1 else (f"{pl}e" if pl else "non classé")}</span>'
        lo_.append(f'<li><a href="#{c["course"].lower()}">{c["course"]} · {heure(c)} · {e(c["hippodrome"])}</a> : <b class="mono">{x["num"]}</b> {e(x["nom"])}{exc(x)} (soutenu : mauvaise musique, cote en baisse){res}</li>')
for c in sorted(J["courses"], key=lambda c: str(c.get("heure", ""))):
    for x, r, sl in candidats(c):
        res = ""
        if c["course"] in ARR:
            a = ARR[c["course"]]; pl = a.index(x["num"]) + 1 if x["num"] in a else None
            res = f' <span class="chip {"ok" if pl == 1 else "ko"}">{"gagné" if pl == 1 else (f"{pl}e" if pl else "non classé")}</span>'
        lo_.append(f'<li><a href="#{c["course"].lower()}">{c["course"]} · {heure(c)} · {e(c["hippodrome"])}</a> : <b class="mono">{x["num"]}</b> {e(x["nom"])}{exc(x)}, candidat : jouer si cote sous <b>{sl:.1f}</b> au départ (matin {r:.1f}){res}</li>')
if lo_:
    encadre_lisibles += (f'<section class="suivi lisibles"><h2>Outsiders à surveiller</h2><ul class="reperes">{"".join(lo_)}</ul>'
        '<p class="note">« Oubliés » : chevaux que la formule sans cotes place dans ses 2 premiers mais que les parieurs délaissent. « Soutenus » : mauvaise musique mais cote en baisse depuis le matin (plat et trot monté : +17 % sur 2023-26). « Candidats » : même profil, à jouer seulement si la cote passe sous le seuil juste avant le départ. Oubliés, sur 2025-2026 en simple gagnant : +12,7 % en trot attelé (cote finale 8-30), +30 % ailleurs (cote finale 15-60), mais seulement si la cote est encore dans la fourchette au départ : avec la cote du matin, l\'avantage disparaît. Piste en test, petites mises.</p></section>')
jour = datetime.fromisoformat(J["date"]).strftime("%A %d %B %Y")
for k, v in FR.items(): jour = jour.replace(k, v)
maj = datetime.now(PARIS).strftime("%d/%m/%Y à %Hh%M")
css = Path(__file__).with_name("page_style.css").read_text()
page = f'''<title>Pronostics du jour</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&family=Source+Sans+3:wght@400;600&family=IBM+Plex+Mono:wght@500&display=swap">
<style>{css}</style>
<main>
<div class="top"><p class="eyebrow">Pronostic statistique · mis à jour le {maj}</p><h1>Courses du {jour}</h1>
<p>Toutes les courses françaises, quinté en tête. Probabilités calculées à partir des cotes PMU, des masses d'enjeux et d'un modèle appris sur 56 000 courses depuis 2023.</p>
<div class="choix"><label for="sel-reunion">Réunion :</label><select id="sel-reunion"></select>
<label for="sel-course">Course :</label><select id="sel-course"></select>
<button id="btn-quinte" type="button" class="pill q">Voir le quinté</button></div></div>
{encadre_lisibles}
{''.join(blocs_q)}
{blocs_r}
{suivi}
<footer><p>Repères du backtest 2025-2026 : avec 8 chevaux, le quinté désordre est couvert environ une fois sur 5 ; sur l'ensemble des courses, le 1er choix gagne environ une fois sur 3 et finit placé 6 fois sur 10, comme le favori des cotes. Aucune formule ne garantit une arrivée, et jouer systématiquement a toujours coûté plus qu'il n'a rapporté.</p>
<p>Jouer comporte des risques : endettement, dépendance. Appelez le 09 74 75 13 13 (appel non surtaxé).</p></footer>
</main>
{script}'''
Path(sys.argv[1]).write_text(page)
print("page écrite", sys.argv[1], len(page) // 1024, "Ko")
