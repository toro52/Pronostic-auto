"""Construit la page HTML « Quinté du jour » à partir de data/quinte_du_jour.json et du suivi des jours passés.
python page_quinte.py SORTIE.html"""
import json, sys, html
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pandas as pd

PARIS = timezone(timedelta(hours=1))
J = json.loads(Path("data/quinte_du_jour.json").read_text())
Path("data/predictions").mkdir(exist_ok=True)
Path(f"data/predictions/{J['date']}.json").write_text(json.dumps(J, ensure_ascii=False))

# --- suivi : compare chaque pronostic passé à l'arrivée réelle -------------------------------
part = pd.read_parquet("data/partants.parquet", columns=["date", "course_id", "num", "place"])
suivi = []
for f in sorted(Path("data/predictions").glob("*.json")):
    p = json.loads(f.read_text())
    for c in p["courses"]:
        cid = f"{p['date']}_{c['course']}"
        a = part[part.course_id == cid].assign(pl=lambda x: pd.to_numeric(x.place, errors="coerce")).dropna(subset=["pl"])
        if len(a) < 5: continue
        arr = a.sort_values("pl").num.astype(int).tolist()[:5]
        champ = {ch["n"]: set(ch["chevaux"]) for ch in c["champs"]}
        suivi.append(dict(date=p["date"], hippo=c["hippodrome"], arrivee=arr,
                          q8=set(arr) <= champ.get(8, set()), q7=set(arr) <= champ.get(7, set()),
                          t5=set(arr[:3]) <= champ.get(5, set()), top8=c["champs"][-1]["chevaux"]))
suivi.sort(key=lambda r: r["date"], reverse=True)

def pct(x, d=0): return "—" if x is None else f"{x*100:.{d}f} %".replace(".", ",")
def e(s): return html.escape(str(s))
maj = datetime.now(PARIS).strftime("%d/%m/%Y à %Hh%M")
jour = datetime.fromisoformat(J["date"]).strftime("%A %d %B %Y")
FR = {"Monday": "lundi", "Tuesday": "mardi", "Wednesday": "mercredi", "Thursday": "jeudi", "Friday": "vendredi", "Saturday": "samedi", "Sunday": "dimanche",
      "January": "janvier", "February": "février", "March": "mars", "April": "avril", "May": "mai", "June": "juin", "July": "juillet",
      "August": "août", "September": "septembre", "October": "octobre", "November": "novembre", "December": "décembre"}
for k, v in FR.items(): jour = jour.replace(k, v)
SPE = {"PLAT": "Plat", "TROT_ATTELE": "Trot attelé", "TROT_MONTE": "Trot monté", "OBSTACLE": "Obstacle"}

blocs = []
for c in J["courses"]:
    try: h = datetime.fromtimestamp(int(c["heure"]) / 1000, PARIS).strftime("%Hh%M")
    except Exception: h = ""
    mx = max(x["pt5"] for x in c["chevaux"])
    lignes = []
    for i, x in enumerate(c["chevaux"], 1):
        sig = ""
        if x.get("place_vs_gagnant") is not None:
            if x["place_vs_gagnant"] > 0.4: sig = '<span class="tag up">placé très joué</span>'
            elif x["place_vs_gagnant"] < -0.1: sig = '<span class="tag down">placé délaissé</span>'
        lignes.append(f'''<tr class="{'in8' if i <= 8 else ''}"><td class="rk">{i}</td><td><span class="num">{x['num']}</span></td>
<td class="nom">{e(x['nom'])} {sig}</td><td class="r">{x['cote']:.1f}</td><td class="r">{pct(x['p1'],1)}</td>
<td class="barcell"><div class="bar"><i style="width:{x['pt5']/mx*100:.0f}%"></i></div><span>{pct(x['pt5'])}</span></td></tr>''')
    champs = "".join(f'''<tr><td><b>{ch['n']}</b> <span class="mono">{'-'.join(map(str, ch['chevaux']))}</span></td>
<td class="r">{pct(ch['quinte'],1)}</td><td class="r">{pct(ch['quarte'],1)}</td><td class="r">{pct(ch['tierce'],1)}</td><td class="r">{pct(ch['deux_sur_quatre'])}</td></tr>''' for ch in c["champs"])
    combis = "".join(f'<li><span class="mono">{"-".join(map(str, k["chevaux"]))}</span> <small>{pct(k["p"],2)}</small></li>' for k in c["combinaisons"])
    blocs.append(f'''<section class="course">
<header class="ch"><div><p class="eyebrow">{c['course']} · Quinté+</p><h2>{e(c['hippodrome'])}</h2></div>
<dl><div><dt>Départ</dt><dd>{h}</dd></div><div><dt>Discipline</dt><dd>{SPE.get(c['specialite'], c['specialite'])}</dd></div>
<div><dt>Distance</dt><dd>{c['distance']} m</dd></div><div><dt>Partants</dt><dd>{c['partants']}</dd></div></dl></header>
<h3>Classement par chance de finir dans les 5</h3>
<div class="scroll"><table class="tab"><thead><tr><th>Rang</th><th>N°</th><th>Cheval</th><th class="r">Cote</th><th class="r">Gagner</th><th>Dans les 5</th></tr></thead><tbody>{''.join(lignes)}</tbody></table></div>
<p class="note">Les 8 premiers (fond teinté) forment le champ réduit conseillé. « Placé très joué » : les parieurs du simple placé misent beaucoup plus sur ce cheval que ceux du gagnant, un bon signe pour les 4e et 5e places.</p>
<h3>Champs réduits</h3>
<div class="scroll"><table class="tab"><thead><tr><th>Chevaux pris</th><th class="r">Quinté désordre</th><th class="r">Quarté désordre</th><th class="r">Tiercé désordre</th><th class="r">2 sur 4</th></tr></thead><tbody>{champs}</tbody></table></div>
<p class="note">Probabilité que l'arrivée soit entièrement couverte par les chevaux pris. 8 chevaux = 56 combinaisons au quinté.</p>
<h3>Combinaisons les plus probables</h3><ol class="combis">{combis}</ol>
</section>''')

if suivi:
    rows = "".join(f'''<tr><td>{datetime.fromisoformat(s['date']).strftime('%d/%m')}</td><td>{e(s['hippo'])}</td><td class="mono">{'-'.join(map(str, s['arrivee']))}</td>
<td><span class="chip {'ok' if s['q8'] else 'ko'}">{'oui' if s['q8'] else 'non'}</span></td><td><span class="chip {'ok' if s['q7'] else 'ko'}">{'oui' if s['q7'] else 'non'}</span></td>
<td><span class="chip {'ok' if s['t5'] else 'ko'}">{'oui' if s['t5'] else 'non'}</span></td></tr>''' for s in suivi[:30])
    n8 = sum(s["q8"] for s in suivi)
    suivi_html = f'''<section class="suivi"><h2>Suivi des pronostics</h2><p class="note">{n8} quinté(s) désordre couvert(s) par les 8 chevaux sur {len(suivi)} course(s) suivie(s).</p>
<div class="scroll"><table class="tab"><thead><tr><th>Date</th><th>Hippodrome</th><th>Arrivée</th><th>Quinté avec 8</th><th>Quinté avec 7</th><th>Tiercé avec 5</th></tr></thead><tbody>{rows}</tbody></table></div></section>'''
else:
    suivi_html = '<section class="suivi"><h2>Suivi des pronostics</h2><p class="note">Le suivi démarre avec ce premier quinté : chaque arrivée sera comparée au pronostic du jour.</p></section>'

page = f'''<title>Quinté du jour</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&family=Source+Sans+3:wght@400;600&family=IBM+Plex+Mono:wght@500&display=swap">
<style>
/* Mise en page : une colonne façon programme de courses, tableau des partants au centre */
:root {{ --bg:#f3f5f1; --paper:#ffffff; --ink:#15302a; --muted:#5d6f69; --line:#d9e0db; --accent:#b5651d; --tint:#e8efe9; --ok:#2f7d4f; --ko:#a33a3a;
  --display:"Barlow Condensed","Arial Narrow",sans-serif; --body:"Source Sans 3",system-ui,sans-serif; --mono:"IBM Plex Mono",ui-monospace,monospace; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#0f1a17; --paper:#15231f; --ink:#e6eee9; --muted:#9db0a8; --line:#2a3b35; --accent:#e0954f; --tint:#1d3029; --ok:#5fbf86; --ko:#e07b7b; color-scheme:dark }} }}
:root[data-theme="dark"] {{ --bg:#0f1a17; --paper:#15231f; --ink:#e6eee9; --muted:#9db0a8; --line:#2a3b35; --accent:#e0954f; --tint:#1d3029; --ok:#5fbf86; --ko:#e07b7b; color-scheme:dark }}
body {{ background:var(--bg); color:var(--ink); font-family:var(--body); font-size:16px; line-height:1.5;
  padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); padding-block:24px 48px; }}
main {{ max-width:860px; margin:0 auto; display:flex; flex-direction:column; gap:28px; }}
.top {{ display:flex; flex-direction:column; gap:4px; }}
.top h1 {{ font-family:var(--display); font-size:clamp(2.2rem, 7vw, 3.4rem); line-height:1; margin:0; letter-spacing:.01em; text-wrap:balance; }}
.top p {{ margin:0; color:var(--muted); }}
.eyebrow {{ font-family:var(--mono); font-size:.75rem; letter-spacing:.08em; text-transform:uppercase; color:var(--accent); margin:0; }}
.course, .suivi {{ background:var(--paper); border:1px solid var(--line); border-radius:6px; padding:20px; display:flex; flex-direction:column; gap:12px; min-width:0; }}
.ch {{ display:flex; flex-wrap:wrap; justify-content:space-between; gap:16px; align-items:flex-end; border-bottom:2px solid var(--ink); padding-bottom:12px; }}
h2 {{ font-family:var(--display); font-size:2rem; margin:0; line-height:1.05; }}
h3 {{ font-family:var(--display); font-size:1.25rem; margin:8px 0 0; letter-spacing:.02em; }}
dl {{ display:flex; flex-wrap:wrap; gap:20px; margin:0; }}
dt {{ font-size:.7rem; text-transform:uppercase; letter-spacing:.08em; color:var(--muted); }}
dd {{ margin:0; font-family:var(--mono); font-size:1rem; }}
.scroll {{ overflow-x:auto; }}
.tab {{ width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; font-size:.95rem; }}
.tab th {{ text-align:left; font-size:.7rem; text-transform:uppercase; letter-spacing:.07em; color:var(--muted); font-weight:600; padding:6px 8px; border-bottom:1px solid var(--line); white-space:nowrap; }}
.tab td {{ padding:7px 8px; border-bottom:1px solid var(--line); vertical-align:middle; }}
.tab .r {{ text-align:right; white-space:nowrap; }}
tr.in8 td {{ background:var(--tint); }}
.rk {{ color:var(--muted); font-family:var(--mono); font-size:.85rem; }}
.num {{ display:inline-grid; place-items:center; min-width:1.9em; height:1.9em; border-radius:4px; background:var(--ink); color:var(--paper); font-family:var(--mono); font-size:.85rem; }}
.nom {{ font-weight:600; }}
.barcell {{ display:flex; align-items:center; gap:8px; min-width:150px; }}
.bar {{ flex:1; height:8px; background:var(--line); border-radius:4px; overflow:hidden; }}
.bar i {{ display:block; height:100%; background:var(--accent); }}
.barcell span {{ font-family:var(--mono); font-size:.85rem; min-width:3.2em; text-align:right; }}
.tag {{ font-weight:400; font-size:.72rem; padding:1px 6px; border-radius:3px; margin-left:4px; white-space:nowrap; }}
.tag.up {{ color:var(--ok); border:1px solid var(--ok); }} .tag.down {{ color:var(--muted); border:1px solid var(--line); }}
.mono {{ font-family:var(--mono); font-size:.9rem; }}
.note {{ color:var(--muted); font-size:.88rem; margin:0; max-width:68ch; }}
.combis {{ margin:0; padding-left:1.4em; display:grid; gap:4px; }}
.combis small {{ color:var(--muted); margin-left:6px; }}
.chip {{ font-size:.75rem; padding:2px 8px; border-radius:10px; font-weight:600; }}
.chip.ok {{ color:var(--paper); background:var(--ok); }} .chip.ko {{ color:var(--ko); border:1px solid var(--ko); }}
footer {{ color:var(--muted); font-size:.82rem; max-width:68ch; display:grid; gap:6px; }}
</style>
<main>
<div class="top"><p class="eyebrow">Pronostic statistique · mis à jour le {maj}</p><h1>Quinté du {jour}</h1>
<p>Probabilités calculées à partir des cotes PMU, des masses d'enjeux et d'un modèle appris sur 56 000 courses depuis 2023.</p></div>
{''.join(blocs)}
{suivi_html}
<footer><p>Repères du backtest (667 quintés de 2025-2026) : avec 8 chevaux, le quinté désordre est couvert environ une fois sur 5, avec 7 chevaux une fois sur 10. Aucune formule ne garantit une arrivée, et jouer chaque quinté a toujours coûté plus qu'il n'a rapporté.</p>
<p>Jouer comporte des risques : endettement, dépendance. Appelez le 09 74 75 13 13 (appel non surtaxé).</p></footer>
</main>'''
Path(sys.argv[1]).write_text(page)
print("page écrite", sys.argv[1])
