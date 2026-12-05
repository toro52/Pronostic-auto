"""Collecte des données PMU (API publique turfinfo) : programmes, partants, arrivées, rapports.

Usage :
    python collect.py --debut 2023-01-01 --fin 2026-10-31

Les réponses brutes sont mises en cache dans data/raw/ (une fois téléchargée, une journée
n'est plus redemandée), puis aplaties dans data/partants.parquet (une ligne par cheval et
par course) et data/rapports.parquet (une ligne par combinaison payée).

Noms de champs vérifiés sur la journée réelle du 31/10/2026 (Deauville R1C1).
Unités : dividendes et gains en centimes, handicapPoids en hectogrammes (580 = 58 kg),
cotes (dernierRapportDirect/Reference.rapport) en euros décimaux.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

BASE = "https://online.turfinfo.api.pmu.fr/rest/client/1/programme"
ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "Mozilla/5.0 (projet perso d'analyse hippique)"


def _get(url: str, cache: Path, pause: float = 0.3, use_cache: bool = True):
    if use_cache and cache.exists():
        txt = cache.read_text()
        return json.loads(txt) if txt else None
    for essai in range(4):
        try:
            r = SESSION.get(url, timeout=20)
            if r.status_code == 204 or r.status_code == 404:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text("")
                return None
            r.raise_for_status()
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(r.text)
            time.sleep(pause)
            return r.json()
        except requests.RequestException:
            time.sleep(2 ** (essai + 1))
    return None


def jour(d: date, avec_arrivee: bool = True, use_cache: bool = True):
    """avec_arrivee=False : récupère aussi les courses non courues (pronostics du jour)."""
    ds = d.strftime("%d%m%Y")
    prog = _get(f"{BASE}/{ds}", RAW / ds / "programme.json", use_cache=use_cache)
    if not prog:
        return [], []
    lignes, rapports = [], []
    for reu in prog.get("programme", {}).get("reunions", []):
        r = reu.get("numOfficiel")
        hippo = (reu.get("hippodrome") or {}).get("code")
        pays = (reu.get("pays") or {}).get("code")
        for c in reu.get("courses", []):
            n = c.get("numOrdre")
            arrivee = c.get("ordreArrivee") or []
            if not arrivee and avec_arrivee:  # course non courue / annulée
                continue
            place_par_num = {}
            for rang, groupe in enumerate(arrivee, start=1):
                for num in groupe:  # ex-aequo : même rang
                    place_par_num[num] = rang
            course = dict(
                date=d.isoformat(), reunion=r, course=n, hippodrome=hippo, pays=pays,
                course_id=f"{d.isoformat()}_R{r}C{n}",
                discipline=c.get("discipline"), specialite=c.get("specialite"),
                distance=c.get("distance"), corde=c.get("corde"),
                terrain=(c.get("penetrometre") or {}).get("intitule"),
                penetrometre=(c.get("penetrometre") or {}).get("valeurMesure"),
                categorie=c.get("categorieParticularite"), type_piste=c.get("typePiste"),
                condition_age=c.get("conditionAge"), condition_sexe=c.get("conditionSexe"), allocation=c.get("montantPrix"),
                nb_partants=c.get("nombreDeclaresPartants"), heure=c.get("heureDepart"),
                quinte=any("QUINTE" in (p.get("typePari") or "") for p in c.get("paris", [])),
            )
            part = _get(f"{BASE}/{d.strftime('%d%m%Y')}/R{r}/C{n}/participants",
                        RAW / ds / f"R{r}C{n}_participants.json", use_cache=use_cache)
            for p in (part or {}).get("participants", []):
                g = p.get("gainsParticipant") or {}
                lignes.append({
                    **course,
                    "num": p.get("numPmu"), "nom": p.get("nom"), "age": p.get("age"),
                    "sexe": p.get("sexe"), "race": p.get("race"), "statut": p.get("statut"),
                    "jockey": p.get("driver") or p.get("jockey"),
                    "entraineur": p.get("entraineur"), "proprietaire": p.get("proprietaire"),
                    "eleveur": p.get("eleveur"), "pere": p.get("nomPere"),
                    "mere": p.get("nomMere"), "pere_mere": p.get("nomPereMere"),
                    "handicap_valeur": p.get("handicapValeur"),
                    "corde_num": p.get("placeCorde"), "musique": p.get("musique"),
                    "nb_courses": p.get("nombreCourses"), "nb_victoires": p.get("nombreVictoires"),
                    "nb_places": p.get("nombrePlaces"),
                    "gains_carriere": g.get("gainsCarriere"), "gains_annee": g.get("gainsAnneeEnCours"),
                    "gains_annee_prec": g.get("gainsAnneePrecedente"),
                    "handicap_distance": p.get("handicapDistance"),
                    "poids": p.get("handicapPoids") or p.get("poidsConditionMonte"),
                    "oeilleres": p.get("oeilleres"), "deferre": p.get("deferre"),
                    "jockey_change": p.get("driverChange"), "inedit": p.get("indicateurInedit"),
                    "cote_ref": (p.get("dernierRapportReference") or {}).get("rapport"),
                    "cote": (p.get("dernierRapportDirect") or {}).get("rapport"),
                    "place": place_par_num.get(p.get("numPmu"), p.get("ordreArrivee")),
                    "incident": p.get("incident"),
                    "reduction_km": p.get("reductionKilometrique"),
                })
            if not arrivee:
                continue
            rap = _get(f"{BASE}/{ds}/R{r}/C{n}/rapports-definitifs",
                       RAW / ds / f"R{r}C{n}_rapports.json")
            for pari in rap or []:
                for x in pari.get("rapports", []):
                    rapports.append(dict(
                        course_id=course["course_id"], type_pari=pari.get("typePari"),
                        mise_base=pari.get("miseBase"), combinaison=x.get("combinaison"),
                        libelle=x.get("libelle"),
                        dividende_1e=x.get("dividendePourUnEuro"), dividende=x.get("dividende"),
                    ))
    return lignes, rapports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debut", required=True)
    ap.add_argument("--fin", required=True)
    a = ap.parse_args()
    d, fin = date.fromisoformat(a.debut), date.fromisoformat(a.fin)
    toutes, tous_rap = [], []
    while d <= fin:
        l, r = jour(d)
        toutes += l
        tous_rap += r
        print(d, len(l), "partants")
        d += timedelta(days=1)
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    pd.DataFrame(toutes).to_parquet(out / "partants.parquet", index=False)
    pd.DataFrame(tous_rap).to_parquet(out / "rapports.parquet", index=False)


if __name__ == "__main__":
    main()
