"""Rapports définitifs tels que payés sur l'appli PMU (masse en ligne « e- »).
L'utilisateur joue sur l'appli : pour ses bilans de paris réels, utiliser ces rapports.
Repli sur la masse nationale si la course n'a pas de rapports en ligne.
Renvoie {typePari sans 'E_': {combinaison: rapport pour 1 €}} et 'masse' ('e' ou 'nat')."""
import json, urllib.request
URL = 'https://online.turfinfo.api.pmu.fr/rest/client/1/programme/{D}/R{R}/C{C}/rapports-definitifs'
def _get(u):
    return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'}), timeout=30))
def rapports(D, R, C, en_ligne=True):
    """D = 'JJMMAAAA'. Libellés gardés à part (ordre/désordre/bonus/tirelire) dans div['_lib']."""
    for q, masse in ((['?specialisation=INTERNET', 'e'], ) if en_ligne else ()) + ((('', 'nat'),)):
        try: rap = _get(URL.format(D=D, R=R, C=C) + q)
        except Exception: continue
        if not rap: continue
        div = {'_lib': {}, 'masse': masse}
        for r in rap:
            t = r['typePari'].removeprefix('E_')
            for x in r.get('rapports', []):
                v = x['dividendePourUnEuro'] / 100
                if 'Tirelire' not in x['libelle']: div.setdefault(t, {}).setdefault(x['combinaison'], v)  # combinés : préférer _lib
                div['_lib'].setdefault(t, []).append((x['libelle'], x['combinaison'], v))
        return div
    return {}
if __name__ == '__main__':
    import sys; d = rapports(*sys.argv[1:4]); print(d.get('masse')); print(d.get('_lib', {}).get('QUINTE_PLUS'))
