# Test figé « Ajustement Claude »

Validé par Salut le 05/12/2026. **Ces règles ne se modifient jamais pendant le test.** Une nouvelle idée = un nouveau test.

## Question
Un Claude qui relit chaque course française juste avant le départ (cotes qui bougent, avis de l'entraîneur,
commentaires, style de course) classe-t-il mieux l'arrivée que la formule seule ?

## Quand
À chaque « Pronostics : mise à jour horaire » (h+47, 12h-19h), juste après `routine.sh` :
les courses qui partent entre 5 et 75 minutes plus tard. Chaque course est analysée **une seule fois** puis gelée.

## Marche à suivre (Claude, dans le dossier /home/user/run_hippisme)
1. `python3 ajustement_claude.py dossier` → si `RIEN_A_ANALYSER`, s'arrêter là.
2. Pour chaque course du dossier, décider en 2-3 phrases, sans chercher ailleurs que le dossier :
   - **Signaux qui justifient de monter un cheval** : cote en nette baisse depuis le matin (argent qui rentre),
     avis entraîneur POSITIF, commentaire récent montrant une course gênée ou une fin de course forte, style adapté
     (ex. meneur sur petit parcours), formule sans cotes (« rang sans cotes ») bien meilleure que son rang.
   - **Signaux qui justifient de descendre un cheval** : cote en nette hausse, avis NEGATIF, commentaire de faute
     ou de fin de course sans ressort, style défavorable.
   - **Dans le doute, ne rien changer.** Ne pas bouger un cheval sur une impression ou sur son nom.
3. Écrire la proposition dans `/tmp/proposition.json`, une entrée par course du dossier (même inchangée) :
   ```json
   {"R1C4": {"ordre": [15, 6, 13, 11, 5, 10, 4, 3, 2, 1, 14, 9, 7, 12, 8, 16],
             "raisons": {"6": "cote 9,1→7,6 et avis entraîneur positif"},
             "avis": "Course ouverte, le 6 attire l'argent depuis le matin."}}
   ```
   `ordre` = tous les partants, du meilleur au moins bon.
4. `python3 ajustement_claude.py geler /tmp/proposition.json` → doit afficher `GEL_OK`.
   Si une course est `REFUSÉ`, corriger la proposition selon le message et relancer (une seule fois).
5. Regénérer la page : `python3 page_jour.py /mnt/project-files/hippisme/page/quinte.html`, puis la republier.

## Règles fixes (vérifiées par le script, gel refusé sinon)
- Un cheval monte ou descend de **2 rangs au plus** par rapport à la formule.
- Tout cheval qui **monte**, ou qui **descend de 2 rangs**, a une raison écrite.
- Gel **au plus tard 5 minutes avant le départ** ; une course gelée ne se modifie plus.
- Les avis gelés sont dans `/mnt/project-files/hippisme/data/ajustements/AAAA-MM-JJ.json`.

## Mesure et verdict
- Bilan du soir : `python3 ajustement_claude.py bilan`.
- Par course où Claude a changé l'ordre : points = chevaux de son top k dans les k premiers de l'arrivée
  (k = 5 au quinté, 3 sinon) + 1 si son 1er gagne ; même calcul pour la formule ; on compare les deux.
- **Verdict à 300 courses modifiées** : GAGNÉ si l'écart moyen est positif et z ≥ 2, sinon « non prouvé ».
- **Arrêt anticipé** dès 100 courses modifiées si z ≤ −2 (Claude dégrade la formule).
- Les avis de Claude restent affichés sur la page pendant le test, mais **aucun pari ne change** tant que le verdict n'est pas GAGNÉ.
