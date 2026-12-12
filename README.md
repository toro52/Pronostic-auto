# Pronostic du jour — version automatique

Copie de l'outil de pronostic hippique qui tourne **seule sur GitHub**, sans Claude.

- Page du jour : https://toro52.github.io/Pronostic-auto/
- Mise à jour : 11 h 15, puis toutes les heures de 12 h 47 à 19 h 47 (heure de Paris, heure d'hiver ; voir `.github/workflows/pronostic.yml`).
- Relancer à la main : onglet **Actions** → « Pronostic du jour (sans Claude) » → **Run workflow**.
- Chaque passage : mise à jour de l'historique PMU, formule (réentraînée), page. Les données d'un passage à l'autre sont gardées dans le cache GitHub ; s'il disparaît, l'historique du dépôt est rattrapé automatiquement.
- L'étape « Ajustement Claude » n'existe pas ici : la page montre la formule seule.

Source : API publique PMU. Le code de référence reste dans le dépôt privé `pronostics-hippiques`.

## Outil « Analyse » (IA v8) sans Claude

Les tâches `autonome-*.yml` font tourner ici (minutes gratuites, dépôt public) l'IA v8 du matin, les relevés PMU et l'historique de nuit du projet Analyse. Le code, le modèle et les données restent dans le dépôt privé `pronostics-hippiques` (dossier `autonome/`, branche `donnees`), lus avec le secret **PRIVE** (jeton GitHub limité à ce dépôt, droit « Contents : lecture et écriture »).

GitHub ne lance les tâches programmées qu'environ une fois par jour : `autonome-relais.yml` tourne donc en continu et lance les trois autres à leur heure (nuit 6h23, v8 9h13, relevés 10h-22h). Pour l'arrêter : onglet **Actions** → « Sans Claude : relais » → **Disable workflow**.
