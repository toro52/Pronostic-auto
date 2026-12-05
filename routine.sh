#!/bin/bash
# Exécution quotidienne : mise à jour de l'historique, pronostic quinté du jour, page HTML.
# Usage : bash routine.sh [AAAA-MM-JJ]   → écrit /mnt/project-files/hippisme/page/quinte.html
set -euo pipefail
JOUR=${1:-$(TZ=Europe/Paris date +%F)}
VEILLE=$(date -d "$JOUR -1 day" +%F)
SRC=/mnt/project-files/hippisme
RUN=/home/user/run_hippisme
python3 -c "import lightgbm, pyarrow, sklearn, scipy" 2>/dev/null || pip install -q lightgbm pyarrow scikit-learn scipy pandas requests
mkdir -p $RUN/data/predictions $RUN/data/predictions_jour
cp $SRC/*.py $SRC/page_style.css $RUN/
cp -u $SRC/data/partants.parquet $SRC/data/rapports.parquet $SRC/data/masses.parquet $RUN/data/
cp -u $SRC/data/outsider_lgb.txt $SRC/data/outsider_cols.json $RUN/data/ 2>/dev/null || true
cp -n $SRC/data/predictions/*.json $RUN/data/predictions/ 2>/dev/null || true
cp -n $SRC/data/predictions_jour/*.json $RUN/data/predictions_jour/ 2>/dev/null || true
cd $RUN
python3 mise_a_jour.py --jusqu_a $VEILLE
timeout 900 python3 collect_commentaires.py --jours 5 >/dev/null 2>&1 || true
# garde-fou hebdomadaire (lundi) : refonte gardée seulement si au moins aussi bonne que l'ancienne formule
if [ "$(date -d "$JOUR" +%u)" = "1" ] && ! grep -q "\"date\": \"$JOUR\"" $SRC/data/formule.json 2>/dev/null; then
  timeout 2400 python3 garde_fou.py --jusqu_a $VEILLE >/dev/null 2>&1 || true
fi
python3 pronostic_jour.py --date $JOUR
python3 page_jour.py $SRC/page/quinte.html
# archive horaire des cotes et des probabilités (trajectoire des cotes dans la journée, introuvable ailleurs) — depuis le 10/11/2026
mkdir -p $SRC/data/instantanes && gzip -c data/pronostic_du_jour.json > $SRC/data/instantanes/${JOUR}_$(TZ=Europe/Paris date +%H%M).json.gz || true
cp data/partants.parquet data/rapports.parquet data/masses.parquet $SRC/data/
cp data/predictions_jour/*.json $SRC/data/predictions_jour/
python3 -c "import json;d=json.load(open('data/pronostic_du_jour.json'));q=[c for c in d['courses'] if c['quinte']];print('DEPART_MS', q[0]['heure'] if q else 'aucun')"
# copie du code vers le dépôt public Pronostic-auto (page sans Claude) — depuis le 05/12/2026 ; jamais bloquant
[ "${GITHUB_ACTIONS:-}" = "true" ] || timeout 120 bash $SRC/sync_public.sh >/dev/null 2>&1 || true
echo ROUTINE_OK
