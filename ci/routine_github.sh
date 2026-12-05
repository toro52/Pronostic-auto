#!/bin/bash
# Lance la routine quotidienne (routine.sh) sur un serveur GitHub, sans Claude.
# Le code de production attend ses fichiers dans /mnt/project-files/hippisme et travaille dans /home/user :
# on recrée ces deux chemins (lien vers le dépôt), pour ne rien changer au code qui tourne dans le projet Claude.
# L'étape « Ajustement Claude » est simplement absente ici : la page affiche alors la formule seule.
set -euo pipefail
# Sécurité : ne jamais remplacer le vrai dossier du projet Claude (ce script n'est fait que pour GitHub).
if [ "${GITHUB_ACTIONS:-}" != "true" ] && [ "${ROUTINE_BAC_A_SABLE:-}" != "1" ]; then echo "Réservé à GitHub Actions"; exit 1; fi
W=${GITHUB_WORKSPACE:-$(pwd)}
if [ "${GITHUB_ACTIONS:-}" = "true" ]; then
  sudo mkdir -p /mnt/project-files /home/user
  sudo chown "$(id -u):$(id -g)" /home/user
  sudo ln -sfn "$W" /mnt/project-files/hippisme
fi
mkdir -p "$W/page" "$W/data/predictions" "$W/data/predictions_jour" "$W/data/instantanes"
cd "$W"
JOUR=${1:-$(TZ=Europe/Paris date +%F)}
echo "Journée : $JOUR (heure de Paris $(TZ=Europe/Paris date +%H:%M))"
bash routine.sh "$JOUR" | tee /tmp/routine.log
grep -q ROUTINE_OK /tmp/routine.log
