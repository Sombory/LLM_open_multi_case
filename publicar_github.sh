#!/usr/bin/env bash
# Crea el repo en GitHub (privado) y sube el proyecto. Requiere GitHub CLI autenticado: gh auth login
set -euo pipefail
REPO="${1:-Sombory/ds-llm-casos-fintech}"
[ -d .git ] || { git init -b main && git add . && git commit -m "feat: plantilla LLM casos fintech v0.1.0"; }
gh repo create "$REPO" --private --source . --remote origin --push
echo "Listo: https://github.com/$REPO"
# Para pasarlo al GitLab corporativo más adelante:
#   git remote add gitlab <url-del-proyecto-en-gitlab> && git push gitlab main
