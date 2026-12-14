#!/usr/bin/env bash
set -euo pipefail

./scripts/check.sh
echo "==> Pushing all branches to origin"
git push origin --all
