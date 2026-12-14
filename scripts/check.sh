#!/usr/bin/env bash
set -euo pipefail

echo "==> 1. Compiling Python sources (syntax check)"
python3 -m compileall -q src data tests

echo "==> 2. Running unit test suite"
python3 -m unittest discover -s tests -v

echo "==> 3. Git status"
git status -s
