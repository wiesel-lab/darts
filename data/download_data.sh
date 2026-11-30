#!/usr/bin/env bash
# Downloads San Diego, ABU-beach-4 and MUUFL Gulfport into data/ and checks every file against
# data/SHA256SUMS. Pavia University must be placed by hand, see data/README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.fetch
