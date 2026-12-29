#!/usr/bin/env bash
set -euo pipefail

exec python -m scripts.pretokenize --mode pretrain "$@"
