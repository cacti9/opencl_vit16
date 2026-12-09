#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
"${CC:-clang}" -std=c11 -O2 -Wall -Wextra -Wpedantic \
  kernel6_host.c -o kernel6_run -lOpenCL -lm
printf 'Built: %s/kernel6_run\n' "$ROOT"
printf 'Run from this directory: ./kernel6_run\n'
