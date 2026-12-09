#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
"${CC:-clang}" -std=c11 -O2 -Wall -Wextra -Wpedantic \
  kernel6_bench.c -o kernel6_bench -lOpenCL -lm
printf 'Built: %s/kernel6_bench\n' "$ROOT"
printf 'Run here: ./kernel6_bench [--b-layout] [GPU index] [M] [runs] [K] [N] [existing artifact directory]\n'
