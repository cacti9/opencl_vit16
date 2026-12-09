#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
"${CC:-clang}" -std=c11 -O2 -Wall -Wextra -Wpedantic \
  attention_bench.c -o attention_bench -lOpenCL -lm
printf 'Built: %s/attention_bench\n' "$ROOT"
printf 'Run here: ./attention_bench [GPU index] [runs] [tokens] [existing artifact directory]\n'
