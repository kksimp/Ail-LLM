#!/usr/bin/env bash
# Measurement only, never part of ail-llm: hand-written SIMD kernels in C (x86-64, AVX2) for
# the two products ail-llm spends its time in, to show what the hardware does on this machine.
# notes/gaps.md compares them with the AIL kernels. Needs gcc with OpenMP.
#   tools/ceiling/run.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../../build/ceiling
gcc -O3 -march=x86-64-v3 -fopenmp matvec.c -o ../../build/ceiling/matvec
gcc -O3 -march=x86-64-v3 -fopenmp matmul.c -o ../../build/ceiling/matmul
../../build/ceiling/matvec 8960 1536 30
../../build/ceiling/matvec 1536 1536 100
../../build/ceiling/matmul 1536 1536 128
