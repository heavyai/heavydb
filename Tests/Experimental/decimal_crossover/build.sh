#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if [[ $# != 1 ]]; then
  echo "usage: bash build.sh NEW_OUTPUT_DIRECTORY" >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
flags=(-O3 -std=c++17 -arch=sm_90 "-ccbin=${CXX:-g++-11}" -Xcompiler=-fopenmp,-march=native -Xptxas=-v)
for suite in synthetic real no_split holdout; do
  case $suite in
    synthetic|real) source=$here/$suite/crossover.cu ;;
    *) source=$here/real/$suite.cu ;;
  esac
  for layout in indexed static; do
    extra=()
    if [[ $layout == static ]]; then extra=(-DEXPERIMENT_REGISTER_GROUPS); fi
    "${NVCC:-nvcc}" "${flags[@]}" "${extra[@]}" "$source" \
      -o "$out/$suite-$layout" 2>"$out/$suite-$layout.build.log"
  done
done
(cd -- "$out" && sha256sum {synthetic,real,no_split,holdout}-{indexed,static} > binaries.sha256)
