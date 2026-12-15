#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

#
# Run the selected tests on a coverage build (cmake -DENABLE_CODE_COVERAGE=ON,
# Clang) and write the per-component report (see coverage_report.py).
#
# Optional env vars:
#   BUILD_DIR            - coverage build dir (default: /workspace/build if it
#                          exists, else build)
#   COVERAGE_CTEST_ARGS  - ctest arguments, space separated (default: none, which
#                          runs every registered test except DEFAULT_EXCLUDE in
#                          coverage_report.py, which is always applied)
#   COVERAGE_REPORT_ARGS - extra coverage_report.py args, space separated
#                          (e.g. "--per-test")
#   COVERAGE_OUT_NAME    - output dir under BUILD_DIR (default: coverage)
#   MAPD_DEPS_SH         - mapd-deps env file (default:
#                          /usr/local/mapd-deps/mapd-deps.sh)
#
set -euo pipefail

if [ -z "${BUILD_DIR:-}" ]; then
  if [ -d /workspace/build ]; then BUILD_DIR=/workspace/build; else BUILD_DIR=build; fi
fi
MAPD_DEPS_SH="${MAPD_DEPS_SH:-/usr/local/mapd-deps/mapd-deps.sh}"
if [ -e "$MAPD_DEPS_SH" ]; then
  source "$MAPD_DEPS_SH"
fi

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Use the LLVM tools next to the compiler the build was configured with, as the
# coverage_report CMake target does: llvm-cov and llvm-profdata must match the
# Clang that wrote the profiles. Falls back to PATH if the compiler is unknown.
LLVM_BIN_ARGS=()
cxx="$(grep -m1 '^CMAKE_CXX_COMPILER:' "$BUILD_DIR/CMakeCache.txt" 2>/dev/null | cut -d= -f2 || true)"
cxx_path="$(command -v "${cxx:-}" 2>/dev/null || true)"
if [ -n "$cxx_path" ]; then
  LLVM_BIN_ARGS=(--llvm-bin-dir "$(dirname "$(readlink -f "$cxx_path")")")
fi

# shellcheck disable=SC2086
exec python3 -I "$SRC_DIR/scripts/ci/coverage_report.py" \
  --build-dir "$BUILD_DIR" --source-root "$SRC_DIR" \
  --out-dir "$BUILD_DIR/${COVERAGE_OUT_NAME:-coverage}" \
  ${LLVM_BIN_ARGS[@]+"${LLVM_BIN_ARGS[@]}"} \
  ${COVERAGE_REPORT_ARGS:-} \
  -- ${COVERAGE_CTEST_ARGS:-}
