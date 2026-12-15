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
#   COVERAGE_CTEST_ARGS  - ctest selection, space separated (default: "-E StoragePerfTest|S3SelectClientTest|MultiInstanceTest")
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
# shellcheck disable=SC2086
exec python3 -I "$SRC_DIR/scripts/ci/coverage_report.py" \
  --build-dir "$BUILD_DIR" --source-root "$SRC_DIR" \
  --out-dir "$BUILD_DIR/${COVERAGE_OUT_NAME:-coverage}" \
  ${COVERAGE_REPORT_ARGS:-} \
  -- ${COVERAGE_CTEST_ARGS:--E StoragePerfTest|S3SelectClientTest|MultiInstanceTest}
