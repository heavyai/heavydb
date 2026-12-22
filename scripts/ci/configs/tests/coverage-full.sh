# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Test variant: per-component coverage of every registered test (minus DEFAULT_EXCLUDE in scripts/ci/coverage_report.py), Clang source-based coverage.
#
#   dev-tools/dev.sh test coverage-full --build-dir=<dir>
#
# Configures <dir> itself (Clang, -DENABLE_CODE_COVERAGE=ON, -DENABLE_CUDA=ON,
# static), builds every registered test instrumented, runs each one separately
# (--per-test) and writes the per-component report to <dir>/coverage-full/, with
# per-test profiles in <dir>/coverage-full/profraw/<test>/. See
# scripts/ci/coverage_report.py.
#
# This is a CUDA build, so it needs a GPU on the host: dev.sh passes `--gpus all`
# to the container when nvidia-smi sees one. The CUDA host code (CudaMgr, GPU
# buffers and dispatch in DataMgr and QueryEngine) is compiled in and exercised,
# and SQL suites also run on the GPU. Source-based coverage measures host code
# only: the generated device kernels (LLVM IR compiled to PTX at query time)
# carry no counters. Warnings stay errors, as in the other CUDA Clang build.
#
# There is deliberately no -L filter: ExecuteTest and friends carry _insanity_,
# and UtilTest and StringTransformTest carry no label, so a _sanity_ selection
# would drop them. A few tests cannot run on a plain checkout and are left out by
# DEFAULT_EXCLUDE in scripts/ci/coverage_report.py (the one place that list is
# kept, with the reason for each).
#
# This is a long job: the instrumented fat test binaries are large and slow, so
# run it on a CI or nightly machine. Each test gets a 4h ctest timeout; a test
# killed by the timeout writes no profile and is listed in
# coverage-full/failed_tests.txt.

export PARENT_CONFIG=coverage
export RUNNER=coverage

# dev.sh test: configure the build dir from CMAKE_TEST_FLAGS if it is new. The
# flags come from the coverage build config (CMAKE_FLAGS there), the one
# definition of them, plus the compiler: the CI path gets it from CC/CXX, here it
# is passed to cmake.
source "$(dirname "${BASH_SOURCE[0]}")/../coverage.sh"
export SELF_CONFIGURE=true
export CMAKE_TEST_FLAGS="-DCMAKE_C_COMPILER=${CC} -DCMAKE_CXX_COMPILER=${CXX} ${CMAKE_FLAGS}"

export MAKE_TARGETS="all_tests_build_only"
export COVERAGE_CTEST_ARGS="--timeout 14400"
export COVERAGE_REPORT_ARGS="--per-test"
# Output goes to <build dir>/$COVERAGE_OUT_NAME.
export COVERAGE_OUT_NAME="coverage-full"
