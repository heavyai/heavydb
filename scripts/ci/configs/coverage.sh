# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build config: Clang source-based code coverage (-DENABLE_CODE_COVERAGE=ON),
# release, CUDA, static. Needs a GPU to run the tests. Pairs with the coverage-full test variant
# (scripts/ci/configs/tests/), which runs the coverage report. Locally, use
# `dev-tools/dev.sh test coverage-full --build-dir=<dir>` instead: the variant
# configures the build itself.
#
# Instrumented test binaries are large. COVERAGE_TARGETS selects what to build;
# the default is every registered test (all_tests_build_only), and the report
# runs COVERAGE_CTEST_ARGS="-E StoragePerfTest|S3SelectClientTest|MultiInstanceTest" (no -L filter: insanity tests
# and a few tests have no _sanity_ label).
#
# Tests that use QueryRunner or run initheavy need the initialized test data
# directory: include init_test_dir in COVERAGE_TARGETS (sanity_tests_build_only
# already depends on it). Without it they abort at startup and contribute no
# coverage.
#
# Instrumented binaries run slower; ResultSetTest, for example, exceeded a 900s
# ctest timeout. A test killed by the timeout writes no profile, so its coverage
# is missing from the report.

export CC=clang
export CXX=clang++

export CMAKE_FLAGS="-DENABLE_CODE_COVERAGE=ON \
-DENABLE_CUDA=ON \
-DENABLE_RENDERING=OFF \
-DCMAKE_BUILD_TYPE=release \
-DPREFER_STATIC_LIBS=ON \
-DENABLE_TESTS=ON"
export MAKE_TARGETS="${COVERAGE_TARGETS:-all_tests_build_only}"

export IMAGE_NAME="pr-build/coverage"
export BASE_IMAGE="ghcr.io/heavyai/heavydb/core-build-ubuntu22.04-static-cuda12.9.2-x86_64:latest"
export INCLUDE_PATHS="build Tests config scripts"
export STRIP=debug
