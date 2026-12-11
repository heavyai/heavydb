# HeavyDB (formerly MapD Core or OmniSciDB)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/heavyai/heavydb/blob/master/LICENSE.txt)
[![Security](https://img.shields.io/badge/Security-Report%20a%20Vulnerability-red.svg)](https://github.com/heavyai/heavydb/blob/master/SECURITY.md)
[![GitHub Discussions](https://img.shields.io/badge/GitHub-Discussions-blue?logo=github)](https://github.com/orgs/heavyai/discussions)


HeavyDB is an in-memory, column store, SQL relational database designed from the ground up to run on GPUs.

This repository has long been a limited open source version of the core HeavyDB, but as of October 2026, this project now includes all of the functionality of the entire HeavyAI platform. This includes the functionality that was previously only available as an enterprise product. NVIDIA is now releasing the entire platform as open source.

This project now includes the core HeavyDB capabilities along with:
- The Immerse user interface with advanced visualization and dashboard creation capabilities.
- The HeavyAI platform includes an advanced GPU-accelerated back-end Renderer that generates point/symbol/line/polygon/heatmap/raster images that are composited by the front-end over a map background in the included Immerse UI. This capability is based on Vega which allows it to be connected to other custom front end applications as well.
- HeavyRF provides simulation capabilities for RF propagation for advanced wireless network planning use cases. These capabilities exploit GPU performance to combine fast simulation calculations with the ability to process complex geospatial data including ground clutter, terrain data, tower data, and other business relevant data in a single view.
- HeavyConnect exposes external data through foreign tables that you can analyze with HeavyDB simplifying ETL workflows. Supported adapters include CSV/delimited files, Parquet, and regex-parsed logs on local storage or Amazon S3. ODBC database connectivity and raster data sources.
- Build tools and utilities to make the install process very easy. Getting up and running with entire platform can now be done with a few simple steps.

All of those plus the power and speed of HeavyDB are all completely open source and available in this repository.

# Quick Start Guide
For new users, the process of getting started is simple. Developers that have access to GPU resources can quickly and easily get started either on-prem or in-cloud providers.

Follow the instructions noted in [Build From Source](https://docs.nvidia.com/heavyai/installation-and-configuration/installation/build-from-source). This will build the entire HeavyAI platform which includes Immerse, WebServer, GEOS DSOs, and HeavyDB into a usable docker image.

The repository includes a number of third party packages provided under separate licenses. Details about these packages and their respective licenses is at [ThirdParty/licenses/index.md](ThirdParty/licenses/index.md).

***

# Developing Details for HeavyDB: Table of Contents

- [Links](#links)
- [License](#license)
- [Contributing](#contributing)
- [Code Style](#code-style)
- [Dependencies](#dependencies)
- [Security](#security)
- [Support](#support)

# Links

- [Documentation](https://docs.nvidia.com/heavyai/)
- [Release Notes](https://docs.nvidia.com/heavyai/release-notes)


# License

This project is licensed under the [Apache License, Version 2.0](https://github.com/heavyai/heavydb/blob/master/LICENSE.txt).

The repository includes a number of third party packages provided under separate licenses. Details about these packages and their respective licenses is at [ThirdParty/licenses/index.md](ThirdParty/licenses/index.md).

# Contributing

Follow the instructions noted in [CONTRIBUTIONING.md](https://github.com/heavyai/heavydb/blob/master/CONTRIBUTING.md)

# Code Style

Contributed code should compile without generating warnings by recent compilers on most Linux distributions. Changes to the code should follow the [C++ Core Guidelines](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines).

## clang-format

A [`.clang-format`](https://clang.llvm.org/docs/ClangFormat.html) style configuration, based on the Chromium style guide, is provided at the top level of the repository. Please format your code using a recent version (9.0+ preferred) of ClangFormat before submitting.

To use:

    clang-format -i File.cpp

## clang-tidy

A [`.clang-tidy`](https://clang.llvm.org/extra/clang-tidy/) configuration is provided at the top level of the repository. Please lint your code using a recent version (6.0+ preferred) of clang-tidy before submitting.

`clang-tidy` requires all generated files to exist before running. The easiest way to accomplish this is to simply run a full build before running `clang-tidy`. A build target which runs `clang-tidy` is provided. To use:

    make run-clang-tidy

Note: `clang-tidy` may make invalid or overly verbose changes to the source code. It is recommended to first commit your changes, then run `clang-tidy` and review its recommended changes before amending them to your commit.

Note: the `clang-tidy` target uses the `run-clang-tidy.py` script provided with LLVM, which may depend on `PyYAML`. The target also depends on `jq`, which is used to filter portions of the `compile_commands.json` file.

## License headers

Source files must carry the NVIDIA SPDX license header. For C/C++/CUDA/Java this is a leading comment block:

    /*
     * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
     * SPDX-License-Identifier: Apache-2.0
     */

(`#`-style comments are used for Python, shell, and CMake.) The header — including its copyright year range — is added and kept up to date automatically by a [pre-commit](https://pre-commit.com/) hook. Install it once:

    pip install pre-commit
    pre-commit install

After that, every commit checks the files you changed; any missing or out-of-date header is fixed in place (re-stage and commit). Legacy `HEAVY.AI`/`OmniSci`/`MapD` headers are replaced with the NVIDIA header when a file is touched. Enforcement is **going forward** — only files you add or modify are checked, so the existing tree is not rewritten en masse. The same check runs in CI (the `license-headers` job in `.github/workflows/pr-required-checks.yml`).

Vendored third-party code keeps its upstream license and is exempt (`ThirdParty/`, `Archive/`, `ODBC/`, and the individual third-party files listed in [`.pre-commit-config.yaml`](.pre-commit-config.yaml)).

To run the check manually against the files changed on your branch:

    scripts/check_license_headers.sh            # compares against origin/master

# Dependencies

The maintained dependency scripts support Ubuntu 22.04 and Rocky
Linux 8.x. They install under `/usr/local/mapd-deps` and generate
`/usr/local/mapd-deps/mapd-deps.sh`, which must be sourced before configuring
HeavyDB:

    source /usr/local/mapd-deps/mapd-deps.sh

To install a prepared dependency archive supplied with the developer or CI
build context, use:

    sudo scripts/mapd-deps-prebuilt.sh --static

Ubuntu also supports `--shared`; Rocky Linux supports static dependencies.
Pass `--enable` to install a profile entry that loads the generated
environment in future login shells.

To build dependency archives from source:

    cd scripts
    ./mapd-deps-ubuntu.sh --static --compress

or, on Rocky Linux:

    cd scripts
    ./mapd-deps-rockylinux.sh --compress

GPU builds also require a compatible NVIDIA driver and CUDA toolkit. Follow
the [NVIDIA CUDA installation instructions](https://developer.nvidia.com/cuda-downloads)
for the target distribution. For complete dependency-script details, see the
[dependency quickstart](docs/source/quickstart/deps.rst).

## Native CPU build on Apple Silicon

Install Xcode or the Command Line Tools and the native dependencies with Homebrew.
Use LLVM 14 for HeavyDB’s JIT, Thrift 0.25 for its native RPC code, and Java 17 for Calcite.

```sh
brew install cmake ninja llvm@14 openjdk@17 maven bison flex pkgconf \
  geos proj libpng libtiff c-blosc expat openssl@3 sqlite thrift \
  librdkafka libarchive cpr h3 tbb double-conversion snappy lz4 zstd brotli \
  abseil uriparser xerces-c icu4c@78 python

export JAVA_HOME="$(brew --prefix openjdk@17)/libexec/openjdk.jdk/Contents/Home"
export PATH="$JAVA_HOME/bin:$(brew --prefix bison)/bin:$(brew --prefix flex)/bin:$PATH"
```

HeavyDB’s dependency scripts pin Boost 1.86.0 and Arrow 18.1.0. Build Parquet
against the same shared Thrift library as HeavyDB. The bundled Thrift in
PyArrow wheels can conflict with HeavyDB’s RPC code during startup.

```sh
build_dir="$PWD/build/macos-arm64"
deps_dir="$build_dir/dependencies"
mkdir -p "$deps_dir"
(
  cd "$deps_dir"
  curl -fLO https://archives.boost.io/release/1.86.0/source/boost_1_86_0.tar.bz2
  tar -xf boost_1_86_0.tar.bz2
  cd boost_1_86_0
  ./bootstrap.sh --prefix="$deps_dir/boost" --with-icu="$(brew --prefix icu4c@78)" \
    --with-libraries=log,filesystem,program_options,regex,system,thread,timer,locale,iostreams,serialization
  ./b2 -j 8 cxxstd=17 variant=release link=shared threading=multi install
)
(
  cd "$deps_dir"
  curl -fLO https://github.com/apache/arrow/archive/refs/tags/apache-arrow-18.1.0.tar.gz
  tar -xf apache-arrow-18.1.0.tar.gz
  cmake -S arrow-apache-arrow-18.1.0/cpp -B arrow-build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$deps_dir/arrow" \
    -DCMAKE_PREFIX_PATH="$(brew --prefix thrift);$(brew --prefix)" \
    -DThrift_ROOT="$(brew --prefix thrift)" -DThrift_SOURCE=SYSTEM \
    -DARROW_BUILD_STATIC=OFF -DARROW_BUILD_SHARED=ON \
    -DARROW_DEPENDENCY_USE_SHARED=ON -DARROW_THRIFT_USE_SHARED=ON \
    -DARROW_PARQUET=ON -DARROW_FILESYSTEM=ON -DARROW_IPC=ON -DARROW_JEMALLOC=OFF \
    -DARROW_WITH_SNAPPY=ON -DARROW_WITH_ZLIB=ON -DARROW_WITH_ZSTD=ON \
    -DARROW_WITH_LZ4=ON -DARROW_WITH_BROTLI=ON -DPARQUET_REQUIRE_ENCRYPTION=OFF \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5
  cmake --build arrow-build --parallel 8 --target install
)
```

Build GDAL locally to keep the CPU build on one version of Arrow. This profile
includes the GeoJSON, Shapefile, CSV, TIFF, PNG, and JPEG drivers.

```sh
(
  cd "$deps_dir"
  curl -fLO https://github.com/OSGeo/gdal/releases/download/v3.13.3/gdal-3.13.3.tar.gz
  tar -xf gdal-3.13.3.tar.gz
  cmake -S gdal-3.13.3 -B gdal-build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$deps_dir/gdal" \
    -DCMAKE_PREFIX_PATH="$(brew --prefix proj);$(brew --prefix geos);$(brew --prefix)" \
    -DGDAL_USE_EXTERNAL_LIBS=OFF -DGDAL_USE_GEOS=ON \
    -DGDAL_BUILD_OPTIONAL_DRIVERS=OFF -DOGR_BUILD_OPTIONAL_DRIVERS=OFF \
    -DOGR_ENABLE_DRIVER_GEOJSON=ON -DOGR_ENABLE_DRIVER_SHAPE=ON -DOGR_ENABLE_DRIVER_CSV=ON \
    -DGDAL_ENABLE_DRIVER_GTIFF=ON -DGDAL_ENABLE_DRIVER_PNG=ON -DGDAL_ENABLE_DRIVER_JPEG=ON \
    -DBUILD_APPS=OFF -DBUILD_TESTING=OFF -DBUILD_PYTHON_BINDINGS=OFF -DBUILD_JAVA_BINDINGS=OFF
  cmake --build gdal-build --parallel 8 --target install
)
```

Configure from the source directory, then build the server, CLI and regression
test. The smoke test initializes a temporary database, starts the server with
Calcite, and runs SQL through `heavysql`.

```sh
brew_prefix="$(brew --prefix)"
cmake -S . -B "$build_dir" -G Ninja \
  -DCMAKE_PREFIX_PATH="$deps_dir/boost;$brew_prefix/opt/llvm@14;$brew_prefix/opt/icu4c@78;$brew_prefix/opt/libarchive;$brew_prefix/opt/expat;$brew_prefix/opt/sqlite;$brew_prefix/opt/proj;$brew_prefix/opt/libtiff;$brew_prefix/opt/openssl@3;$brew_prefix" \
  -DBOOST_ROOT="$deps_dir/boost" -DBoost_NO_SYSTEM_PATHS=ON \
  -DArrow_LIBRARY="$deps_dir/arrow/lib/libarrow.dylib" \
  -DParquet_LIBRARY="$deps_dir/arrow/lib/libparquet.dylib" \
  -DGDAL_CONFIG="$deps_dir/gdal/bin/gdal-config" \
  -DGDAL_INCLUDE_DIR="$deps_dir/gdal/include" -DGDAL_LIBRARY="$deps_dir/gdal/lib/libgdal.dylib" \
  -DENABLE_WARNINGS_AS_ERRORS=OFF -DENABLE_INIT_DIR=OFF \
  -DENABLE_AWS_S3=OFF -DENABLE_FSI_ODBC=OFF -DENABLE_LDAP=OFF -DENABLE_SAML=OFF \
  -DENABLE_PDAL=OFF -DENABLE_ML_ONEDAL_TFS=OFF -DENABLE_OMNIVERSE_CONNECTOR=OFF \
  -DMAPD_IMMERSE_DOWNLOAD=OFF -DHEAVYIQ_DOWNLOAD=OFF
cmake --build "$build_dir" --parallel 8 --target heavy ExecutablePathTest
ctest --test-dir "$build_dir" --output-on-failure -R 'ExecutablePathTest|MacOSServerSmokeTest'
```


# Security
> [!WARNING]
> **Do not report security vulnerabilities through public GitHub issues!**

NVIDIA takes security seriously. If you discover a vulnerability in heavydb, **DO NOT open a public issue**. Use one of the private reporting channels described in [SECURITY.md](https://github.com/heavyai/heavydb/blob/master/SECURITY.md).

# Support
Join the [HeavyAI GitHub Discussions](https://github.com/orgs/heavyai/discussions) to ask questions, share feedback, and report issues. HeavyAI maintainers review issues, discussions, and pull requests on a best effort basis without guaranteed response timelines.
  

