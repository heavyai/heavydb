<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Unit tests

Fast, per-component tests that need no database, no server and no `QueryRunner`.
Part of the test-architecture effort tracked in #1061.

```
ctest -L unit                # run only the unit tests (from the build's Tests/ dir)
make unit_tests              # build and run them
make unit_tests_build_only   # build them only
```

## Layout

```
Tests/Unit/
  UnitTestMain.cpp           shared main(): gtest + Logger only
  UnitTests.cmake            add_unit_test() and the "unit" label wiring
  <Component>/<Name>Test.cpp one directory per component under test
```

`<Component>` is the top-level source directory the test covers (`Shared`,
`StringOps`, `StringDictionary`, ...).

## Writing a unit test

1. Add `Tests/Unit/<Component>/<Name>Test.cpp`. Do **not** define `main()`;
   `UnitTestMain` provides it (stderr-only logging, `--gtest_*` flags, exceptions
   caught and reported).
2. Register it in `Tests/CMakeLists.txt`, in the "Unit tests" block at the top of
   the first `HEAVYAI_PARTITION` block:

   ```cmake
   add_unit_test(<Name>Test SOURCES Unit/<Component>/<Name>Test.cpp LIBS <Component>)
   ```

   `add_unit_test` links `UnitTestMain`, `gtest` and `LIBS`, registers the CTest
   test, adds it to `SANITY_TEST_PROGRAMS` (so CI partitioning and the
   `_sanity_` label keep working) and labels it `unit`.

## Rules

* Link only the component under test and the layers below it (see the target
  layering in #1061). `add_unit_test` fails the configure if `LIBS` contains
  `QueryRunner`, `thrift_handler`, `mapd_thrift` or a library above the low layers
  (`UNIT_TEST_ALLOWED_LIBS` in `UnitTests.cmake`; extend it as layers are cleaned
  up). The per-layer rule is enforced by the dependency check (#1063).
* Do not include `Tests/TestHelpers.h`: it pulls in `DataMgr` and `QueryEngine`
  headers. Put helpers a unit test needs next to it under `Tests/Unit/`.
* No network, no temporary DB directory, no server. Use fakes or small in-memory
  fixtures for collaborators.
* Tests should pin current behavior. If a test reveals suspicious behavior, tag it
  `// CHARACTERIZATION:` and note it in the PR; do not change product behavior in
  the same PR.
