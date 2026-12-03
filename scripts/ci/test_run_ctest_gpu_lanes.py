# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import concurrent.futures
import contextlib
import io
import os
import subprocess
import tempfile
import threading
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

from scripts.ci import run_ctest_gpu_lanes as runner


class CTestGpuLanesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.lanes = [runner.Lane(i, self.root / str(i), "", 0, 0) for i in range(2)]

    def discover(self, contents):
        (self.root / "CTestTestfile.cmake").write_text(contents)
        return {test.name: test for test in runner.discover_tests(self.root, os.environ)}

    def test_arrow_discovery_and_xml_with_positional_flags(self):
        binary = "BINARY=Tests/ArrowIpcIntegrationTest"
        script = self.root / "run_server.sh"
        script.write_text(
            "#!/bin/sh\nset -eu\n"
            "printf '<testsuite flags=\"%s\" endpoint=\"%s\"/>' "
            '"$*" "$SERVER_FLAGS" > "$BUILD_DIR/$RESULTS_FILE"\n'
        )
        script.chmod(0o700)
        flags = [
            "--enable-result-reduction-pipeline=true",
            "--enable-deferred-lazy-fetch=true",
            "--enable-partitioned-baseline-gpu-reduction=true",
        ]
        variants = {
            "ArrowIpcIntegrationTest": [],
            "ArrowIpcIntegrationTestAccelerationFlags": flags,
        }
        ctest = [
            f"add_test({name} cmake -E env BUILD_DIR=/original DATA=Tests/tmp "
            f'{binary} "{script}" {" ".join(args)})'
            for name, args in variants.items()
        ]
        ctest += [
            f"set_tests_properties({' '.join(variants)} PROPERTIES RESOURCE_LOCK heavydb_server)",
            "add_test(unlocked cmake -E true)",
            "add_test(multiple cmake -E true)",
            'set_tests_properties(multiple PROPERTIES RESOURCE_LOCK "port;catalog;port")',
        ]
        tests = self.discover("\n".join(ctest))
        self.assertEqual(tests["unlocked"].resource_locks, set())
        self.assertEqual(tests["multiple"].resource_locks, {"port", "catalog"})
        lane = self.lanes[0]
        results = self.root / "results"
        results.mkdir()
        lane.root.mkdir()
        (lane.root / "test-results").symlink_to(results, target_is_directory=True)
        for name, args in variants.items():
            with self.subTest(name=name):
                test = tests[name]
                self.assertEqual(test.resource_locks, {"heavydb_server"})
                command, xml = runner.rewrite_command(runner.Task(name, test), lane, results)
                self.assertEqual(xml, results / f"{name}.xml")
                self.assertEqual(
                    command[1:],
                    ["-E", "env", f"BUILD_DIR={lane.root}", "DATA=Tests/tmp",
                     f"RESULTS_FILE=test-results/{name}.xml", binary, str(script), *args],
                )
                subprocess.run(command, cwd=lane.root, timeout=5, check=True,
                               env={**os.environ, "SERVER_FLAGS": "--port=1234"})
        for name, args in variants.items():
            self.assertEqual(
                ET.parse(results / f"{name}.xml").getroot().attrib,
                {"flags": " ".join(args), "endpoint": "--port=1234"},
            )

    def task(self, name, *locks):
        test = runner.TestDefinition(name, (), self.root, 0, frozenset(locks))
        return runner.Task(name, test)

    def schedule(self, tasks, callback):
        # Bound even a scheduler regression that leaves all workers waiting.
        finished = concurrent.futures.Future()

        def run():
            try:
                finished.set_result(
                    runner.run_parallel_tasks(
                        tasks=tasks, lanes=self.lanes, results_directory=self.root,
                        environment={}, timeout=5,
                    )
                )
            except Exception as error:
                finished.set_exception(error)

        with mock.patch.object(runner, "run_task", callback):
            threading.Thread(target=run, daemon=True).start()
            return finished.result(timeout=10)

    def result(self, task, lane, *, timed_out=False):
        return runner.TaskResult(
            task, lane.number, int(timed_out), 0, self.root / task.name, None, timed_out
        )

    def test_overlapping_locks_bypass_blocked_task(self):
        tasks = [
            self.task("first", "a", "b"),
            self.task("blocked", "b", "c"),
            self.task("independent", "c"),
        ]
        started = {name: threading.Event() for name in ("first", "independent")}
        done = {name: threading.Event() for name in started}

        def execute(*, task, lane, **_):
            if task.name == "blocked":
                self.assertTrue(all(event.is_set() for event in done.values()))
            else:
                started[task.name].set()
                other = "independent" if task.name == "first" else "first"
                self.assertTrue(started[other].wait(timeout=3))
                done[task.name].set()
            return self.result(task, lane)

        results = self.schedule(tasks, execute)
        self.assertCountEqual(
            [(r.task.name, r.return_code) for r in results], [(t.name, 0) for t in tasks]
        )
        self.assertEqual(len({r.lane for r in results if r.task.name != "blocked"}), 2)

    def test_release_after_exception_and_timeout_result(self):
        tasks = [
            self.task("setup-error", "a", "b"),
            self.task("timeout", "b", "a"),
            self.task("next", "a"),
        ]
        visited = []

        def execute(*, task, lane, **_):
            visited.append(task.name)
            if task.name == "setup-error":
                raise RuntimeError("synthetic setup error")
            return self.result(task, lane, timed_out=task.name == "timeout")

        with contextlib.redirect_stdout(io.StringIO()):
            results = self.schedule(tasks, execute)
        self.assertEqual(visited, [task.name for task in tasks])
        self.assertEqual(
            {r.task.name: (r.return_code, r.timed_out) for r in results},
            {"setup-error": (1, False), "timeout": (1, True), "next": (0, False)},
        )
        self.assertIn("synthetic setup error", (self.root / "setup-error.log").read_text())


if __name__ == "__main__":
    unittest.main()
