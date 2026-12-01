/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package org.apache.calcite.prepare;

import static org.junit.Assert.*;

import java.util.concurrent.CancellationException;
import java.util.concurrent.atomic.AtomicInteger;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.tools.Frameworks;
import org.apache.calcite.tools.RelBuilder;
import org.junit.Test;

public class ExperimentalPlanFallbackTest {
  @Test
  public void onlyAnExperimentalFailureIsRetried() {
    RelNode plan = RelBuilder.create(Frameworks.newConfigBuilder().build())
            .values(new String[]{"id"}, 1).build();
    AtomicInteger attempts = new AtomicInteger();
    assertSame(plan, HeavyDBPlanner.experimentalOrStandard(() -> plan, () -> {
      throw new AssertionError("unexpected fallback");
    }));
    assertSame(plan, HeavyDBPlanner.experimentalOrStandard(() -> {
      throw new IllegalStateException("unsupported rewrite");
    }, () -> {
      attempts.incrementAndGet();
      return plan;
    }));
    assertEquals(1, attempts.get());
    try {
      HeavyDBPlanner.experimentalOrStandard(() -> { throw new CancellationException(); },
              () -> { throw new AssertionError("retried cancellation"); });
      fail("lost cancellation");
    } catch (CancellationException expected) {
      // Cancellation is not a missed optimization.
    }
  }
}
