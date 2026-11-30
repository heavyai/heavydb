/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.rel.rules;

import org.apache.calcite.plan.RelOptRuleCall;
import org.apache.calcite.rel.core.Project;
import org.apache.calcite.rel.rules.ProjectMergeRule;

/** A local execution hint belongs to its SELECT block, not its parent or sibling. */
public final class HeavyDBProjectMergeRule extends ProjectMergeRule {
  public static final HeavyDBProjectMergeRule INSTANCE = new HeavyDBProjectMergeRule();

  private HeavyDBProjectMergeRule() {
    super(Config.DEFAULT);
  }

  @Override
  public boolean matches(RelOptRuleCall call) {
    final Project top = call.rel(0);
    final Project bottom = call.rel(1);
    return top.getHints().isEmpty() && bottom.getHints().isEmpty() && super.matches(call);
  }
}
