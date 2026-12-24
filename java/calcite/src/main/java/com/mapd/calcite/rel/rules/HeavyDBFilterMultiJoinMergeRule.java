/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.rel.rules;

import org.apache.calcite.plan.RelOptRuleCall;
import org.apache.calcite.plan.RelOptUtil;
import org.apache.calcite.rel.core.Filter;
import org.apache.calcite.rel.rules.FilterMultiJoinMergeRule;
import org.apache.calcite.rex.RexUtil;

/** Only move filters into a reorderable graph when their scope is unchanged. */
public class HeavyDBFilterMultiJoinMergeRule extends FilterMultiJoinMergeRule {
  public static final HeavyDBFilterMultiJoinMergeRule INSTANCE =
          new HeavyDBFilterMultiJoinMergeRule();

  private HeavyDBFilterMultiJoinMergeRule() {
    super(Config.DEFAULT);
  }

  @Override
  public boolean matches(RelOptRuleCall call) {
    final Filter filter = call.rel(0);
    return super.matches(call) && filter.getVariablesSet().isEmpty()
            && RexUtil.isDeterministic(filter.getCondition())
            && !RexUtil.SubQueryFinder.containsSubQuery(filter)
            && RelOptUtil.getVariablesUsed(filter).isEmpty();
  }
}
