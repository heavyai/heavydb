/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.rel.rules;

import org.apache.calcite.plan.RelOptRuleCall;
import org.apache.calcite.plan.RelOptUtil;
import org.apache.calcite.rel.core.Join;
import org.apache.calcite.rel.core.JoinRelType;
import org.apache.calcite.rel.rules.JoinToMultiJoinRule;
import org.apache.calcite.rex.RexUtil;

/** Only flatten reorderable inner joins. MultiJoin does not carry a join's scope. */
public class HeavyDBJoinToMultiJoinRule extends JoinToMultiJoinRule {
  public static final HeavyDBJoinToMultiJoinRule INSTANCE = new HeavyDBJoinToMultiJoinRule();

  private HeavyDBJoinToMultiJoinRule() {
    super(Config.DEFAULT);
  }

  @Override
  public boolean matches(RelOptRuleCall call) {
    return super.matches(call) && canFlatten(call.rel(0));
  }

  static boolean canFlatten(Join join) {
    return join.getJoinType() == JoinRelType.INNER
            && join.getVariablesSet().isEmpty() && join.getHints().isEmpty()
            && join.getSystemFieldList().isEmpty()
            && !RexUtil.SubQueryFinder.containsSubQuery(join)
            && RelOptUtil.getVariablesUsed(join).isEmpty()
            && RexUtil.isDeterministic(join.getCondition());
  }
}
