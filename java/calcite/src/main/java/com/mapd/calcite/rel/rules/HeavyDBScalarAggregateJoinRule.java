/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.rel.rules;

import org.apache.calcite.plan.RelOptRuleCall;
import org.apache.calcite.plan.RelOptUtil;
import org.apache.calcite.plan.hep.HepRelVertex;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.core.Aggregate;
import org.apache.calcite.rel.core.Filter;
import org.apache.calcite.rel.core.Join;
import org.apache.calcite.rel.core.JoinRelType;
import org.apache.calcite.rel.rules.FilterJoinRule;
import org.apache.calcite.rex.RexCall;
import org.apache.calcite.rex.RexInputRef;
import org.apache.calcite.rex.RexNode;
import org.apache.calcite.sql.SqlKind;

/**
 * Decorrelation can leave a filter over LEFT JOIN ON TRUE with a scalar aggregate.
 * The ungrouped aggregate produces one row even for empty input. Let Calcite
 * check null rejection and expose the scalar key before building the inner
 * join graph, preserving SQL equality when the scalar value is NULL.
 */
public final class HeavyDBScalarAggregateJoinRule extends FilterJoinRule.FilterIntoJoinRule {
  public static final HeavyDBScalarAggregateJoinRule INSTANCE =
          new HeavyDBScalarAggregateJoinRule();

  private HeavyDBScalarAggregateJoinRule() {
    super(FilterIntoJoinRuleConfig.DEFAULT.withDescription("HeavyDBScalarAggregateJoinRule")
                    .as(FilterIntoJoinRuleConfig.class));
  }

  @Override
  public void onMatch(RelOptRuleCall call) {
    final Filter filter = call.rel(0);
    final Join join = call.rel(1);
    if (join.getJoinType() != JoinRelType.LEFT || !join.getCondition().isAlwaysTrue()
            || !join.getSystemFieldList().isEmpty() || !join.getVariablesSet().isEmpty()
            || !join.getHints().isEmpty() || !filter.getHints().isEmpty()) {
      return;
    }
    final RelNode right = join.getRight() instanceof HepRelVertex
            ? ((HepRelVertex) join.getRight()).getCurrentRel()
            : join.getRight();
    if (!(right instanceof Aggregate)) {
      return;
    }
    final Aggregate aggregate = (Aggregate) right;
    if (aggregate.getGroupType() != Aggregate.Group.SIMPLE || aggregate.getGroupCount() != 0
            || aggregate.getAggCallList().size() != 1) {
      return;
    }
    final int scalar = join.getLeft().getRowType().getFieldCount();
    boolean hasScalarKey = false;
    for (RexNode conjunct : RelOptUtil.conjunctions(filter.getCondition())) {
      if (conjunct.getKind() != SqlKind.EQUALS || !(conjunct instanceof RexCall)) {
        return;
      }
      final RexCall equality = (RexCall) conjunct;
      if (!(equality.getOperands().get(0) instanceof RexInputRef)
              || !(equality.getOperands().get(1) instanceof RexInputRef)) {
        return;
      }
      final int a = ((RexInputRef) equality.getOperands().get(0)).getIndex();
      final int b = ((RexInputRef) equality.getOperands().get(1)).getIndex();
      hasScalarKey |= (a == scalar) != (b == scalar);
    }
    if (hasScalarKey) {
      super.onMatch(call);
    }
  }
}
