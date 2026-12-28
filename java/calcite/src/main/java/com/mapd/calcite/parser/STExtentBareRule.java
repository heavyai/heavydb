/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.parser;

import java.util.ArrayList;
import java.util.List;
import org.apache.calcite.plan.RelOptRule;
import org.apache.calcite.plan.RelOptRuleCall;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.core.AggregateCall;
import org.apache.calcite.rel.core.RelFactories;
import org.apache.calcite.rel.logical.LogicalAggregate;
import org.apache.calcite.rel.type.RelDataType;
import org.apache.calcite.rex.RexNode;
import org.apache.calcite.sql.type.SqlTypeName;
import org.apache.calcite.tools.RelBuilder;

/**
 * Bare-aggregate variant of the ST_Extent expansion (see STExtentRule for
 * the rewrite description). Fires when the aggregate has no LogicalProject
 * directly above it — e.g. bare `SELECT grp, ST_Extent(g) ... GROUP BY`
 * or a Sort directly over the aggregate — where the fused
 * Project->Aggregate pattern cannot match.
 *
 * The rule inserts its own `Project(group fields, ST_MakeEnvelope(...))`
 * over the rewritten aggregate. If an expression project sits above the
 * aggregate and this rule wins the race, the resulting project-over-
 * project pair is collapsed by CoreRules.PROJECT_MERGE (also registered
 * in the phase program), converging to the same fused shape STExtentRule
 * produces directly.
 */
public class STExtentBareRule extends RelOptRule {
  public STExtentBareRule() {
    super(operand(LogicalAggregate.class, any()),
            RelFactories.LOGICAL_BUILDER,
            "STExtentBareRule");
  }

  @Override
  public void onMatch(RelOptRuleCall call) {
    final LogicalAggregate agg = call.rel(0);
    final List<AggregateCall> origCalls = agg.getAggCallList();

    if (!STExtentCommon.hasSupportedExtentCall(origCalls)
            || agg.getGroupType()
                    != org.apache.calcite.rel.core.Aggregate.Group.SIMPLE) {
      return;
    }

    final RelBuilder b = call.builder();
    final int groupCount = agg.getGroupCount();

    final STExtentCommon.InnerSpec inner =
            STExtentCommon.buildInnerProject(b, agg, origCalls);
    b.push(inner.base);
    b.project(inner.exprs, inner.names);
    final List<int[]> extentFieldIdx = inner.extentFieldIdx;

    final RelDataType dbl = b.getTypeFactory().createTypeWithNullability(
            b.getTypeFactory().createSqlType(SqlTypeName.DOUBLE), true);
    final List<AggregateCall> newCalls =
            STExtentCommon.buildAggCalls(origCalls, extentFieldIdx, dbl);
    b.aggregate(b.groupKey(agg.getGroupSet()), newCalls);

    // Outer project: group fields and non-extent call outputs pass
    // through at their original ordinals; each extent call becomes
    // ST_MakeEnvelope over its four new fields. Ordinals are preserved
    // so the aggregate's parents see an unchanged row shape.
    final RelDataType newAggRowType = b.peek().getRowType();
    final List<RexNode> outProjs = new ArrayList<>();
    final List<String> outNames = new ArrayList<>();
    final List<String> origNames = agg.getRowType().getFieldNames();
    for (int g = 0; g < groupCount; g++) {
      outProjs.add(b.field(g));
      outNames.add(origNames.get(g));
    }
    int aggField = groupCount;
    for (int ci = 0; ci < origCalls.size(); ci++) {
      outNames.add(origNames.get(groupCount + ci));
      if (extentFieldIdx.get(ci) == null) {
        outProjs.add(b.field(aggField));
        aggField += 1;
      } else {
        outProjs.add(STExtentCommon.makeEnvelope(b, newAggRowType, aggField));
        aggField += 4;
      }
    }
    b.project(outProjs, outNames);
    call.transformTo(b.build());
  }
}
