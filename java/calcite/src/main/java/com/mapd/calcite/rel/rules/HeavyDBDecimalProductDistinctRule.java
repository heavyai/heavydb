/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package com.mapd.calcite.rel.rules;

import com.google.common.collect.ImmutableList;

import org.apache.calcite.plan.RelOptRule;
import org.apache.calcite.plan.RelOptRuleCall;
import org.apache.calcite.rel.core.Aggregate;
import org.apache.calcite.rel.core.AggregateCall;
import org.apache.calcite.rel.core.Project;
import org.apache.calcite.rel.type.RelDataType;
import org.apache.calcite.rex.RexCall;
import org.apache.calcite.rex.RexInputRef;
import org.apache.calcite.rex.RexNode;
import org.apache.calcite.sql.SqlFunction;
import org.apache.calcite.sql.SqlFunctionCategory;
import org.apache.calcite.sql.SqlKind;
import org.apache.calcite.sql.fun.SqlStdOperatorTable;
import org.apache.calcite.sql.type.OperandTypes;
import org.apache.calcite.sql.type.ReturnTypes;
import org.apache.calcite.sql.type.SqlTypeName;
import org.apache.calcite.tools.RelBuilder;
import org.apache.calcite.util.ImmutableBitSet;

import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.List;

/** Deduplicate the full coefficient, not a rounded or hashed product. */
public class HeavyDBDecimalProductDistinctRule extends RelOptRule {
  public static final HeavyDBDecimalProductDistinctRule INSTANCE =
          new HeavyDBDecimalProductDistinctRule();

  private HeavyDBDecimalProductDistinctRule() {
    super(operand(Aggregate.class, operand(Project.class, any())));
  }

  private static SqlFunction keyPart(String name) {
    return new SqlFunction(name,
            SqlKind.OTHER_FUNCTION,
            ReturnTypes.BIGINT,
            null,
            OperandTypes.NUMERIC_NUMERIC,
            SqlFunctionCategory.SYSTEM);
  }
  private static final SqlFunction[] KEY = {keyPart("$DECIMAL_PRODUCT_KEY_3"),
          keyPart("$DECIMAL_PRODUCT_KEY_2"),
          keyPart("$DECIMAL_PRODUCT_KEY_1"),
          keyPart("$DECIMAL_PRODUCT_KEY_0")};

  @Override
  public void onMatch(RelOptRuleCall call) {
    final Aggregate agg = call.rel(0);
    final Project project = call.rel(1);
    if (agg.getGroupType() != Aggregate.Group.SIMPLE || agg.getAggCallList().size() != 1
            || !agg.getHints().isEmpty() || !project.getHints().isEmpty()
            || !project.getVariablesSet().isEmpty()) {
      return;
    }
    final AggregateCall count = agg.getAggCallList().get(0);
    if (count.getAggregation().getKind() != SqlKind.COUNT || !count.isDistinct()
            || count.isApproximate() || count.filterArg >= 0
            || HeavyDBAggregateCallUtils.hasExtendedOperands(count)
            || count.getArgList().size() != 1
            || !count.collation.getFieldCollations().isEmpty()) {
      return;
    }
    final int index = count.getArgList().get(0);
    final RexNode expr = project.getProjects().get(index);
    if (agg.getGroupSet().get(index) || expr.getKind() != SqlKind.TIMES) {
      return;
    }
    final List<RexNode> factors = ((RexCall) expr).getOperands();
    // A stored DECIMAL coefficient fits in i64. Do not reinterpret a DOUBLE
    // cast, or duplicate arbitrary expressions across the four key digits.
    if (factors.size() != 2
            || factors.stream().anyMatch(f
                    -> !(f instanceof RexInputRef)
                            || f.getType().getSqlTypeName() != SqlTypeName.DECIMAL
                            || f.getType().getPrecision() > 18)
            || factors.get(0).getType().getPrecision()
                            + factors.get(1).getType().getPrecision()
                    <= 18) {
      return;
    }

    final RelBuilder b = call.builder().push(project.getInput());
    final List<RexNode> keys = new ArrayList<>();
    for (int group : agg.getGroupSet()) {
      keys.add(project.getProjects().get(group));
    }
    final int tagIndex = keys.size();
    final RelDataType bigint = b.getTypeFactory().createSqlType(SqlTypeName.BIGINT);
    for (SqlFunction part : KEY) {
      keys.add(b.getRexBuilder().makeCall(bigint, part, factors));
    }
    b.project(keys);
    b.aggregate(b.groupKey(ImmutableBitSet.range(keys.size())));

    // NULL has one deduplicated key, with tag zero. Sum a BIGINT indicator:
    // an all-NULL group must remain present, and COUNT(DISTINCT) is always
    // wide even when ordinary COUNT has narrow partials.
    final RexNode zero = b.getRexBuilder().makeBigintLiteral(BigDecimal.ZERO);
    final RexNode one = b.getRexBuilder().makeBigintLiteral(BigDecimal.ONE);
    final RexNode admitted = b.call(
            SqlStdOperatorTable.CASE, b.equals(b.field(tagIndex), zero), zero, one);
    b.aggregate(b.groupKey(ImmutableBitSet.range(tagIndex)),
            b.sum(false, count.getName(), admitted));
    final RexNode total = b.field(tagIndex);
    final List<RexNode> outputs =
            new ArrayList<>(b.fields(ImmutableBitSet.range(tagIndex)));
    outputs.add(b.getRexBuilder().makeCall(count.getType(),
            SqlStdOperatorTable.CASE,
            ImmutableList.of(b.isNull(total), zero, total)));
    call.transformTo(b.project(outputs, agg.getRowType().getFieldNames()).build());
  }
}
