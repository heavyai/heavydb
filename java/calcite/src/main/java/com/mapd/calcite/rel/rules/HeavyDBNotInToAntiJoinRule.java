/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Copyright 2026 HEAVY.AI, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.mapd.calcite.rel.rules;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;

import org.apache.calcite.plan.RelOptRule;
import org.apache.calcite.plan.RelOptRuleCall;
import org.apache.calcite.plan.RelOptUtil;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.core.CorrelationId;
import org.apache.calcite.rel.core.Filter;
import org.apache.calcite.rel.core.JoinRelType;
import org.apache.calcite.rel.core.RelFactories;
import org.apache.calcite.rel.logical.LogicalJoin;
import org.apache.calcite.rex.RexBuilder;
import org.apache.calcite.rex.RexCall;
import org.apache.calcite.rex.RexInputRef;
import org.apache.calcite.rex.RexNode;
import org.apache.calcite.rex.RexSubQuery;
import org.apache.calcite.rex.RexUtil;
import org.apache.calcite.sql.SqlFunction;
import org.apache.calcite.sql.SqlFunctionCategory;
import org.apache.calcite.sql.SqlKind;
import org.apache.calcite.sql.fun.SqlStdOperatorTable;
import org.apache.calcite.sql.type.OperandTypes;
import org.apache.calcite.sql.type.ReturnTypes;
import org.apache.calcite.sql.type.SqlTypeName;
import org.apache.calcite.tools.RelBuilder;
import org.apache.calcite.tools.RelBuilderFactory;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;

/**
 * Rewrites provably null-safe single-column {@code NOT IN} filters to anti joins.
 *
 * <p>{@code NOT IN} is not generally equivalent to an anti join because a null
 * on either side changes SQL's three-valued logic. When the input key and the
 * subquery key are both statically non-null, the expression is equivalent to
 * {@code NOT EXISTS (... key = key ...)} and can use HeavyDB's anti-join path.
 */
public class HeavyDBNotInToAntiJoinRule extends RelOptRule {
  public static final HeavyDBNotInToAntiJoinRule INSTANCE =
          new HeavyDBNotInToAntiJoinRule(RelFactories.LOGICAL_BUILDER);
  public static final HeavyDBNotInToAntiJoinRule NULL_ON_DIVISION =
          new HeavyDBNotInToAntiJoinRule(RelFactories.LOGICAL_BUILDER, true);
  private final boolean nullDivByZero;

  // Internal operators: key equality is ordered floating equality, not bit equality.
  private static SqlFunction floatingKey(String side) {
    return new SqlFunction("$ANTI_" + side + "_FP_KEY", SqlKind.OTHER_FUNCTION,
            ReturnTypes.BIGINT, null, OperandTypes.NUMERIC, SqlFunctionCategory.SYSTEM);
  }

  private static final SqlFunction BUILD_KEY = floatingKey("BUILD");
  private static final SqlFunction PROBE_KEY = floatingKey("PROBE");

  public HeavyDBNotInToAntiJoinRule(RelBuilderFactory relBuilderFactory) {
    this(relBuilderFactory, false);
  }

  private HeavyDBNotInToAntiJoinRule(RelBuilderFactory relBuilderFactory, boolean nullDivByZero) {
    super(operand(Filter.class, any()),
            relBuilderFactory,
            "HeavyDBNotInToAntiJoinRule");
    this.nullDivByZero = nullDivByZero;
  }

  @Override
  public void onMatch(RelOptRuleCall call) {
    final Filter filter = call.rel(0);
    final Rewrite rewrite = analyze(filter);
    if (rewrite == null) {
      return;
    }

    final RelBuilder relBuilder = call.builder();
    RelNode left = filter.getInput();
    if (!rewrite.remainingConjuncts.isEmpty()) {
      relBuilder.push(left)
              .filter(RexUtil.composeConjunction(filter.getCluster().getRexBuilder(),
                      rewrite.remainingConjuncts));
      left = relBuilder.build();
    }

    final RexBuilder rexBuilder = filter.getCluster().getRexBuilder();
    RelNode right = rewrite.right;
    final RexNode antiCondition;
    final SqlTypeName keyType =
            right.getRowType().getFieldList().get(0).getType().getSqlTypeName();
    if (SqlTypeName.APPROX_TYPES.contains(keyType)) {
      // A grouped build materializes the computed key as a hashable column.
      relBuilder.push(right);
      relBuilder.project(rexBuilder.makeCall(BUILD_KEY, relBuilder.field(0)));
      right = relBuilder.aggregate(relBuilder.groupKey(0)).build();
      final RexNode probeKey = rexBuilder.makeCall(PROBE_KEY, rewrite.leftKey);
      antiCondition = rexBuilder.makeCall(SqlStdOperatorTable.EQUALS, probeKey,
              rexBuilder.makeInputRef(right.getRowType().getFieldList().get(0).getType(),
                      left.getRowType().getFieldCount()));
    } else {
      antiCondition = RelOptUtil.createEquiJoinCondition(left,
              ImmutableList.of(((RexInputRef) rewrite.leftKey).getIndex()), right,
              ImmutableList.of(0), rexBuilder);
    }
    call.transformTo(LogicalJoin.create(left,
            right,
            ImmutableList.of(),
            antiCondition,
            ImmutableSet.<CorrelationId>of(),
            JoinRelType.ANTI));
  }

  private Rewrite analyze(Filter filter) {
    if (!RexUtil.isDeterministic(filter.getCondition())) {
      return null;
    }
    final List<RexNode> remainingConjuncts = new ArrayList<RexNode>();
    Candidate selected = null;
    for (RexNode conjunct : RelOptUtil.conjunctions(filter.getCondition())) {
      final Candidate candidate = analyzeNotIn(conjunct, filter.getInput());
      if (selected == null && candidate != null) {
        selected = candidate;
      } else {
        remainingConjuncts.add(conjunct);
      }
    }
    if (selected == null) {
      return null;
    }
    return new Rewrite(selected.leftKey, selected.right, remainingConjuncts);
  }

  private Candidate analyzeNotIn(RexNode node, RelNode input) {
    if (!(node instanceof RexCall) || node.getKind() != SqlKind.NOT) {
      return null;
    }
    final RexCall notCall = (RexCall) node;
    if (notCall.getOperands().size() != 1 ||
            !(notCall.getOperands().get(0) instanceof RexSubQuery)) {
      return null;
    }
    final RexSubQuery subQuery = (RexSubQuery) notCall.getOperands().get(0);
    if (subQuery.getKind() != SqlKind.IN || subQuery.operands.size() != 1) {
      return null;
    }
    if (!RelOptUtil.getVariablesUsed(subQuery.rel).isEmpty()) {
      return null;
    }

    final RexNode probe = subQuery.operands.get(0);
    final SqlTypeName keyType = probe.getType().getSqlTypeName();
    RexNode source = probe;
    if (probe.getKind() == SqlKind.CAST && SqlTypeName.APPROX_TYPES.contains(keyType)) {
      // Use the IN comparison domain chosen by validation, even when it
      // narrows DOUBLE to FLOAT. Do not strip the cast from the emitted key.
      source = ((RexCall) probe).getOperands().get(0);
      if (!SqlTypeName.NUMERIC_TYPES.contains(source.getType().getSqlTypeName())) {
        return null;
      }
    }
    if (!(source instanceof RexInputRef) || probe.getType().isNullable()) {
      return null;
    }
    final RexInputRef leftRef = (RexInputRef) source;
    if (leftRef.getIndex() < 0 ||
            leftRef.getIndex() >= input.getRowType().getFieldCount() ||
            input.getRowType()
                    .getFieldList()
                    .get(leftRef.getIndex())
                    .getType()
                    .isNullable()) {
      return null;
    }
    if (subQuery.rel.getRowType().getFieldCount() != 1 ||
            subQuery.rel.getRowType().getFieldList().get(0).getType().isNullable()) {
      return null;
    }
    final SqlTypeName buildType =
            subQuery.rel.getRowType().getFieldList().get(0).getType().getSqlTypeName();
    if (keyType != buildType && (SqlTypeName.APPROX_TYPES.contains(keyType)
                                        || SqlTypeName.APPROX_TYPES.contains(buildType))) {
      return null;
    }
    if (nullDivByZero && (!hasDivisionFreeLineage(input, leftRef)
            || !hasDivisionFreeLineage(subQuery.rel, RexInputRef.of(0, subQuery.rel.getRowType())))) {
      return null;
    }
    return new Candidate(probe, subQuery.rel);
  }

  private static boolean hasDivisionFreeLineage(RelNode input, RexInputRef key) {
    final Set<RexNode> sources =
            input.getCluster().getMetadataQuery().getExpressionLineage(input, key);
    return sources != null && !sources.isEmpty()
            && sources.stream().allMatch(HeavyDBNotInToAntiJoinRule::isDivisionFree);
  }

  private static boolean isDivisionFree(RexNode expr) {
    return expr.getKind() != SqlKind.DIVIDE && (!(expr instanceof RexCall)
            || ((RexCall) expr).getOperands().stream().allMatch(
                    HeavyDBNotInToAntiJoinRule::isDivisionFree));
  }

  private static class Candidate {
    final RexNode leftKey;
    final RelNode right;

    Candidate(RexNode leftKey, RelNode right) {
      this.leftKey = leftKey;
      this.right = right;
    }
  }

  private static class Rewrite {
    final RexNode leftKey;
    final RelNode right;
    final List<RexNode> remainingConjuncts;

    Rewrite(RexNode leftKey, RelNode right, List<RexNode> remainingConjuncts) {
      this.leftKey = leftKey;
      this.right = right;
      this.remainingConjuncts = remainingConjuncts;
    }
  }
}
