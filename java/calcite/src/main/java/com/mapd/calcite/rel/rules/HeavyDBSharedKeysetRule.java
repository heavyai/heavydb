/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.rel.rules;

import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.RelShuttleImpl;
import org.apache.calcite.rel.core.Aggregate;
import org.apache.calcite.rel.core.AggregateCall;
import org.apache.calcite.rel.core.Filter;
import org.apache.calcite.rel.core.Join;
import org.apache.calcite.rel.core.JoinRelType;
import org.apache.calcite.rel.core.Project;
import org.apache.calcite.rel.core.TableScan;
import org.apache.calcite.rel.hint.Hintable;
import org.apache.calcite.rel.logical.LogicalAggregate;
import org.apache.calcite.rel.logical.LogicalFilter;
import org.apache.calcite.rel.logical.LogicalJoin;
import org.apache.calcite.rel.logical.LogicalProject;
import org.apache.calcite.rel.type.RelDataType;
import org.apache.calcite.rex.RexCall;
import org.apache.calcite.rex.RexInputRef;
import org.apache.calcite.rex.RexLiteral;
import org.apache.calcite.rex.RexNode;
import org.apache.calcite.rex.RexUtil;
import org.apache.calcite.sql.SqlOperator;
import org.apache.calcite.sql.fun.SqlStdOperatorTable;
import org.apache.calcite.sql.type.SqlTypeName;
import org.apache.calcite.sql.type.SqlTypeUtil;
import org.apache.calcite.util.ImmutableBitSet;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Derive a composite reduction keyset from an already required distinct
 * key/payload relation. Never let multiple payloads multiply the reduction
 * input. A threshold membership test can use one maximum per key instead.
 */
public final class HeavyDBSharedKeysetRule extends RelShuttleImpl {
  private static boolean stable(RexNode expr) {
    if (expr instanceof RexInputRef || expr instanceof RexLiteral) {
      return true;
    }
    if (!(expr instanceof RexCall)) {
      return false;
    }
    RexCall call = (RexCall) expr;
    switch (expr.getKind()) {
      case AND:
      case LIKE:
      case EQUALS:
        return call.getOperator().isDeterministic() && !call.getOperator().isDynamicFunction()
                && call.getOperands().stream().allMatch(HeavyDBSharedKeysetRule::stable);
      default:
        return false;
    }
  }

  private static boolean plain(RelNode n) {
    return n.getVariablesSet().isEmpty()
            && (!(n instanceof Hintable) || ((Hintable) n).getHints().isEmpty());
  }

  private static boolean distinct(RelNode n) {
    if (!(n instanceof Aggregate) || !plain(n)) {
      return false;
    }
    Aggregate a = (Aggregate) n;
    return a.getGroupType() == Aggregate.Group.SIMPLE && a.getAggCallList().isEmpty()
            && a.getGroupSet().equals(ImmutableBitSet.range(a.getInput().getRowType().getFieldCount()));
  }

  private static boolean stableInput(RelNode n) {
    if (!plain(n)) {
      return false;
    }
    if (n instanceof TableScan) {
      return true;
    }
    if (n instanceof Project) {
      return ((Project) n).getProjects().stream().allMatch(RexInputRef.class::isInstance)
              && stableInput(n.getInput(0));
    }
    if (n instanceof Filter) {
      return stable(((Filter) n).getCondition()) && stableInput(n.getInput(0));
    }
    if (n instanceof Join) {
      Join join = (Join) n;
      return join.getJoinType() == JoinRelType.INNER && join.getSystemFieldList().isEmpty()
              && stable(join.getCondition()) && stableInput(join.getLeft())
              && stableInput(join.getRight());
    }
    return distinct(n) && stableInput(n.getInput(0));
  }

  private static boolean prefix(Project p) {
    List<RexNode> fields = p.getProjects();
    for (int i = 0; i < fields.size(); i++) {
      if (!(fields.get(i) instanceof RexInputRef)
              || ((RexInputRef) fields.get(i)).getIndex() != i) {
        return false;
      }
    }
    return plain(p);
  }

  private static RelNode source(Project p) {
    RelNode n = p.getInput();
    while (n instanceof Project && prefix((Project) n)) {
      n = n.getInput(0);
    }
    return n;
  }

  private static boolean ref(RexNode n, int index) {
    return n instanceof RexInputRef && ((RexInputRef) n).getIndex() == index;
  }

  private static boolean call(RexNode n, SqlOperator op, int arity) {
    return n instanceof RexCall && ((RexCall) n).getOperator() == op
            && ((RexCall) n).getOperands().size() == arity;
  }

  // Both joins must use exactly the same pair of ordinary equalities.
  // The left row is (key0, key1, value) in each case.
  private static boolean pairJoin(Join join, int terms) {
    if (!plain(join) || join.getJoinType() != JoinRelType.INNER
            || !join.getSystemFieldList().isEmpty()
            || join.getLeft().getRowType().getFieldCount() != 3
            || !call(join.getCondition(), SqlStdOperatorTable.AND, terms)) {
      return false;
    }
    for (int i = 0; i < 2; i++) {
      RexNode eq = ((RexCall) join.getCondition()).getOperands().get(i);
      if (!call(eq, SqlStdOperatorTable.EQUALS, 2)) {
        return false;
      }
      List<RexNode> args = ((RexCall) eq).getOperands();
      if (!ref(args.get(0), i) || !ref(args.get(1), i + 3)
              || !SqlTypeUtil.isIntType(args.get(0).getType())
              || !args.get(0).getType().equals(args.get(1).getType())) {
        return false;
      }
    }
    return true;
  }

  // Comparison can implicitly rescale even an uncast INTEGER to the larger
  // operand scale. Multiplying any int32 by 10^9 fits in int64; 10^10 does
  // not. Overflow could make testing only the maximum observably different.
  private static boolean safeComparisonType(RelDataType type) {
    if (type.getSqlTypeName() == SqlTypeName.DECIMAL) {
      return type.getPrecision() <= 19 && type.getScale() >= 0 && type.getScale() <= 9;
    }
    return SqlTypeUtil.isIntType(type);
  }

  private static boolean threshold(RexNode test) {
    if (!call(test, SqlStdOperatorTable.GREATER_THAN, 2)) {
      return false;
    }
    List<RexNode> args = ((RexCall) test).getOperands();
    if (!safeComparisonType(args.get(0).getType())
            || !safeComparisonType(args.get(1).getType())) {
      return false;
    }
    RexNode payload = args.get(0);
    if (call(payload, SqlStdOperatorTable.CAST, 1)) {
      RelDataType type = payload.getType();
      if (type.getSqlTypeName() != SqlTypeName.DECIMAL
              || type.getPrecision() - type.getScale() < 10) {
        return false;
      }
      payload = ((RexCall) payload).getOperands().get(0);
    }
    if (!ref(payload, 2) || payload.getType().getSqlTypeName() != SqlTypeName.INTEGER) {
      return false;
    }
    RexNode limit = args.get(1);
    // The limit is constant per pair. Inspect through the final decimal
    // coercion, but preserve the entire expression (including that cast).
    if (call(limit, SqlStdOperatorTable.CAST, 1)
            && limit.getType().getSqlTypeName() == SqlTypeName.DECIMAL) {
      limit = ((RexCall) limit).getOperands().get(0);
    }
    if (call(limit, SqlStdOperatorTable.MULTIPLY, 2)) {
      List<RexNode> factors = ((RexCall) limit).getOperands();
      if (!(factors.get(0) instanceof RexLiteral)
              || !SqlTypeUtil.isExactNumeric(factors.get(0).getType())) {
        return false;
      }
      limit = factors.get(1);
    }
    return ref(limit, 5) && SqlTypeUtil.isExactNumeric(limit.getType());
  }

  @Override
  public RelNode visit(LogicalAggregate aggregate) {
    // First let visit(LogicalJoin) establish shared producer identity.
    RelNode original = super.visit(aggregate);
    if (!distinct(original) || !(original.getInput(0) instanceof LogicalProject)) {
      return original;
    }
    Project output = (Project) original.getInput(0);
    if (!plain(output) || output.getProjects().size() != 1
            || !(ref(output.getProjects().get(0), 0) || ref(output.getProjects().get(0), 1))
            || !(output.getInput() instanceof LogicalJoin)) {
      return original;
    }
    Join join = (Join) output.getInput();
    if (!pairJoin(join, 3) || !distinct(join.getLeft())
            || !(join.getRight() instanceof LogicalAggregate)) {
      return original;
    }
    RexNode test = ((RexCall) join.getCondition()).getOperands().get(2);
    Aggregate payload = (Aggregate) join.getLeft();
    Aggregate values = (Aggregate) join.getRight();
    if (!threshold(test) || !stableInput(payload.getInput()) || !plain(values)
            || values.getGroupType() != Aggregate.Group.SIMPLE
            || !values.getGroupSet().equals(ImmutableBitSet.range(2))
            || values.getAggCallList().size() != 1
            || !(values.getInput() instanceof LogicalProject)) {
      return original;
    }
    AggregateCall sum = values.getAggCallList().get(0);
    Project columns = (Project) values.getInput();
    if (sum.getAggregation() != SqlStdOperatorTable.SUM || sum.isDistinct()
            || sum.isApproximate() || sum.hasFilter() || sum.distinctKeys != null
            || !sum.rexList.isEmpty() || !sum.getCollation().getFieldCollations().isEmpty()
            || !sum.getArgList().equals(Collections.singletonList(2))
            || !prefix(columns) || columns.getProjects().size() != 3
            || !SqlTypeUtil.isExactNumeric(columns.getProjects().get(2).getType())
            || !(columns.getInput() instanceof LogicalJoin)) {
      return original;
    }
    Join reduction = (Join) columns.getInput();
    if (!pairJoin(reduction, 2) || !(reduction.getRight() instanceof LogicalAggregate)) {
      return original;
    }
    Aggregate keys = (Aggregate) reduction.getRight();
    if (keys.getInput() != payload || !plain(keys) || !keys.getAggCallList().isEmpty()
            || keys.getGroupType() != Aggregate.Group.SIMPLE
            || !keys.getGroupSet().equals(ImmutableBitSet.range(2))) {
      return original;
    }

    // DISTINCT sees only a key. Some payload exceeds this key's threshold
    // iff its maximum does. NULL maxima or sums still cannot pass the test.
    AggregateCall max = AggregateCall.create(SqlStdOperatorTable.MAX,
            false, Collections.singletonList(2), 2, payload.getInput(), null, "payload_max");
    Aggregate maxima = keys.copy(keys.getTraitSet(), payload.getInput(),
            keys.getGroupSet(), null, Collections.singletonList(max));
    if (!maxima.getRowType().equalsSansFieldNames(payload.getRowType())) {
      return original;
    }
    Join matched = reduction.copy(reduction.getTraitSet(), reduction.getCondition(),
            reduction.getLeft(), maxima, reduction.getJoinType(), reduction.isSemiJoinDone());
    List<RexNode> fields = new ArrayList<>(columns.getProjects());
    fields.add(join.getCluster().getRexBuilder().makeInputRef(matched, 5));
    RelNode input = LogicalProject.create(matched, Collections.emptyList(), fields,
            Arrays.asList("key0", "key1", "value", "payload_max"));
    // One maximum per pair: grouping by it preserves the original SUM inputs.
    Aggregate grouped = values.copy(values.getTraitSet(), input,
            ImmutableBitSet.of(0, 1, 3), null, values.getAggCallList());
    // (key0, key1, max, key0, key1, sum) -> (key0, key1, max, sum).
    RelNode filtered = LogicalFilter.create(grouped, RexUtil.shift(test, 5, -2));
    RelNode projected = output.copy(output.getTraitSet(), Collections.singletonList(filtered));
    return original.copy(original.getTraitSet(), Collections.singletonList(projected));
  }

  @Override
  public RelNode visit(LogicalJoin join) {
    if (!plain(join) || join.getJoinType() != JoinRelType.INNER
            || !distinct(join.getLeft()) || !(join.getRight() instanceof Aggregate)
            || !(join.getLeft().getInput(0) instanceof Project)
            || !(join.getRight().getInput(0) instanceof Project)) {
      return super.visit(join);
    }
    Aggregate payload = (Aggregate) join.getLeft();
    Aggregate values = (Aggregate) join.getRight();
    Project columns = (Project) values.getInput();
    if (values.getAggCallList().isEmpty() || !plain(values) || !plain(columns)
            || !(columns.getInput() instanceof Join)) {
      return super.visit(join);
    }
    Join reduction = (Join) columns.getInput();
    if (reduction.getJoinType() != JoinRelType.INNER || !plain(reduction)
            || !distinct(reduction.getRight())
            || !(reduction.getRight().getInput(0) instanceof Project)) {
      return super.visit(join);
    }
    Aggregate keys = (Aggregate) reduction.getRight();
    Project keyColumns = (Project) keys.getInput();
    Project all = (Project) payload.getInput();
    if (keys.getGroupCount() < 2 || payload.getGroupCount() != keys.getGroupCount() + 1
            || !prefix(keyColumns) || !prefix(all)) {
      return super.visit(join);
    }
    RelNode common = source(all);
    if (!(common instanceof Join) || !common.deepEquals(source(keyColumns))
            || !stableInput(common)) {
      return super.visit(join);
    }
    Aggregate sharedKeys = keys.copy(keys.getTraitSet(), payload, keys.getGroupSet(),
            keys.getGroupSets(), keys.getAggCallList());
    if (!sharedKeys.getRowType().equalsSansFieldNames(keys.getRowType())) {
      return super.visit(join);
    }
    Join reduced = reduction.copy(reduction.getTraitSet(), reduction.getCondition(),
            reduction.getLeft(), sharedKeys, reduction.getJoinType(), reduction.isSemiJoinDone());
    RelNode input = columns.copy(columns.getTraitSet(), Collections.singletonList(reduced));
    return join.copy(join.getTraitSet(), join.getCondition(), payload,
            values.copy(values.getTraitSet(), Collections.singletonList(input)),
            join.getJoinType(), join.isSemiJoinDone());
  }
}
