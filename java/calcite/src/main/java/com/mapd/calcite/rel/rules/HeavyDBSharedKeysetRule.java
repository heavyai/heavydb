/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.rel.rules;

import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.RelShuttleImpl;
import org.apache.calcite.rel.core.Aggregate;
import org.apache.calcite.rel.core.Filter;
import org.apache.calcite.rel.core.Join;
import org.apache.calcite.rel.core.JoinRelType;
import org.apache.calcite.rel.core.Project;
import org.apache.calcite.rel.core.TableScan;
import org.apache.calcite.rel.hint.Hintable;
import org.apache.calcite.rel.logical.LogicalJoin;
import org.apache.calcite.rex.RexCall;
import org.apache.calcite.rex.RexInputRef;
import org.apache.calcite.rex.RexLiteral;
import org.apache.calcite.rex.RexNode;
import org.apache.calcite.util.ImmutableBitSet;

import java.util.Collections;
import java.util.List;

/**
 * Derive a composite reduction keyset from an already required distinct
 * key/payload relation. Keep the second DISTINCT: two payloads for one key
 * must not cause the reduction join to multiply the aggregate input.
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
