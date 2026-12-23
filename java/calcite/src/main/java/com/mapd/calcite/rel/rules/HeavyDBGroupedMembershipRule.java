/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.rel.rules;

import org.apache.calcite.plan.RelOptRule;
import org.apache.calcite.plan.RelOptRuleCall;
import org.apache.calcite.plan.RelOptUtil;
import org.apache.calcite.plan.hep.HepRelVertex;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.core.Aggregate;
import org.apache.calcite.rel.core.AggregateCall;
import org.apache.calcite.rel.core.Filter;
import org.apache.calcite.rel.core.Join;
import org.apache.calcite.rel.core.JoinRelType;
import org.apache.calcite.rel.core.Project;
import org.apache.calcite.rel.core.RelFactories;
import org.apache.calcite.rel.core.TableScan;
import org.apache.calcite.rel.hint.Hintable;
import org.apache.calcite.rel.logical.LogicalAggregate;
import org.apache.calcite.rex.RexCall;
import org.apache.calcite.rex.RexInputRef;
import org.apache.calcite.rex.RexLiteral;
import org.apache.calcite.rex.RexNode;
import org.apache.calcite.rex.RexOver;
import org.apache.calcite.sql.SqlKind;
import org.apache.calcite.sql.fun.SqlStdOperatorTable;
import org.apache.calcite.sql.type.SqlTypeUtil;
import org.apache.calcite.tools.RelBuilder;
import org.apache.calcite.util.ImmutableBitSet;

import java.util.List;

/**
 * Restricts a decorrelated aggregate to keys that can pass an enclosing IN.
 *
 * <p>The outer lookup and its predicate remain in place. A key outside the
 * filtered lookup cannot satisfy the inner equality. Following only grouping
 * columns removes entire groups, and making the extra keys distinct preserves
 * the multiplicity of every surviving group's input.
 */
public final class HeavyDBGroupedMembershipRule extends RelOptRule {
  public static final HeavyDBGroupedMembershipRule INSTANCE =
          new HeavyDBGroupedMembershipRule();

  private HeavyDBGroupedMembershipRule() {
    super(operand(Filter.class, operand(Join.class, any())),
            RelFactories.LOGICAL_BUILDER,
            "HeavyDBGroupedMembershipRule");
  }

  @Override
  public void onMatch(RelOptRuleCall call) {
    final Filter filter = call.rel(0);
    final Join membership = call.rel(1);
    final RelNode source = unwrap(membership.getLeft());
    final RelNode right = unwrap(membership.getRight());
    if (!(source instanceof Join) || !(right instanceof Aggregate)
            || !plainJoin(membership, JoinRelType.INNER)
            || membership.getCondition().getKind() != SqlKind.EQUALS
            || !filter.getHints().isEmpty() || !filter.getVariablesSet().isEmpty()) {
      return;
    }
    final Aggregate distinct = (Aggregate) right;
    if (distinct.getGroupType() != Aggregate.Group.SIMPLE || distinct.getGroupCount() != 1
            || !distinct.getAggCallList().isEmpty() || !distinct.getHints().isEmpty()) {
      return;
    }
    final List<RexNode> operands = ((RexCall) membership.getCondition()).getOperands();
    if (!integerEquality(operands)) {
      return;
    }
    final int a = ((RexInputRef) operands.get(0)).getIndex();
    final int b = ((RexInputRef) operands.get(1)).getIndex();
    final int key = Math.min(a, b);
    final int width = source.getRowType().getFieldCount();
    if (key >= width || Math.max(a, b) != width
            || !filteredLookup((Join) source, key, filter.getCondition())
            || !RelOptUtil.getVariablesUsed(filter).isEmpty()) {
      return;
    }

    final RelBuilder builder = call.builder();
    builder.push(source).filter(filter.getCondition());
    final RelNode projected = builder.project(builder.field(key)).build();
    final RelNode keys = LogicalAggregate.create(
            projected, List.of(), ImmutableBitSet.of(0), null, List.of());
    final RelNode input = restrict(builder,
            unwrap(distinct.getInput()),
            distinct.getGroupSet().nth(0),
            keys,
            false);
    if (input != null) {
      final RelNode reduced = distinct.copy(distinct.getTraitSet(), List.of(input));
      final RelNode join = membership.copy(
              membership.getTraitSet(), List.of(membership.getLeft(), reduced));
      call.transformTo(filter.copy(filter.getTraitSet(), join, filter.getCondition()));
    }
  }

  // Before join reordering, the lookup is a cross product with both the join
  // equality and a literal restriction in the filter above the IN.
  private static boolean filteredLookup(Join join, int key, RexNode predicate) {
    if (!plainJoin(join, JoinRelType.INNER) || !join.getCondition().isAlwaysTrue()
            || !(unwrap(join.getLeft()) instanceof TableScan)
            || !(unwrap(join.getRight()) instanceof TableScan)
            || hinted(unwrap(join.getLeft())) || hinted(unwrap(join.getRight()))) {
      return false;
    }
    final int split = join.getLeft().getRowType().getFieldCount();
    final int width = join.getRowType().getFieldCount();
    boolean connected = false;
    boolean filtered = false;
    for (RexNode term : RelOptUtil.conjunctions(predicate)) {
      if (term.getKind() != SqlKind.EQUALS
              || RelOptUtil.InputFinder.bits(term).length() > width) {
        return false;
      }
      final List<RexNode> args = ((RexCall) term).getOperands();
      if (integerEquality(args)) {
        final int lhs = ((RexInputRef) args.get(0)).getIndex();
        final int rhs = ((RexInputRef) args.get(1)).getIndex();
        if ((lhs < split) == (rhs < split)) {
          return false;
        }
        final RelNode dimension = unwrap(key < split ? join.getRight() : join.getLeft());
        final int column = key < split ? Math.max(lhs, rhs) - split : Math.min(lhs, rhs);
        // Avoid repeating a potentially many-to-many lookup. The resulting
        // membership keys still need DISTINCT, even for a unique dimension.
        connected |= dimension.getTable().isKey(ImmutableBitSet.of(column));
      } else if (args.get(0) instanceof RexInputRef && args.get(1) instanceof RexLiteral) {
        filtered |= (((RexInputRef) args.get(0)).getIndex() < split) != (key < split);
      } else {
        return false;
      }
    }
    return connected && filtered;
  }

  private static RelNode restrict(RelBuilder builder,
          RelNode node,
          int key,
          RelNode keys,
          boolean grouped) {
    if (hinted(node)) {
      return null;
    }
    if (node instanceof Project) {
      final Project project = (Project) node;
      if (!(project.getProjects().get(key) instanceof RexInputRef)
              || !project.getProjects().stream().allMatch(grouped
                              ? RexInputRef.class::isInstance
                              : HeavyDBGroupedMembershipRule::safe)) {
        return null;
      }
      key = ((RexInputRef) project.getProjects().get(key)).getIndex();
    } else if (node instanceof Filter) {
      if (grouped || !safe(((Filter) node).getCondition())) {
        return null;
      }
    } else if (node instanceof Aggregate) {
      final Aggregate aggregate = (Aggregate) node;
      if (grouped || aggregate.getGroupType() != Aggregate.Group.SIMPLE
              || key >= aggregate.getGroupCount() || aggregate.getAggCallList().isEmpty()) {
        return null;
      }
      for (AggregateCall call : aggregate.getAggCallList()) {
        if (call.getAggregation() != SqlStdOperatorTable.SUM
                || !SqlTypeUtil.isExactNumeric(call.getType()) || call.isApproximate()
                || call.isDistinct() || call.hasFilter()
                || !call.getCollation().getFieldCollations().isEmpty()
                || HeavyDBAggregateCallUtils.hasExtendedOperands(call)) {
          return null;
        }
      }
      key = aggregate.getGroupSet().nth(key);
      grouped = true;
    } else if (node instanceof Join && grouped) {
      final Join join = (Join) node;
      final RelNode preserved = unwrap(join.getLeft());
      if (!plainJoin(join, JoinRelType.LEFT) || !safe(join.getCondition())
              || key >= preserved.getRowType().getFieldCount()
              || !(preserved instanceof Join)
              || !plainJoin((Join) preserved, JoinRelType.INNER)
              || !(unwrap(preserved.getInput(0)) instanceof TableScan)
              || key >= preserved.getInput(0).getRowType().getFieldCount()
              || !plainDetail(unwrap(join.getRight()))
              || !safe(((Join) preserved).getCondition())) {
        return null;
      }
      // Keep the original field numbering of the preserved input. The new
      // left child is a projection, so the same rule cannot match it again.
      builder.push(preserved);
      final List<RexNode> fields = builder.fields();
      builder.push(keys);
      builder.join(JoinRelType.INNER,
              builder.equals(builder.field(2, 0, key), builder.field(2, 1, 0)));
      final RelNode filtered = builder.project(fields).build();
      return join.copy(join.getTraitSet(), List.of(filtered, join.getRight()));
    } else {
      return null;
    }
    final RelNode child = restrict(builder, unwrap(node.getInput(0)), key, keys, grouped);
    return child == null ? null : node.copy(node.getTraitSet(), List.of(child));
  }

  private static boolean plainDetail(RelNode rel) {
    if (hinted(rel)) {
      return false;
    }
    if (rel instanceof Project) {
      final Project project = (Project) rel;
      if (!project.getProjects().stream().allMatch(
                  expr -> expr instanceof RexInputRef || expr instanceof RexLiteral)) {
        return false;
      }
      rel = unwrap(project.getInput());
    }
    return rel instanceof TableScan && !hinted(rel);
  }

  private static boolean safe(RexNode expression) {
    if (expression instanceof RexInputRef || expression instanceof RexLiteral) {
      return true;
    }
    if (!(expression instanceof RexCall) || expression instanceof RexOver) {
      return false;
    }
    final RexCall call = (RexCall) expression;
    switch (call.getKind()) {
      case CAST:
        if (!SqlTypeUtil.isExactNumeric(call.getType())
                || !SqlTypeUtil.isExactNumeric(call.getOperands().get(0).getType())) {
          return false;
        }
        break;
      case TIMES:
      case SEARCH:
      case AND:
      case EQUALS:
      case GREATER_THAN:
      case LESS_THAN:
      case GREATER_THAN_OR_EQUAL:
      case LESS_THAN_OR_EQUAL:
        break;
      default:
        return false;
    }
    return call.getOperator().isDeterministic()
            && call.getOperands().stream().allMatch(HeavyDBGroupedMembershipRule::safe);
  }

  private static boolean integerEquality(List<RexNode> args) {
    return args.get(0) instanceof RexInputRef && args.get(1) instanceof RexInputRef
            && SqlTypeUtil.isIntType(args.get(0).getType())
            && args.get(0).getType().getSqlTypeName()
            == args.get(1).getType().getSqlTypeName();
  }

  private static boolean plainJoin(Join join, JoinRelType type) {
    return join.getJoinType() == type && !hinted(join) && join.getVariablesSet().isEmpty()
            && join.getSystemFieldList().isEmpty();
  }

  private static boolean hinted(RelNode node) {
    return node instanceof Hintable && !((Hintable) node).getHints().isEmpty();
  }

  private static RelNode unwrap(RelNode node) {
    return node instanceof HepRelVertex ? ((HepRelVertex) node).getCurrentRel() : node;
  }
}
