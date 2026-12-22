/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package com.mapd.calcite.rel.rules;

import com.mapd.calcite.parser.HeavyDBTable;

import org.apache.calcite.plan.RelOptRule;
import org.apache.calcite.plan.RelOptRuleCall;
import org.apache.calcite.plan.RelOptUtil;
import org.apache.calcite.plan.hep.HepRelVertex;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.RelReferentialConstraint;
import org.apache.calcite.rel.core.JoinRelType;
import org.apache.calcite.rel.core.TableScan;
import org.apache.calcite.rel.logical.LogicalFilter;
import org.apache.calcite.rel.logical.LogicalJoin;
import org.apache.calcite.rel.type.RelDataType;
import org.apache.calcite.rex.RexBuilder;
import org.apache.calcite.rex.RexCall;
import org.apache.calcite.rex.RexInputRef;
import org.apache.calcite.rex.RexLiteral;
import org.apache.calcite.rex.RexNode;
import org.apache.calcite.rex.RexUtil;
import org.apache.calcite.sql.SqlKind;
import org.apache.calcite.sql.type.SqlTypeUtil;
import org.apache.calcite.util.ImmutableBitSet;
import org.apache.calcite.util.mapping.IntPair;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Evaluate string lists and ranges on dimension scans instead of repeatedly on
 * the fact rows. In mixed filters, also prefilter multiple dimensions with
 * string equalities when native ranked filtering is unavailable. Only rewrite a
 * chain of inner joins with one declared fact-to-dimension key at each step.
 */
public class HeavyDBDimensionFilterRule extends RelOptRule {
  public static final HeavyDBDimensionFilterRule INSTANCE =
          new HeavyDBDimensionFilterRule();

  private HeavyDBDimensionFilterRule() {
    super(operand(LogicalFilter.class, operand(LogicalJoin.class, any())));
  }

  @Override
  public void onMatch(RelOptRuleCall call) {
    final LogicalFilter filter = call.rel(0);
    if (!filter.getHints().isEmpty() || !filter.getVariablesSet().isEmpty()
            || !RelOptUtil.getVariablesUsed(filter).isEmpty()
            || !RexUtil.isDeterministic(filter.getCondition())) {
      return;
    }
    final List<LogicalJoin> joins = new ArrayList<>();
    RelNode input = call.rel(1);
    while (input instanceof LogicalJoin) {
      final LogicalJoin join = (LogicalJoin) input;
      if (join.getJoinType() != JoinRelType.INNER || !join.getHints().isEmpty()
              || !join.getVariablesSet().isEmpty() || !join.getSystemFieldList().isEmpty()
              || join.isSemiJoinDone()
              || !(unwrap(join.getRight()) instanceof TableScan)) {
        return;
      }
      joins.add(join);
      input = unwrap(join.getLeft());
    }
    if (!(input instanceof TableScan) || !((TableScan) input).getHints().isEmpty()) {
      return;
    }
    final TableScan fact = (TableScan) input;
    final Set<List<String>> tables = new HashSet<>();
    tables.add(fact.getTable().getQualifiedName());
    final List<RexNode> terms = RelOptUtil.conjunctions(filter.getCondition());
    boolean hasRangeOrList = false;
    for (RexNode term : terms) {
      final ImmutableBitSet refs = RelOptUtil.InputFinder.bits(term);
      if (refs.cardinality() != 1 || !literalComparison(term)
              || refs.nextSetBit(0) < fact.getRowType().getFieldCount()) {
        return;
      }
      hasRangeOrList |= term.getKind() != SqlKind.EQUALS;
    }
    if (!hasRangeOrList) {
      return;
    }
    // Materialization is per dimension. Once a list or range filters a scan,
    // the stored-table prefilter can no longer consume its other predicates.
    final Map<Integer, List<RexNode>> filtered = new HashMap<>();
    final Set<Integer> equalityOnly = new HashSet<>();
    for (LogicalJoin join : joins) {
      final TableScan dim = (TableScan) unwrap(join.getRight());
      final IntPair key = factKey(join, fact, dim);
      if (key == null || !tables.add(dim.getTable().getQualifiedName())
              || !dim.getHints().isEmpty()) {
        return;
      }
      final int start = join.getLeft().getRowType().getFieldCount();
      final List<RexNode> local = new ArrayList<>();
      boolean hasStringRangeOrList = false;
      boolean needsFallback = false;
      for (RexNode term : terms) {
        final int ref = RelOptUtil.InputFinder.bits(term).nextSetBit(0);
        if (ref >= start && ref < join.getRowType().getFieldCount()
                && SqlTypeUtil.isCharacter(
                        dim.getRowType().getFieldList().get(ref - start).getType())) {
          local.add(term);
          if (term.getKind() != SqlKind.EQUALS) {
            hasStringRangeOrList = true;
          } else if (!preferNativeFilter(fact, dim, key, ref - start)) {
            needsFallback = true;
          }
        }
      }
      if (!hasStringRangeOrList && !needsFallback) {
        continue;
      }
      if (dim.getRowType().getFieldList().stream().anyMatch(field
                  -> !SqlTypeUtil.isNumeric(field.getType())
                          && !SqlTypeUtil.isCharacter(field.getType())
                          && !SqlTypeUtil.isDatetime(field.getType()))) {
        if (hasStringRangeOrList) {
          return;
        }
        continue;
      }
      filtered.put(start, local);
      if (!hasStringRangeOrList) {
        equalityOnly.add(start);
      }
    }
    // Retain the reusable build when just one additional dimension would
    // materialize solely for equality predicates.
    if (equalityOnly.size() == 1) {
      filtered.keySet().removeAll(equalityOnly);
    }
    if (filtered.isEmpty()) {
      return;
    }
    final List<RexNode> remaining = new ArrayList<>(terms);
    final RexBuilder rex = filter.getCluster().getRexBuilder();
    for (int i = joins.size() - 1; i >= 0; --i) {
      final LogicalJoin join = joins.get(i);
      final int start = join.getLeft().getRowType().getFieldCount();
      RelNode right = join.getRight();
      final List<RexNode> local = filtered.get(start);
      if (local != null) {
        remaining.removeAll(local);
        right = LogicalFilter.create(
                right, RexUtil.shift(RexUtil.composeConjunction(rex, local), -start));
      }
      input = join.copy(join.getTraitSet(),
              join.getCondition(),
              input,
              right,
              join.getJoinType(),
              false);
    }
    call.transformTo(remaining.isEmpty()
                    ? input
                    : filter.copy(filter.getTraitSet(),
                            input,
                            RexUtil.composeConjunction(rex, remaining)));
  }

  private static boolean preferNativeFilter(
          TableScan fact, TableScan dim, IntPair key, int column) {
    if (!Boolean.getBoolean("heavydb.preferRankedDictionaryFilter")
            || dim.getRowType().getFieldList().get(column).getType().isNullable()) {
      return false;
    }
    final HeavyDBTable probe = fact.getTable().unwrap(HeavyDBTable.class);
    final HeavyDBTable build = dim.getTable().unwrap(HeavyDBTable.class);
    return probe != null && build != null && probe.isFixed32BigInt(key.source)
            && build.isFixed32BigInt(key.target) && build.isDictionaryEncodedString(column);
  }

  private static IntPair factKey(LogicalJoin join, TableScan fact, TableScan dim) {
    final RexNode condition = join.getCondition();
    if (!(condition instanceof RexCall) || condition.getKind() != SqlKind.EQUALS) {
      return null;
    }
    final List<RexNode> args = ((RexCall) condition).getOperands();
    if (!(args.get(0) instanceof RexInputRef) || !(args.get(1) instanceof RexInputRef)) {
      return null;
    }
    final int a = ((RexInputRef) args.get(0)).getIndex();
    final int b = ((RexInputRef) args.get(1)).getIndex();
    final int from = Math.min(a, b);
    final int to = Math.max(a, b) - join.getLeft().getRowType().getFieldCount();
    if (to < 0 || from >= fact.getRowType().getFieldCount()) {
      return null;
    }
    final RelDataType type = fact.getRowType().getFieldList().get(from).getType();
    if (type.isNullable() || !SqlTypeUtil.isIntType(type)
            || !type.equals(dim.getRowType().getFieldList().get(to).getType())) {
      return null;
    }
    final List<RelReferentialConstraint> keys =
            fact.getTable().getReferentialConstraints();
    final IntPair pair = IntPair.of(from, to);
    return keys != null
            && keys.stream().anyMatch(key
                    -> fact.getTable().getQualifiedName().equals(
                               key.getSourceQualifiedName())
                            && dim.getTable().getQualifiedName().equals(
                                    key.getTargetQualifiedName())
                            && key.getColumnPairs().equals(
                                    java.util.Collections.singletonList(pair)))
            ? pair
            : null;
  }

  private static boolean literalComparison(RexNode term) {
    if (!(term instanceof RexCall)) {
      return false;
    }
    final List<RexNode> args = ((RexCall) term).getOperands();
    switch (term.getKind()) {
      case OR:
      case AND:
        return args.stream().allMatch(HeavyDBDimensionFilterRule::literalComparison);
      case EQUALS:
      case GREATER_THAN:
      case LESS_THAN:
      case GREATER_THAN_OR_EQUAL:
      case LESS_THAN_OR_EQUAL:
      case SEARCH:
        return args.size() == 2 && args.get(0) instanceof RexInputRef
                && args.get(1) instanceof RexLiteral;
      default:
        return false;
    }
  }

  private static RelNode unwrap(RelNode rel) {
    return rel instanceof HepRelVertex ? ((HepRelVertex) rel).getCurrentRel() : rel;
  }
}
