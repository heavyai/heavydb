/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.rel.rules;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;
import com.mapd.calcite.parser.HeavyDBTable;

import org.apache.calcite.plan.RelOptUtil;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.core.Aggregate;
import org.apache.calcite.rel.core.AggregateCall;
import org.apache.calcite.rel.core.Filter;
import org.apache.calcite.rel.core.Join;
import org.apache.calcite.rel.core.JoinRelType;
import org.apache.calcite.rel.core.Project;
import org.apache.calcite.rel.core.Sort;
import org.apache.calcite.rel.core.TableScan;
import org.apache.calcite.rel.hint.Hintable;
import org.apache.calcite.rel.logical.LogicalAggregate;
import org.apache.calcite.rel.logical.LogicalFilter;
import org.apache.calcite.rel.logical.LogicalJoin;
import org.apache.calcite.rel.logical.LogicalProject;
import org.apache.calcite.rex.RexBuilder;
import org.apache.calcite.rex.RexCall;
import org.apache.calcite.rex.RexInputRef;
import org.apache.calcite.rex.RexLiteral;
import org.apache.calcite.rex.RexNode;
import org.apache.calcite.rex.RexUtil;
import org.apache.calcite.schema.Statistic;
import org.apache.calcite.schema.Table;
import org.apache.calcite.sql.SqlKind;
import org.apache.calcite.sql.fun.SqlStdOperatorTable;
import org.apache.calcite.sql.type.SqlTypeName;
import org.apache.calcite.sql.type.SqlTypeUtil;
import org.apache.calcite.util.ImmutableBitSet;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * Share a narrow, filtered candidate set between a grouped extremum and
 * the detail rows compared with it. The extra lookup in the detail arm
 * must restrict whole groups; filtering individual values changes MIN/MAX.
 */
public final class HeavyDBSharedExtremaRule {
  private HeavyDBSharedExtremaRule() {}

  private static int width(RelNode node) {
    return node.getRowType().getFieldCount();
  }

  private static int ref(RexNode value) {
    return value instanceof RexInputRef ? ((RexInputRef) value).getIndex() : -1;
  }

  private static boolean safe(RexNode e) {
    if (e instanceof RexInputRef || e instanceof RexLiteral) {
      return true;
    }
    if (!(e instanceof RexCall)) {
      return false;
    }
    RexCall call = (RexCall) e;
    switch (e.getKind()) {
      case AND:
      case OR:
      case LIKE:
      case EQUALS:
      case LESS_THAN:
      case LESS_THAN_OR_EQUAL:
      case GREATER_THAN:
      case GREATER_THAN_OR_EQUAL:
        return call.getOperator().isDeterministic() && !call.getOperator().isDynamicFunction()
                && call.getOperands().stream().allMatch(HeavyDBSharedExtremaRule::safe);
      default:
        return false;
    }
  }

  private static boolean plain(RelNode n) {
    return (!(n instanceof Hintable) || ((Hintable) n).getHints().isEmpty())
            && n.getVariablesSet().isEmpty()
            && n.getInputs().stream().allMatch(HeavyDBSharedExtremaRule::plain);
  }

  private static TableScan scan(RelNode n) {
    if (n instanceof Filter && safe(((Filter) n).getCondition())) {
      n = n.getInput(0);
    }
    return n instanceof TableScan ? (TableScan) n : null;
  }

  private static boolean groupable(TableScan scan, int field) {
    if (SqlTypeUtil.isIntType(scan.getRowType().getFieldList().get(field).getType())) {
      return true;
    }
    // VARCHAR alone does not distinguish dictionary ids from raw strings.
    HeavyDBTable table = scan.getTable().unwrap(HeavyDBTable.class);
    return table != null && table.isDictionaryEncodedString(field);
  }

  private static boolean unique(TableScan table, ImmutableBitSet columns) {
    // Read the current table statistic, not a cached RelOptTable key.
    // HeavyDBTable only exposes non-null keys that are enforced or
    // explicitly trusted for this planning request.
    Table metadata = table.getTable().unwrap(Table.class);
    Statistic statistic = metadata == null ? null : metadata.getStatistic();
    return statistic != null && statistic.isKey(columns);
  }

  private static boolean inner(RelNode n) {
    return n instanceof Join && ((Join) n).getJoinType() == JoinRelType.INNER
            && ((Join) n).getSystemFieldList().isEmpty()
            && !((Join) n).isSemiJoinDone();
  }

  // The flat coordinate system of a left-deep tree is unchanged above
  // each join, so edges need no renumbering until the two trees are compared.
  private static final class Chain {
    final List<RelNode> inputs = new ArrayList<>();
    final List<Integer> starts = new ArrayList<>();
    final Set<ImmutableBitSet> edges = new HashSet<>();

    boolean read(RelNode n) {
      if (inner(n)) {
        Join j = (Join) n;
        if (!read(j.getLeft()) || scan(j.getRight()) == null) {
          return false;
        }
        for (RexNode e : RelOptUtil.conjunctions(j.getCondition())) {
          if (e.getKind() != SqlKind.EQUALS || !(e instanceof RexCall)) {
            return false;
          }
          List<RexNode> operands = ((RexCall) e).getOperands();
          int a = ref(operands.get(0));
          int b = ref(operands.get(1));
          if (a < 0 || b < 0 || a == b || !SqlTypeUtil.isIntType(operands.get(0).getType())
                  || !operands.get(0).getType().equals(operands.get(1).getType())) {
            return false;
          }
          edges.add(ImmutableBitSet.of(a, b));
        }
        starts.add(width(j.getLeft()));
        inputs.add(j.getRight());
        return true;
      }
      starts.add(0);
      inputs.add(n);
      return scan(n) != null;
    }
  }

  private static boolean equality(RexNode e, int a, int b) {
    if (!(e instanceof RexCall) || e.getKind() != SqlKind.EQUALS) {
      return false;
    }
    List<RexNode> operands = ((RexCall) e).getOperands();
    int x = ref(operands.get(0));
    int y = ref(operands.get(1));
    return (x == a && y == b) || (x == b && y == a);
  }

  private static RexNode eq(RelNode left, int a, RelNode right, int b) {
    RexBuilder rex = left.getCluster().getRexBuilder();
    return rex.makeCall(SqlStdOperatorTable.EQUALS,
            rex.makeInputRef(left, a),
            rex.makeInputRef(right.getRowType().getFieldList().get(b).getType(),
                    width(left) + b));
  }

  private static RelNode link(RelNode left, RelNode right, RexNode condition) {
    return LogicalJoin.create(left, right, ImmutableList.of(), condition, ImmutableSet.of(), JoinRelType.INNER);
  }

  public static RelNode apply(RelNode root) {
    if (!(root instanceof Sort) || !(((Sort) root).fetch instanceof RexLiteral)
            || !(root.getInput(0) instanceof Project) || !plain(root)) {
      return root;
    }
    Project out = (Project) root.getInput(0);
    RelNode node = out.getInput();
    Project casts = node instanceof Project ? (Project) node : null;
    if (casts != null) {
      node = casts.getInput();
    }
    if (!inner(node) || !(node.getInput(1) instanceof Aggregate)) {
      return root;
    }
    Join match = (Join) node;
    Aggregate agg = (Aggregate) match.getRight();
    if (agg.getGroupType() != Aggregate.Group.SIMPLE
            || !agg.getGroupSet().equals(ImmutableBitSet.of(0))
            || agg.getAggCallList().size() != 1 || !(agg.getInput() instanceof Project)) {
      return root;
    }
    AggregateCall call = agg.getAggCallList().get(0);
    Project measure = (Project) agg.getInput();
    if ((call.getAggregation() != SqlStdOperatorTable.MIN
                && call.getAggregation() != SqlStdOperatorTable.MAX)
            || call.isDistinct() || call.hasFilter() || call.isApproximate()
            || HeavyDBAggregateCallUtils.hasExtendedOperands(call)
            || !call.collation.getFieldCollations().isEmpty()
            || !call.getArgList().equals(ImmutableList.of(1)) || width(measure) != 2
            || call.getType().getSqlTypeName() != SqlTypeName.DECIMAL
            || measure.getProjects().get(1).getType().getPrecision() > 18) {
      return root;
    }
    int key = ref(measure.getProjects().get(0));
    int value = ref(measure.getProjects().get(1));
    Chain source = new Chain();
    Chain detail = new Chain();
    if (!source.read(measure.getInput()) || !detail.read(match.getLeft())
            || source.inputs.size() < 2 || source.inputs.size() + 1 != detail.inputs.size()
            || !(source.inputs.get(0) instanceof TableScan)
            || !(detail.inputs.get(0) instanceof Filter)
            || key < 0 || value < 0 || key == value
            || Math.max(key, value) >= source.starts.get(1)) {
      return root;
    }
    // Map the aggregate's leaves to identical detail leaves. Reject
    // ambiguous self-joins and extra predicates on either branch.
    int count = source.inputs.size();
    int[] positions = new int[count];
    for (int i = 0; i < count; ++i) {
      for (int j = 1; j <= count; ++j) {
        if (source.inputs.get(i).deepEquals(detail.inputs.get(j))) {
          if (positions[i] != 0) {
            return root;
          }
          positions[i] = j;
        }
      }
      if (positions[i] == 0) {
        return root;
      }
    }
    if (java.util.Arrays.stream(positions).distinct().count() != count) {
      return root;
    }
    int[] parent = new int[count];
    int[] child = new int[count];
    for (int i = 1; i < count; ++i) {
      int lo = source.starts.get(i);
      int prev = source.starts.get(i - 1);
      int hi = lo + width(source.inputs.get(i));
      boolean found = false;
      for (ImmutableBitSet edge : source.edges) {
        int a = edge.nth(0);
        int b = edge.nth(1);
        if (b < lo || b >= hi) {
          continue;
        }
        if (found || a >= lo || a < prev) {
          return root;
        }
        parent[i] = a - prev;
        child[i] = b - lo;
        if (!detail.edges.remove(ImmutableBitSet.of(
                    detail.starts.get(positions[i - 1]) + parent[i],
                    detail.starts.get(positions[i]) + child[i]))
                || !unique(scan(source.inputs.get(i)), ImmutableBitSet.of(child[i]))) {
          return root;
        }
        found = true;
      }
      if (!found) {
        return root;
      }
    }
    int lookup = parent[1];
    if (lookup == key || lookup == value || source.edges.size() != count - 1
            || detail.edges.size() != 1
            || !unique(scan(source.inputs.get(0)), ImmutableBitSet.of(key, lookup))) {
      return root;
    }
    ImmutableBitSet extra = detail.edges.iterator().next();
    int dimKey = extra.nth(0);
    int factStart = detail.starts.get(positions[0]);
    RelNode dim = detail.inputs.get(0);
    if (dimKey >= width(dim) || extra.nth(1) != factStart + key
            || !unique(scan(dim), ImmutableBitSet.of(dimKey))) {
      return root;
    }
    int outerWidth = width(match.getLeft());
    List<RexNode> conditions = RelOptUtil.conjunctions(match.getCondition());
    if (conditions.size() != 2 || conditions.stream().noneMatch(c -> equality(c, dimKey, outerWidth))
            || conditions.stream().noneMatch(c -> equality(c, factStart + value, outerWidth + 1))) {
      return root;
    }
    List<Integer> fields = new ArrayList<>();
    int last = 0;
    for (RexNode expr : out.getProjects()) {
      int index = ref(expr);
      if (index < 0 || index >= outerWidth
              || (casts != null && ref(casts.getProjects().get(index)) != index)) {
        return root;
      }
      if (index < width(dim)) {
        if (index != dimKey && !fields.contains(index)) {
          if (!groupable(scan(dim), index)) {
            return root;
          }
          fields.add(index);
        }
      } else {
        boolean found = false;
        for (int i = 1; i < count; ++i) {
          int offset = index - detail.starts.get(positions[i]);
          if (offset >= 0 && offset < width(source.inputs.get(i))) {
            last = Math.max(last, i);
            found = true;
          }
        }
        if (!found) {
          return root;
        }
      }
    }
    if (last == 0 || fields.size() > 1) {
      return root;
    }
    RexBuilder rex = root.getCluster().getRexBuilder();
    RelNode joined = source.inputs.get(0);
    List<RexNode> filters = new ArrayList<>();
    for (int i = 1; i <= count; ++i) {
      RelNode leaf = i == count ? dim : source.inputs.get(i);
      if (leaf instanceof Filter) {
        filters.add(RexUtil.shift(((Filter) leaf).getCondition(), width(joined)));
      }
      TableScan table = scan(leaf);
      int left = i == count ? key : source.starts.get(i - 1) + parent[i];
      joined = link(joined, table, eq(joined, left, table, i == count ? dimKey : child[i]));
    }
    joined = LogicalFilter.create(joined, RexUtil.composeConjunction(rex, filters));
    List<RexNode> columns = new ArrayList<>();
    for (int column : ImmutableList.of(key, lookup, value)) {
      columns.add(rex.makeInputRef(joined, column));
    }
    for (int column : fields) {
      columns.add(rex.makeInputRef(joined, width(joined) - width(dim) + column));
    }
    RelNode rows = LogicalProject.create(joined, ImmutableList.of(), columns, (List<String>) null);
    // The declared keys make this DISTINCT lossless; both consumers
    // must reference the same instance to avoid repeating the joins.
    RelNode shared = LogicalAggregate.create(
            rows, ImmutableList.of(), ImmutableBitSet.range(columns.size()), null, ImmutableList.of());
    RelNode extreme = agg.copy(agg.getTraitSet(), shared, agg.getGroupSet(),
            agg.getGroupSets(), ImmutableList.of(call.withArgList(ImmutableList.of(2))));
    RelNode result = scan(source.inputs.get(1));
    int[] starts = new int[count];
    for (int i = 2; i <= last; ++i) {
      RelNode next = scan(source.inputs.get(i));
      starts[i] = width(result);
      result = link(result, next, eq(result, starts[i - 1] + parent[i], next, child[i]));
    }
    int offset = width(result);
    result = link(result, shared, eq(result, child[1], shared, 1));
    result = link(result, extreme, rex.makeCall(SqlStdOperatorTable.AND,
            eq(result, offset, extreme, 0), eq(result, offset + 2, extreme, 1)));
    List<RexNode> outputs = new ArrayList<>();
    for (RexNode expr : out.getProjects()) {
      int index = ref(expr);
      if (index < width(dim)) {
        outputs.add(rex.makeInputRef(result,
                offset + (index == dimKey ? 0 : 3 + fields.indexOf(index))));
      } else {
        for (int i = 1; i <= last; ++i) {
          int relative = index - detail.starts.get(positions[i]);
          if (relative >= 0 && relative < width(source.inputs.get(i))) {
            outputs.add(rex.makeInputRef(result, starts[i] + relative));
          }
        }
      }
    }
    RelNode project = out.copy(out.getTraitSet(), result, outputs, out.getRowType());
    return root.copy(root.getTraitSet(), ImmutableList.of(project));
  }
}
