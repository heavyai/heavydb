/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.rel.rules;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertTrue;

import com.google.common.collect.ImmutableList;

import org.apache.calcite.plan.RelOptRule;
import org.apache.calcite.plan.RelOptUtil;
import org.apache.calcite.plan.hep.HepPlanner;
import org.apache.calcite.plan.hep.HepProgramBuilder;
import org.apache.calcite.prepare.HeavyDBPlanner;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.core.Aggregate;
import org.apache.calcite.rel.core.AggregateCall;
import org.apache.calcite.rel.core.Join;
import org.apache.calcite.rel.core.JoinRelType;
import org.apache.calcite.rel.core.Project;
import org.apache.calcite.rel.logical.LogicalAggregate;
import org.apache.calcite.rel.type.RelDataType;
import org.apache.calcite.rel.type.RelDataTypeFactory;
import org.apache.calcite.schema.Statistic;
import org.apache.calcite.schema.Statistics;
import org.apache.calcite.schema.impl.AbstractTable;
import org.apache.calcite.sql.fun.SqlStdOperatorTable;
import org.apache.calcite.sql.type.SqlTypeName;
import org.apache.calcite.tools.FrameworkConfig;
import org.apache.calcite.tools.Frameworks;
import org.apache.calcite.tools.RelBuilder;
import org.apache.calcite.util.ImmutableBitSet;
import org.junit.Test;

public class HeavyDBScalarExtremaJoinToTopNRuleTest {
  @Test
  public void rewritesInnerJoinAgainstScalarMaxToDescendingTopN() {
    final RelNode optimized = optimize(joinAgainstScalarExtrema(true, JoinRelType.INNER),
            HeavyDBScalarExtremaJoinToTopNRule.INSTANCE);
    final String plan = RelOptUtil.toString(optimized);

    assertFalse(plan, plan.contains("MAX("));
    assertTrue(plan,
            plan.contains("LogicalSort(sort0=[$0], dir0=[DESC-nulls-last], fetch=[1])"));
    assertTrue(plan, plan.contains("LogicalJoin(condition=[=($1, $2)]"));
  }

  @Test
  public void rewritesInnerJoinAgainstScalarMinToAscendingTopN() {
    final RelNode optimized = optimize(joinAgainstScalarExtrema(false, JoinRelType.INNER),
            HeavyDBScalarExtremaJoinToTopNRule.INSTANCE);
    final String plan = RelOptUtil.toString(optimized);

    assertFalse(plan, plan.contains("MIN("));
    assertTrue(plan, plan.contains("LogicalSort(sort0=[$0], dir0=[ASC], fetch=[1])"));
  }

  @Test
  public void rewritesExactDecimalExtrema() {
    final RelNode optimized = optimize(
            joinAgainstScalarExtrema(
                    false, JoinRelType.INNER, false, SqlTypeName.DECIMAL),
            HeavyDBScalarExtremaJoinToTopNRule.INSTANCE);
    final String plan = RelOptUtil.toString(optimized);

    assertFalse(plan, plan.contains("MIN("));
    assertTrue(plan, plan.contains("LogicalSort(sort0=[$0], dir0=[ASC], fetch=[1])"));
  }

  @Test
  public void doesNotRewriteOuterJoin() {
    final RelNode optimized = optimize(joinAgainstScalarExtrema(true, JoinRelType.LEFT),
            HeavyDBScalarExtremaJoinToTopNRule.INSTANCE);
    final String plan = RelOptUtil.toString(optimized);

    assertTrue(plan, plan.contains("MAX("));
    assertFalse(plan, plan.contains("fetch=[1]"));
  }

  @Test
  public void doesNotRewriteApproximateExtrema() {
    final RelNode optimized = optimize(
            joinAgainstScalarExtrema(true, JoinRelType.INNER, true),
            HeavyDBScalarExtremaJoinToTopNRule.INSTANCE);
    final String plan = RelOptUtil.toString(optimized);

    assertTrue(plan, plan.contains("MAX("));
    assertFalse(plan, plan.contains("fetch=[1]"));
  }

  @Test
  public void doesNotRewriteFloatingPointExtrema() {
    final RelNode optimized = optimize(
            joinAgainstScalarExtrema(
                    true, JoinRelType.INNER, false, SqlTypeName.DOUBLE),
            HeavyDBScalarExtremaJoinToTopNRule.INSTANCE);
    final String plan = RelOptUtil.toString(optimized);

    assertTrue(plan, plan.contains("MAX("));
    assertFalse(plan, plan.contains("fetch=[1]"));
  }

  @Test
  public void doesNotRewriteVariableLengthExtrema() {
    final RelNode optimized = optimize(
            joinAgainstScalarExtrema(
                    false, JoinRelType.INNER, false, SqlTypeName.VARCHAR),
            HeavyDBScalarExtremaJoinToTopNRule.INSTANCE);
    final String plan = RelOptUtil.toString(optimized);

    assertTrue(plan, plan.contains("MIN("));
    assertFalse(plan, plan.contains("fetch=[1]"));
  }

  @Test
  public void sharesTheGroupedResultWithScalarExtrema() {
    for (boolean max : new boolean[] {true, false}) {
      for (boolean keyset : new boolean[] {true, false}) {
        final Join join = planGroupedExtrema(max, keyset, true, 0, 3);
        final RelNode detail = join.getLeft().getInput(1);
        final String plan = RelOptUtil.toString(join);
        assertTrue(plan, detail instanceof Aggregate);
        assertTrue(plan, join.getRight() instanceof Aggregate);
        assertSame(plan, detail, join.getRight().getInput(0));
        assertTrue(plan, plan.contains(max ? "MAX($1)" : "MIN($1)"));
        assertFalse(plan, plan.contains("LogicalSort"));
      }
    }
  }

  @Test
  public void keepsDistinctGroupsAndNonUniqueLookupsSeparate() {
    for (RelNode plan : new RelNode[] {planGroupedExtrema(true, false, true, 1, 3),
                 planGroupedExtrema(true, false, true, 0, 4),
                 planGroupedExtrema(true, true, false, 0, 3)}) {
      final String text = RelOptUtil.toString(plan);
      assertTrue(text, text.contains("fetch=[1]"));
    }
  }

  private static Join planGroupedExtrema(
          boolean max, boolean keyset, boolean unique, int cutoff, int factor) {
    final FrameworkConfig config =
            Frameworks.newConfigBuilder()
                    .defaultSchema(Frameworks.createRootSchema(true))
                    .build();
    config.getDefaultSchema().add("dim",
            new TestTable(1000,
                    unique ? ImmutableList.of(ImmutableBitSet.of(0)) : ImmutableList.of(),
                    SqlTypeName.INTEGER,
                    "k",
                    "label"));
    config.getDefaultSchema().add("fact", new AbstractTable() {
      @Override
      public RelDataType getRowType(RelDataTypeFactory factory) {
        return factory.builder()
                .add("k", SqlTypeName.INTEGER)
                .add("v", SqlTypeName.DECIMAL, 15, 2)
                .build();
      }
    });
    final RelBuilder b = RelBuilder.create(config);
    final RelNode dim = b.scan("dim").build();
    final RelNode detail = grouped(b, keyset, 0, 3);
    final RelNode sums = grouped(b, false, cutoff, factor);
    final RelNode values = b.push(sums).project(b.field(1)).build();
    final AggregateCall extremum =
            AggregateCall.create(max ? SqlStdOperatorTable.MAX : SqlStdOperatorTable.MIN,
                    false,
                    ImmutableList.of(0),
                    0,
                    values,
                    null,
                    "extreme");
    final Aggregate scalar = LogicalAggregate.create(values,
            ImmutableList.of(),
            ImmutableBitSet.of(),
            null,
            ImmutableList.of(extremum));
    b.push(dim).push(detail).join(
            JoinRelType.INNER, b.equals(b.field(2, 0, 0), b.field(2, 1, 0)));
    b.push(scalar).join(JoinRelType.INNER, b.equals(b.field(2, 0, 3), b.field(2, 1, 0)));
    if (keyset) {
      // An injected keyset is already in its final join order.
      final HepProgramBuilder program = new HepProgramBuilder();
      program.addRuleInstance(HeavyDBScalarExtremaJoinToTopNRule.INSTANCE);
      final HepPlanner planner = HeavyDBPlanner.getHepPlanner(program.build(), true);
      planner.setRoot(b.build());
      return (Join) planner.findBestExp();
    }
    // Also check that sharing survives the full optimization pipeline.
    try (HeavyDBPlanner planner = new HeavyDBPlanner(config)) {
      RelNode result = planner.optimizeRATree(b.build(), false, false, true, true, true);
      while (result instanceof Project) {
        result = result.getInput(0);
      }
      return (Join) result;
    }
  }

  private static RelNode grouped(RelBuilder b, boolean keyset, int cutoff, int factor) {
    b.scan("fact").filter(b.greaterThan(b.field(1), b.literal(cutoff)));
    if (keyset) {
      b.scan("dim").project(b.field(0));
      b.join(JoinRelType.INNER, b.equals(b.field(2, 0, 0), b.field(2, 1, 0)));
    }
    b.project(b.field(0),
            b.call(SqlStdOperatorTable.MULTIPLY, b.field(1), b.literal(factor)));
    return b.aggregate(b.groupKey(0), b.sum(false, "total", b.field(1))).build();
  }

  private static RelNode joinAgainstScalarExtrema(boolean max, JoinRelType joinType) {
    return joinAgainstScalarExtrema(max, joinType, false);
  }

  private static RelNode joinAgainstScalarExtrema(
          boolean max, JoinRelType joinType, boolean approximate) {
    return joinAgainstScalarExtrema(
            max, joinType, approximate, SqlTypeName.INTEGER);
  }

  private static RelNode joinAgainstScalarExtrema(boolean max,
          JoinRelType joinType,
          boolean approximate,
          SqlTypeName valueType) {
    final RelBuilder relBuilder = relBuilder(valueType);
    relBuilder.scan("payload");

    relBuilder.scan("values");
    RelBuilder.AggCall extrema =
            (max ? relBuilder.max(relBuilder.field("v"))
                 : relBuilder.min(relBuilder.field("v")))
                    .as("extreme");
    if (approximate) {
      extrema = extrema.approximate(true);
    }
    relBuilder.aggregate(relBuilder.groupKey(), extrema);

    relBuilder.join(joinType,
            relBuilder.equals(relBuilder.field(2, 0, "payload_value"),
                    relBuilder.field(2, 1, "extreme")));
    return relBuilder.build();
  }

  private static RelNode optimize(RelNode rel, RelOptRule... rules) {
    final HepProgramBuilder programBuilder = new HepProgramBuilder();
    for (RelOptRule rule : rules) {
      programBuilder.addRuleInstance(rule);
    }
    final HepPlanner planner = new HepPlanner(programBuilder.build());
    planner.setRoot(rel);
    return planner.findBestExp();
  }

  private static RelBuilder relBuilder() {
    return relBuilder(SqlTypeName.INTEGER);
  }

  private static RelBuilder relBuilder(SqlTypeName valueType) {
    final FrameworkConfig config =
            Frameworks.newConfigBuilder()
                    .defaultSchema(Frameworks.createRootSchema(true))
                    .build();
    config.getDefaultSchema().add("payload",
            new TestTable(10_000_000.0,
                    ImmutableList.of(ImmutableBitSet.of(0)),
                    valueType,
                    "payload_key",
                    "payload_value"));
    config.getDefaultSchema().add("values",
            new TestTable(10_000_000.0, ImmutableList.of(), valueType, "v"));
    return RelBuilder.create(config);
  }

  private static class TestTable extends AbstractTable {
    private final double rowCount;
    private final ImmutableList<ImmutableBitSet> keys;
    private final SqlTypeName valueType;
    private final ImmutableList<String> fieldNames;

    TestTable(double rowCount,
            ImmutableList<ImmutableBitSet> keys,
            SqlTypeName valueType,
            String... fieldNames) {
      this.rowCount = rowCount;
      this.keys = keys;
      this.valueType = valueType;
      this.fieldNames = ImmutableList.copyOf(fieldNames);
    }

    @Override
    public RelDataType getRowType(RelDataTypeFactory typeFactory) {
      final RelDataTypeFactory.FieldInfoBuilder builder = typeFactory.builder();
      for (String fieldName : fieldNames) {
        builder.add(fieldName, valueType);
      }
      return builder.build();
    }

    @Override
    public Statistic getStatistic() {
      return Statistics.of(rowCount, keys);
    }
  }
}
