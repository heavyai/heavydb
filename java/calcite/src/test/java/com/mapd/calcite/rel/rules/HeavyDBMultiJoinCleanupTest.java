/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.rel.rules;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import com.google.common.collect.ImmutableList;
import com.mapd.parser.hint.HeavyDBHintStrategyTable;
import org.apache.calcite.plan.RelOptUtil;
import org.apache.calcite.prepare.HeavyDBPlanner;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.core.JoinRelType;
import org.apache.calcite.rel.hint.RelHint;
import org.apache.calcite.rel.hint.Hintable;
import org.apache.calcite.rel.stream.LogicalDelta;
import org.apache.calcite.sql2rel.SqlToRelConverter;
import org.apache.calcite.rel.logical.LogicalProject;
import org.apache.calcite.rel.type.RelDataType;
import org.apache.calcite.rel.type.RelDataTypeFactory;
import org.apache.calcite.schema.impl.AbstractTable;
import org.apache.calcite.sql.type.SqlTypeName;
import org.apache.calcite.tools.FrameworkConfig;
import org.apache.calcite.tools.Frameworks;
import org.apache.calcite.tools.RelBuilder;
import org.junit.Test;

public class HeavyDBMultiJoinCleanupTest {
  @Test
  public void hintingAChildRetainsItsNonHintableAncestors() {
    final RelNode scan = RelBuilder.create(config()).scan("a").build();
    final RelNode root = LogicalDelta.create(LogicalDelta.create(scan));
    final RelHint hint = RelHint.builder("keep_result").build();
    final RelNode result = SqlToRelConverter.attachHintsToFirstHintable(root, ImmutableList.of(hint));
    assertTrue(result instanceof LogicalDelta);
    assertTrue(result.getInput(0) instanceof LogicalDelta);
    assertEquals(ImmutableList.of(hint), ((Hintable) result.getInput(0).getInput(0)).getHints());
    assertTrue(((Hintable) scan).getHints().isEmpty());
  }

  @Test
  public void mergesOnlyProjectsWithoutQueryBlockHints() {
    final FrameworkConfig config = config();
    final RelBuilder b = RelBuilder.create(config);
    final RelNode scan = b.scan("a").build();
    scan.getCluster().setHintStrategies(HeavyDBHintStrategyTable.HINT_STRATEGY_TABLE);
    final RelHint hint = RelHint.builder("bbox_intersect_no_cache").build();
    for (int hinted = -1; hinted <= 1; ++hinted) {
      final LogicalProject inner = LogicalProject.create(scan,
              hinted == 0 ? ImmutableList.of(hint) : ImmutableList.of(),
              ImmutableList.of(scan.getCluster().getRexBuilder().makeInputRef(scan, 1)),
              ImmutableList.of("inner_value"));
      final LogicalProject outer = LogicalProject.create(inner,
              hinted == 1 ? ImmutableList.of(hint) : ImmutableList.of(),
              ImmutableList.of(b.call(org.apache.calcite.sql.fun.SqlStdOperatorTable.PLUS,
                      inner.getCluster().getRexBuilder().makeInputRef(inner, 0),
                      b.literal(1))),
              ImmutableList.of("outer_value"));
      final RelNode result = new HeavyDBPlanner(config).optimizeRATree(
              outer, true, false, true, true, true);
      assertTrue(result instanceof LogicalProject);
      if (hinted < 0) {
        assertFalse(result.getInput(0) instanceof LogicalProject);
      } else {
        assertTrue(result.getInput(0) instanceof LogicalProject);
        assertEquals(outer.getHints(), ((LogicalProject) result).getHints());
        assertEquals(inner.getHints(), ((LogicalProject) result.getInput(0)).getHints());
      }
    }
  }

  @Test
  public void prunesUnusedScalarAggregateBelowDistinct() {
    for (boolean scalarFirst : new boolean[] {false, true}) {
      final FrameworkConfig config = config();
      final RelBuilder builder = RelBuilder.create(config);
      if (!scalarFirst) {
        builder.scan("a");
      }
      builder.scan("b");
      builder.filter(builder.greaterThan(builder.field("id"), builder.literal(0)));
      builder.aggregate(builder.groupKey(), builder.countStar("cnt"));
      if (scalarFirst) {
        builder.scan("a");
      }
      builder.join(JoinRelType.INNER, builder.literal(true));
      final int offset = scalarFirst ? 1 : 0;
      builder.project(builder.field(offset), builder.field(offset + 1));
      builder.aggregate(builder.groupKey(0, 1));

      final RelNode input = builder.build();
      final String disabledPlan = RelOptUtil.toString(
              new HeavyDBPlanner(config).optimizeRATree(input, true, false, false, true, true));
      assertTrue(disabledPlan, disabledPlan.contains("table=[[b]]"));
      final String plan = optimize(config, input);
      assertFalse(plan, plan.contains("LogicalJoin("));
      assertFalse(plan, plan.contains("table=[[b]]"));
      assertTrue(plan, plan.contains("table=[[a]]"));
      assertTrue(plan, plan.contains("LogicalAggregate(group=[{0, 1}])"));
    }
  }

  @Test
  public void prunesNestedUnusedScalarAggregatesBelowDistinct() {
    final FrameworkConfig config = config();
    final RelBuilder builder = RelBuilder.create(config);
    builder.scan("a");
    for (String table : new String[] {"b", "c"}) {
      builder.scan(table);
      builder.aggregate(builder.groupKey(), builder.countStar("cnt"));
      builder.join(JoinRelType.INNER, builder.literal(true));
    }
    builder.project(builder.field(0), builder.field(1));
    builder.aggregate(builder.groupKey(0, 1));

    final String plan = optimize(config, builder.build());
    assertFalse(plan, plan.contains("LogicalJoin("));
    assertFalse(plan, plan.contains("table=[[b]]"));
    assertFalse(plan, plan.contains("table=[[c]]"));
    assertTrue(plan, plan.contains("table=[[a]]"));
  }

  @Test
  public void retainsPossiblyEmptyCartesianInputsBelowDistinct() {
    for (String unusedShape : new String[] {"scan", "grouped", "having"}) {
      final FrameworkConfig config = config();
      final RelBuilder builder = RelBuilder.create(config);
      builder.scan("a");
      builder.scan("b");
      if (unusedShape.equals("grouped")) {
        builder.aggregate(builder.groupKey("id"), builder.countStar("cnt"));
      } else if (unusedShape.equals("having")) {
        builder.aggregate(builder.groupKey(), builder.countStar("cnt"));
        builder.filter(builder.greaterThan(builder.field("cnt"), builder.literal(0)));
      }
      builder.join(JoinRelType.INNER, builder.literal(true));
      builder.project(builder.field(0));
      builder.aggregate(builder.groupKey(0));

      final String plan = optimize(config, builder.build());
      assertTrue(plan, plan.contains("table=[[b]]"));
      assertTrue(plan, plan.contains("LogicalJoin("));
    }
  }

  @Test
  public void retainsUsedScalarAggregateBelowDistinct() {
    final FrameworkConfig config = config();
    final RelBuilder builder = RelBuilder.create(config);
    builder.scan("a");
    builder.scan("b");
    builder.aggregate(builder.groupKey(), builder.countStar("cnt"));
    builder.join(JoinRelType.INNER, builder.literal(true));
    builder.project(builder.field(0), builder.field(2));
    builder.aggregate(builder.groupKey(0, 1));

    final String plan = optimize(config, builder.build());
    assertTrue(plan, plan.contains("table=[[b]]"));
    assertTrue(plan, plan.contains("COUNT()"));
    assertTrue(plan, plan.contains("LogicalJoin("));
  }

  @Test
  public void retainsMultiplicityForValueAggregates() {
    final FrameworkConfig config = config();
    final RelBuilder builder = RelBuilder.create(config);
    builder.scan("a");
    builder.values(new String[] {"unused"}, 1, 2);
    builder.join(JoinRelType.INNER, builder.literal(true));
    builder.project(builder.field(0), builder.field(1));
    builder.aggregate(builder.groupKey(0), builder.sum(false, "total", builder.field(1)));

    final String plan = optimize(config, builder.build());
    assertTrue(plan, plan.contains("LogicalJoin("));
    assertTrue(plan, plan.contains("SUM("));
    assertTrue(plan, plan.contains("LogicalValues"));
  }

  @Test
  public void lowersCrossJoinWithScalarAggregate() {
    final FrameworkConfig config = config();
    final RelBuilder builder = RelBuilder.create(config);
    builder.scan("a");
    builder.filter(builder.greaterThan(builder.field("id"), builder.literal(0)));
    builder.scan("b");
    builder.filter(builder.greaterThan(builder.field("id"), builder.literal(0)));
    builder.aggregate(builder.groupKey(), builder.countStar("cnt"));
    builder.join(JoinRelType.INNER, builder.literal(true));
    builder.project(builder.field(0), builder.field(2));

    final String plan = optimize(config, builder.build());
    assertTrue(plan, plan.contains("LogicalJoin(condition=[true]"));
    assertTrue(plan, plan.contains("COUNT()"));
  }

  @Test
  public void lowersDisconnectedJoinGraph() {
    final FrameworkConfig config = config();
    final RelBuilder builder = RelBuilder.create(config);
    builder.scan("a");
    builder.scan("b");
    builder.join(JoinRelType.INNER, builder.literal(true));
    builder.scan("c");
    builder.join(JoinRelType.INNER,
            builder.equals(builder.field(2, 0, 0), builder.field(2, 1, 0)));

    final String plan = optimize(config, builder.build());
    assertTrue(plan, plan.contains("LogicalJoin(condition=[true]"));
    assertTrue(plan, plan.contains("=("));
  }

  @Test
  public void retainsConnectedJoinOptimization() {
    final FrameworkConfig config = config();
    final RelBuilder builder = RelBuilder.create(config);
    builder.scan("a");
    builder.scan("b");
    builder.join(JoinRelType.INNER,
            builder.equals(builder.field(2, 0, 0), builder.field(2, 1, 0)));
    builder.scan("c");
    builder.join(JoinRelType.INNER,
            builder.equals(builder.field(2, 0, 0), builder.field(2, 1, 0)));

    final String plan = optimize(config, builder.build());
    assertFalse(plan, plan.contains("condition=[true]"));
  }

  private static String optimize(FrameworkConfig config, RelNode input) {
    String plan = "";
    for (boolean enabled : new boolean[] {false, true}) {
      final RelNode optimized =
              new HeavyDBPlanner(config).optimizeRATree(input, true, false, enabled, true, true);
      plan = RelOptUtil.toString(optimized);
      assertFalse(plan, plan.contains("MultiJoin"));
      assertEquals(input.getRowType(), optimized.getRowType());
    }
    return plan;
  }

  private static FrameworkConfig config() {
    final FrameworkConfig config =
            Frameworks.newConfigBuilder()
                    .defaultSchema(Frameworks.createRootSchema(true))
                    .build();
    for (String name : new String[] {"a", "b", "c"}) {
      config.getDefaultSchema().add(name, new AbstractTable() {
        @Override
        public RelDataType getRowType(RelDataTypeFactory typeFactory) {
          return typeFactory.builder()
                  .add("id", SqlTypeName.INTEGER)
                  .add("payload", SqlTypeName.INTEGER)
                  .build();
        }
      });
    }
    return config;
  }
}
