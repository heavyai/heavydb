/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.rel.rules;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.apache.calcite.plan.RelOptUtil;
import org.apache.calcite.prepare.HeavyDBPlanner;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.core.Filter;
import org.apache.calcite.rel.core.Join;
import org.apache.calcite.rel.core.JoinRelType;
import org.apache.calcite.rel.core.Project;
import org.apache.calcite.rel.rules.MultiJoin;
import org.apache.calcite.rel.type.RelDataType;
import org.apache.calcite.rel.type.RelDataTypeFactory;
import org.apache.calcite.schema.impl.AbstractTable;
import org.apache.calcite.sql.type.SqlTypeName;
import org.apache.calcite.tools.FrameworkConfig;
import org.apache.calcite.tools.Frameworks;
import org.apache.calcite.tools.RelBuilder;
import org.junit.Test;

public class HeavyDBJoinShapeContractTest {
  private final FrameworkConfig config = Frameworks.newConfigBuilder()
          .defaultSchema(Frameworks.createRootSchema(true)).build();
  private final RelBuilder b;

  public HeavyDBJoinShapeContractTest() {
    for (String name : new String[] {"a", "b", "c", "d"}) {
      config.getDefaultSchema().add(name, new AbstractTable() {
        @Override
        public RelDataType getRowType(RelDataTypeFactory f) {
          return f.builder().add("k", SqlTypeName.INTEGER).nullable(true)
                  .add("v", SqlTypeName.INTEGER).nullable(true).build();
        }
      });
    }
    b = RelBuilder.create(config);
  }

  private RelNode optimize(RelNode input) {
    RelNode result = new HeavyDBPlanner(config).optimizeRATree(
            input, true, false, true, true, true);
    assertEquals(input.getRowType(), result.getRowType());
    return result;
  }

  private int checkLeftDeep(RelNode node) {
    assertFalse(node instanceof MultiJoin);
    int joins = node instanceof Join ? 1 : 0;
    if (node instanceof Join) {
      assertFalse(RelOptUtil.toString(node), ((Join) node).getRight() instanceof Join);
    }
    for (RelNode input : node.getInputs()) {
      joins += checkLeftDeep(input);
    }
    return joins;
  }

  @Test
  public void lowersDisconnectedGraphsWithoutRightDeepJoins() {
    for (boolean withEdge : new boolean[] {false, true}) {
      b.scan("a").scan("b").join(JoinRelType.INNER, b.literal(true)).scan("c");
      b.join(JoinRelType.INNER, withEdge ?
              b.equals(b.field(2, 0, 2), b.field(2, 1, 0)) : b.literal(true));
      b.scan("d").join(JoinRelType.INNER, b.literal(true));
      b.aggregate(b.groupKey(), b.countStar("n"));
      assertEquals(3, checkLeftDeep(optimize(b.build())));
    }
  }

  @Test
  public void leavesUserJoinOrderAloneWhenDisabled() {
    b.scan("a").scan("b").scan("c");
    b.join(JoinRelType.INNER, b.equals(b.field(2, 0, 0), b.field(2, 1, 0)));
    b.join(JoinRelType.INNER, b.equals(b.field(2, 0, 0), b.field(2, 1, 0)));
    RelNode input = b.build();
    RelNode off = new HeavyDBPlanner(config).optimizeRATree(
            input, true, false, false, true, true);
    assertEquals(RelOptUtil.toString(input), RelOptUtil.toString(off));
    assertEquals(2, checkLeftDeep(optimize(input)));
  }

  @Test
  public void siblingOrNullTolerantFilterDoesNotReduceNestedFullJoin() {
    for (boolean siblingOnly : new boolean[] {false, true}) {
      b.scan("a").scan("b").scan("c");
      b.join(JoinRelType.FULL, b.equals(b.field(2, 0, 0), b.field(2, 1, 0)));
      b.join(JoinRelType.INNER, b.equals(b.field(2, 0, 0), b.field(2, 1, 0)));
      // The FULL join occupies [2,6); $0 is in its sibling.
      b.filter(siblingOnly ? b.isNotNull(b.field(0)) :
              b.or(b.isNotNull(b.field(2)), b.isNotNull(b.field(4))));
      RelNode input = b.build();
      RelNode off = new HeavyDBPlanner(config).optimizeRATree(
              input, true, false, false, true, true);
      String plan = RelOptUtil.toString(off);
      assertTrue(plan, plan.contains("joinType=[full]"));
    }
  }

  @Test
  public void exposesScalarKeyAndProjectedCrossJoinOnlyWhenEnabled() {
    for (boolean reversed : new boolean[] {false, true}) {
      b.scan("a").scan("b").join(JoinRelType.INNER, b.literal(true));
      b.project(b.fields(), b.peek().getRowType().getFieldNames(), true);
      b.scan("c").aggregate(b.groupKey(), b.max("extreme", b.field("v")));
      b.join(JoinRelType.LEFT, b.literal(true));
      b.filter(b.equals(b.field(0), b.field(2)),
              b.equals(b.field(reversed ? 4 : 3), b.field(reversed ? 3 : 4)));
      RelNode input = b.build();
      RelNode off = new HeavyDBPlanner(config).optimizeRATree(
              input, true, false, false, true, true);
      assertEquals(RelOptUtil.toString(input), RelOptUtil.toString(off));
      RelNode result = optimize(input);
      String plan = RelOptUtil.toString(result);
      assertEquals(2, checkLeftDeep(result));
      assertFalse(plan, plan.contains("joinType=[left]"));
      assertFalse(plan, plan.contains("LogicalJoin(condition=[true]"));
    }
  }

  @Test
  public void leavesNullAcceptingScalarFilterAboveLeftJoin() {
    b.scan("a").scan("b").aggregate(b.groupKey(), b.max("extreme", b.field("v")));
    b.join(JoinRelType.LEFT, b.literal(true));
    b.filter(b.or(b.isNull(b.field(2)), b.equals(b.field(1), b.field(2))));
    String plan = RelOptUtil.toString(optimize(b.build()));
    assertTrue(plan, plan.contains("joinType=[left]"));
    assertTrue(plan, plan.contains("condition=[true]"));
  }

  @Test
  public void keepsVisibleProjectionAboveScalarCrossProduct() {
    b.scan("a").aggregate(b.groupKey(), b.sum(false, "s", b.field("v")));
    b.scan("b").aggregate(b.groupKey(), b.max("m", b.field("v")));
    b.join(JoinRelType.INNER, b.literal(true));
    b.project(b.fields(), b.peek().getRowType().getFieldNames(), true);
    RelNode result = optimize(b.build());
    assertTrue(RelOptUtil.toString(result), result instanceof Project);
    assertEquals(1, checkLeftDeep(result));
  }

  @Test
  public void leavesPreservedWhereAndBuildOnPredicatesAtTheJoin() {
    b.scan("a").scan("b");
    b.join(JoinRelType.LEFT, b.equals(b.field(2, 0, 0), b.field(2, 1, 0)),
            b.greaterThan(b.field(2, 1, 1), b.literal(5)));
    b.filter(b.greaterThan(b.field(1), b.literal(10)));
    RelNode result = optimize(b.build());
    String plan = RelOptUtil.toString(result);
    assertTrue(plan, result instanceof Filter);
    assertTrue(plan, result.getInput(0) instanceof Join);
    Join join = (Join) result.getInput(0);
    assertEquals(plan, JoinRelType.LEFT, join.getJoinType());
    assertFalse(plan, join.getLeft() instanceof Filter || join.getRight() instanceof Filter);
    assertTrue(plan, join.getCondition().toString().contains(">"));
  }
}
