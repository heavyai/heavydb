/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.rel.rules;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotSame;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertTrue;

import org.apache.calcite.DataContext;
import org.apache.calcite.linq4j.Enumerable;
import org.apache.calcite.linq4j.Linq4j;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.core.Aggregate;
import org.apache.calcite.rel.core.Filter;
import org.apache.calcite.rel.core.Join;
import org.apache.calcite.rel.core.JoinRelType;
import org.apache.calcite.rel.type.RelDataType;
import org.apache.calcite.rel.type.RelDataTypeFactory;
import org.apache.calcite.rex.RexBuilder;
import org.apache.calcite.rex.RexCall;
import org.apache.calcite.rex.RexNode;
import org.apache.calcite.rex.RexUtil;
import org.apache.calcite.schema.ScannableTable;
import org.apache.calcite.schema.SchemaPlus;
import org.apache.calcite.schema.impl.AbstractTable;
import org.apache.calcite.sql.fun.SqlStdOperatorTable;
import org.apache.calcite.sql.type.SqlTypeName;
import org.apache.calcite.tools.Frameworks;
import org.apache.calcite.tools.RelBuilder;
import org.apache.calcite.tools.RelRunners;
import org.apache.calcite.util.ImmutableBitSet;
import org.junit.Test;

import java.math.BigDecimal;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

public class HeavyDBSharedKeysetRuleTest {
  private static RelNode candidates(RelBuilder b, boolean payload, int match, boolean swap) {
    b.scan("pairs");
    b.scan("eligible");
    b.filter(b.equals(b.field(1), b.literal(match)));
    b.join(JoinRelType.INNER, b.equals(b.field(2, 0, 1), b.field(2, 1, 0)));
    if (payload) {
      b.project(b.field(0), b.field(1), b.field(2));
    } else {
      b.project(b.field(swap ? 1 : 0), b.field(swap ? 0 : 1));
    }
    return b.distinct().build();
  }

  private enum Shape {
    SIMPLE, DECIMAL, DIFFERENT_FILTER, REORDERED_KEYS, RETURN_PAYLOAD, NARROW,
    REVERSE, ALL_ROWS, WRONG_PAIR, DISTINCT_SUM, EXTRA_FILTER, PAYLOAD_LIMIT,
    BOUNDARY, IMPLICIT_OVERFLOW, CAST_OVERFLOW, WIDE_PAYLOAD
  }

  private static class Fixture extends AbstractTable implements ScannableTable {
    private final String name;
    private final Shape shape;

    Fixture(String name, Shape shape) {
      this.name = name;
      this.shape = shape;
    }

    @Override
    public RelDataType getRowType(RelDataTypeFactory types) {
      RelDataType value = types.createSqlType(SqlTypeName.INTEGER);
      if (name.equals("facts") && shape == Shape.DECIMAL) {
        value = types.createSqlType(SqlTypeName.DECIMAL, 15, 2);
      } else if (name.equals("pairs") && shape == Shape.WIDE_PAYLOAD) {
        value = types.createSqlType(SqlTypeName.BIGINT);
      }
      return types.builder().add("k", SqlTypeName.INTEGER).nullable(true)
              .add("s", SqlTypeName.INTEGER).nullable(true).add("v", value).nullable(true).build();
    }

    @Override
    public Enumerable<Object[]> scan(DataContext context) {
      if (name.equals("eligible")) {
        return Linq4j.asEnumerable(new Object[][] {{10, 1, 0}, {11, 1, 0}, {12, 1, 0}});
      }
      if (name.equals("pairs")) {
        return Linq4j.asEnumerable(new Object[][] {{1, 10, 2}, {1, 10, 4}, {1, 10, 4},
                {1, 10, null}, {2, 11, null}, {3, 11, 8}, {4, 11, 1}, {5, 12, -2},
                {6, 12, Integer.MIN_VALUE}, {6, 12, Integer.MAX_VALUE}, {null, 11, 1},
                {8, 11, 5}});
      }
      return Linq4j.asEnumerable(new Object[][] {{1, 10, 3}, {1, 10, 3}, {2, 11, 0},
              {3, 11, null}, {4, 11, 2}, {5, 12, -6}, {6, 12, 1}, {7, 11, 0}, {null, 11, 0}});
    }
  }

  private static RelBuilder builder(Shape shape) {
    SchemaPlus schema = Frameworks.createRootSchema(true);
    for (String name : new String[] {"pairs", "eligible", "facts"}) {
      schema.add(name, new Fixture(name, shape));
    }
    return RelBuilder.create(Frameworks.newConfigBuilder().defaultSchema(schema).build());
  }

  private static RelNode plan(Shape shape) {
    return plan(builder(shape), shape);
  }

  private static RelNode plan(RelBuilder b, Shape shape) {
    RelNode payload = candidates(b, true, 1, false);
    RelNode keys = candidates(b, false, shape == Shape.DIFFERENT_FILTER ? 2 : 1,
            shape == Shape.REORDERED_KEYS);
    b.scan("facts").push(keys);
    b.join(JoinRelType.INNER, b.and(b.equals(b.field(2, 0, 0), b.field(2, 1, 0)),
            b.equals(b.field(2, 0, 1), b.field(2, 1, 1))));
    b.project(b.field(0), b.field(1), b.field(2));
    b.aggregate(b.groupKey(0, 1), b.sum(b.field(2)).distinct(shape == Shape.DISTINCT_SUM));
    RelNode values = b.build();
    b.push(payload).push(values);
    return b.join(JoinRelType.INNER, b.and(b.equals(b.field(2, 0, 0), b.field(2, 1, 0)),
            b.equals(b.field(2, 0, 1), b.field(2, 1, shape == Shape.WRONG_PAIR ? 0 : 1)))).build();
  }

  @Test
  public void sharePayloadButKeepOneRowPerKey() {
    RelNode before = plan(Shape.SIMPLE);
    RelNode after = before.accept(new HeavyDBSharedKeysetRule());
    assertNotSame(before, after);
    Aggregate keys = (Aggregate) after.getInput(1).getInput(0).getInput(0).getInput(1);
    assertEquals(ImmutableBitSet.of(0, 1), keys.getGroupSet());
    assertSame(after.getInput(0), keys.getInput());
    assertEquals(before.getRowType(), after.getRowType());
  }

  @Test
  public void differentFiltersAndReorderedKeysStaySeparate() {
    RelNode filters = plan(Shape.DIFFERENT_FILTER);
    RelNode order = plan(Shape.REORDERED_KEYS);
    assertSame(filters, filters.accept(new HeavyDBSharedKeysetRule()));
    assertSame(order, order.accept(new HeavyDBSharedKeysetRule()));
  }

  private static RelNode membership(Shape shape) {
    RelBuilder b = builder(shape);
    Join join = (Join) plan(b, shape);
    RexBuilder rex = join.getCluster().getRexBuilder();
    int scale = shape == Shape.DECIMAL ? 3
            : (shape == Shape.BOUNDARY || shape == Shape.CAST_OVERFLOW ? 9 : 1);
    RelDataType type = b.getTypeFactory().createSqlType(
            SqlTypeName.DECIMAL, shape == Shape.NARROW ? 6 : 19, scale);
    RexNode value = rex.makeInputRef(join, 2);
    if (shape != Shape.IMPLICIT_OVERFLOW && shape != Shape.WIDE_PAYLOAD) {
      value = rex.makeCast(type, value, true);
    }
    RexNode limit = b.call(SqlStdOperatorTable.MULTIPLY, b.literal(new BigDecimal("0.5")),
            rex.makeInputRef(join, shape == Shape.PAYLOAD_LIMIT ? 2 : 5));
    if (shape == Shape.DECIMAL || shape == Shape.BOUNDARY) {
      limit = rex.makeCast(type, limit, true);
    } else if (shape == Shape.IMPLICIT_OVERFLOW || shape == Shape.CAST_OVERFLOW) {
      limit = rex.makeCast(b.getTypeFactory().createSqlType(SqlTypeName.DECIMAL, 19, 10),
              limit, true);
    }
    RexNode comparison = shape == Shape.REVERSE
            ? b.greaterThan(limit, value) : b.greaterThan(value, limit);
    if (shape == Shape.EXTRA_FILTER) {
      comparison = b.and(comparison, b.lessThan(value, b.literal(10)));
    }
    b.push(join.copy(join.getTraitSet(), b.and(join.getCondition(), comparison),
            join.getLeft(), join.getRight(), join.getJoinType(), false));
    b.project(b.field(shape == Shape.RETURN_PAYLOAD ? 2 : shape == Shape.BOUNDARY ? 0 : 1));
    return (shape == Shape.ALL_ROWS ? b : b.distinct()).build();
  }

  @Test
  public void thresholdMembershipUsesOneMaximumPerPair() {
    RelNode before = membership(Shape.SIMPLE);
    RelNode after = before.accept(new HeavyDBSharedKeysetRule());
    assertEquals(before.getRowType(), after.getRowType());
    Filter threshold = (Filter) after.getInput(0).getInput(0);
    Aggregate grouped = (Aggregate) threshold.getInput();
    assertEquals(ImmutableBitSet.of(0, 1, 3), grouped.getGroupSet());
    assertSame(SqlStdOperatorTable.SUM, grouped.getAggCallList().get(0).getAggregation());
    assertEquals(Collections.singletonList(2), grouped.getAggCallList().get(0).getArgList());
    Aggregate maxima = (Aggregate) grouped.getInput().getInput(0).getInput(1);
    assertEquals(ImmutableBitSet.range(2), maxima.getGroupSet());
    assertSame(SqlStdOperatorTable.MAX, maxima.getAggCallList().get(0).getAggregation());
    assertEquals(Collections.singletonList(2), maxima.getAggCallList().get(0).getArgList());
    assertSame(after, after.accept(new HeavyDBSharedKeysetRule()));
  }

  @Test
  public void preserveDecimalThresholdAndSum() {
    RelNode before = membership(Shape.DECIMAL);
    Join join = (Join) before.getInput(0).getInput(0);
    RexNode comparison = ((RexCall) join.getCondition()).getOperands().get(2);
    RelNode after = before.accept(new HeavyDBSharedKeysetRule());
    Filter filter = (Filter) after.getInput(0).getInput(0);
    assertEquals(RexUtil.shift(comparison, 5, -2), filter.getCondition());
    assertEquals(((Aggregate) join.getRight()).getAggCallList(),
            ((Aggregate) filter.getInput()).getAggCallList());
    assertEquals(before.getRowType(), after.getRowType());
  }

  private static List<Integer> execute(RelNode plan) throws SQLException {
    List<Integer> keys = new ArrayList<>();
    try (PreparedStatement statement = RelRunners.run(plan);
            ResultSet result = statement.executeQuery()) {
      while (result.next()) {
        keys.add(result.getInt(1));
      }
    }
    Collections.sort(keys);
    return keys;
  }

  @Test
  public void duplicateAndNullablePayloadsPreserveMembership() throws SQLException {
    for (Shape shape : new Shape[] {Shape.SIMPLE, Shape.BOUNDARY}) {
      RelNode before = membership(shape);
      RelNode after = before.accept(new HeavyDBSharedKeysetRule());
      assertTrue(after.getInput(0).getInput(0) instanceof Filter);
      List<Integer> expected =
              shape == Shape.SIMPLE ? Arrays.asList(10, 12) : Arrays.asList(1, 5, 6);
      assertEquals(expected, execute(before));
      assertEquals(expected, execute(after));
    }
  }

  @Test
  public void preserveObservablePayloadsAndUnprovenComparisons() {
    for (Shape shape : Shape.values()) {
      if (shape == Shape.SIMPLE || shape == Shape.DECIMAL || shape == Shape.BOUNDARY) {
        continue;
      }
      RelNode candidate = membership(shape);
      RelNode after = candidate.accept(new HeavyDBSharedKeysetRule());
      assertEquals(candidate.getRowType(), after.getRowType());
      RelNode project = shape == Shape.ALL_ROWS ? after : after.getInput(0);
      assertTrue(shape.name(), project.getInput(0) instanceof Join);
    }
  }
}
