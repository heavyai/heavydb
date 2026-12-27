/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.rel.rules;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotSame;
import static org.junit.Assert.assertSame;

import com.google.common.collect.ImmutableList;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.core.JoinRelType;
import org.apache.calcite.rel.type.RelDataType;
import org.apache.calcite.rel.type.RelDataTypeFactory;
import org.apache.calcite.schema.SchemaPlus;
import org.apache.calcite.schema.Statistic;
import org.apache.calcite.schema.Statistics;
import org.apache.calcite.schema.impl.AbstractTable;
import org.apache.calcite.sql.type.SqlTypeName;
import org.apache.calcite.tools.Frameworks;
import org.apache.calcite.tools.RelBuilder;
import org.apache.calcite.util.ImmutableBitSet;
import org.junit.Test;

public class HeavyDBSharedExtremaRuleTest {
  private static AbstractTable table(ImmutableBitSet key, SqlTypeName... fields) {
    return new AbstractTable() {
      @Override
      public RelDataType getRowType(RelDataTypeFactory types) {
        RelDataTypeFactory.Builder b = types.builder();
        for (int i = 0; i < fields.length; i++) {
          if (fields[i] == SqlTypeName.DECIMAL) {
            b.add("v" + i, fields[i], 15, 2);
          } else {
            b.add("v" + i, fields[i]);
          }
        }
        return b.build();
      }

      @Override
      public Statistic getStatistic() {
        return key == null ? Statistics.UNKNOWN : Statistics.of(10000D, ImmutableList.of(key));
      }
    };
  }

  private static RelNode plan(boolean trusted, boolean mismatched, boolean raw,
          boolean wrongEdge, boolean wrongMeasure, boolean maximum) {
    SchemaPlus schema = Frameworks.createRootSchema(true);
    SqlTypeName id = SqlTypeName.BIGINT;
    schema.add("items", table(ImmutableBitSet.of(0), id, raw ? SqlTypeName.VARCHAR : id, id));
    schema.add("offers", table(trusted ? ImmutableBitSet.of(0, 1) : null,
            id, id, SqlTypeName.DECIMAL, SqlTypeName.DECIMAL));
    schema.add("stores", table(ImmutableBitSet.of(0), id, id));
    RelBuilder b = RelBuilder.create(Frameworks.newConfigBuilder().defaultSchema(schema).build());
    b.scan("items");
    b.filter(b.equals(b.field(2), b.literal(1)));
    b.scan("offers");
    b.join(JoinRelType.INNER,
            b.equals(b.field(2, 0, 0), b.field(2, 1, wrongEdge ? 1 : 0)));
    b.scan("stores");
    b.filter(b.equals(b.field(1), b.literal(7)));
    b.join(JoinRelType.INNER, b.equals(b.field(2, 0, 4), b.field(2, 1, 0)));
    RelNode outer = b.build();
    b.scan("offers");
    b.scan("stores");
    b.filter(b.equals(b.field(1), b.literal(mismatched ? 8 : 7)));
    b.join(JoinRelType.INNER, b.equals(b.field(2, 0, 1), b.field(2, 1, 0)));
    b.project(b.field(0), b.field(2));
    b.aggregate(b.groupKey(0), maximum ? b.max(b.field(1)) : b.min(b.field(1)));
    RelNode agg = b.build();
    b.push(outer).push(agg);
    b.join(JoinRelType.INNER, b.and(b.equals(b.field(2, 0, 0), b.field(2, 1, 0)),
            b.equals(b.field(2, 0, wrongMeasure ? 6 : 5), b.field(2, 1, 1))));
    b.project(b.field(0), b.field(1), b.field(8));
    return b.sortLimit(0, 100, b.field(0)).build();
  }

  @Test
  public void oneProducerForBothExtremaAndDetail() {
    for (boolean maximum : new boolean[] {false, true}) {
      RelNode input = plan(true, false, false, false, false, maximum);
      RelNode optimized = HeavyDBSharedExtremaRule.apply(input);
      assertNotSame(input, optimized);
      assertEquals(input.getRowType(), optimized.getRowType());
      RelNode match = optimized.getInput(0).getInput(0);
      assertSame(match.getInput(0).getInput(1), match.getInput(1).getInput(0));
    }
  }

  @Test
  public void rejectUnsafeSharing() {
    for (int i = 0; i < 5; i++) {
      RelNode plan = plan(i != 0, i == 1, i == 2, i == 3, i == 4, false);
      assertSame("guard " + i, plan, HeavyDBSharedExtremaRule.apply(plan));
    }
  }
}
