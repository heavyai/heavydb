/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.rel.rules;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotSame;
import static org.junit.Assert.assertSame;

import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.core.Aggregate;
import org.apache.calcite.rel.core.JoinRelType;
import org.apache.calcite.rel.type.RelDataType;
import org.apache.calcite.rel.type.RelDataTypeFactory;
import org.apache.calcite.schema.SchemaPlus;
import org.apache.calcite.schema.impl.AbstractTable;
import org.apache.calcite.sql.type.SqlTypeName;
import org.apache.calcite.tools.Frameworks;
import org.apache.calcite.tools.RelBuilder;
import org.apache.calcite.util.ImmutableBitSet;
import org.junit.Test;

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

  private static RelNode plan(boolean different, boolean swap) {
    SchemaPlus schema = Frameworks.createRootSchema(true);
    for (String name : new String[] {"pairs", "eligible", "facts"}) {
      schema.add(name, new AbstractTable() {
        @Override
        public RelDataType getRowType(RelDataTypeFactory types) {
          return types.builder()
                  .add("k", SqlTypeName.INTEGER)
                  .add("s", SqlTypeName.INTEGER)
                  .add("v", SqlTypeName.INTEGER)
                  .build();
        }
      });
    }
    RelBuilder b = RelBuilder.create(Frameworks.newConfigBuilder().defaultSchema(schema).build());
    RelNode payload = candidates(b, true, 1, false);
    RelNode keys = candidates(b, false, different ? 2 : 1, swap);
    b.scan("facts").push(keys);
    b.join(JoinRelType.INNER, b.and(b.equals(b.field(2, 0, 0), b.field(2, 1, 0)),
            b.equals(b.field(2, 0, 1), b.field(2, 1, 1))));
    b.project(b.field(0), b.field(1), b.field(2));
    b.aggregate(b.groupKey(0, 1), b.sum(b.field(2)));
    RelNode values = b.build();
    b.push(payload).push(values);
    return b.join(JoinRelType.INNER, b.and(b.equals(b.field(2, 0, 0), b.field(2, 1, 0)),
            b.equals(b.field(2, 0, 1), b.field(2, 1, 1)))).build();
  }

  @Test
  public void sharePayloadButKeepOneRowPerKey() {
    RelNode before = plan(false, false);
    RelNode after = before.accept(new HeavyDBSharedKeysetRule());
    assertNotSame(before, after);
    Aggregate keys = (Aggregate) after.getInput(1).getInput(0).getInput(0).getInput(1);
    assertEquals(ImmutableBitSet.of(0, 1), keys.getGroupSet());
    assertSame(after.getInput(0), keys.getInput());
    assertEquals(before.getRowType(), after.getRowType());
  }

  @Test
  public void differentFiltersAndReorderedKeysStaySeparate() {
    RelNode filters = plan(true, false);
    RelNode order = plan(false, true);
    assertSame(filters, filters.accept(new HeavyDBSharedKeysetRule()));
    assertSame(order, order.accept(new HeavyDBSharedKeysetRule()));
  }
}
