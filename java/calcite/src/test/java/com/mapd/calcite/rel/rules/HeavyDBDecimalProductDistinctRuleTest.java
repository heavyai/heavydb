/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package com.mapd.calcite.rel.rules;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.apache.calcite.plan.RelOptUtil;
import org.apache.calcite.plan.hep.HepPlanner;
import org.apache.calcite.plan.hep.HepProgramBuilder;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.type.RelDataType;
import org.apache.calcite.rel.type.RelDataTypeFactory;
import org.apache.calcite.schema.SchemaPlus;
import org.apache.calcite.schema.impl.AbstractTable;
import org.apache.calcite.sql.type.SqlTypeName;
import org.apache.calcite.sql2rel.HeavyDBSqlToRelConverter;
import org.apache.calcite.tools.Frameworks;
import org.apache.calcite.tools.Planner;
import org.junit.Test;

public class HeavyDBDecimalProductDistinctRuleTest {
  private String plan(String sql) throws Exception {
    SchemaPlus schema = Frameworks.createRootSchema(true);
    schema.add("T", new AbstractTable() {
      @Override
      public RelDataType getRowType(RelDataTypeFactory f) {
        RelDataType decimal = f.createTypeWithNullability(
                f.createSqlType(SqlTypeName.DECIMAL, 18, 6), true);
        return f.builder()
                .add("G", SqlTypeName.INTEGER)
                .add("A", decimal)
                .add("B", decimal)
                .build();
      }
    });
    try (Planner p = Frameworks.getPlanner(
                 Frameworks.newConfigBuilder()
                         .sqlToRelConverterConfig(
                                 HeavyDBSqlToRelConverter.config().withExpandPredicate(
                                         (a, b) -> true))
                         .defaultSchema(schema)
                         .build())) {
      RelNode root = p.rel(p.validate(p.parse(sql))).project();
      HepPlanner opt = new HepPlanner(
              new HepProgramBuilder()
                      .addRuleInstance(HeavyDBDecimalProductDistinctRule.INSTANCE)
                      .build());
      opt.setRoot(root);
      return RelOptUtil.toString(opt.findBestExp());
    }
  }

  @Test
  public void directDecimalProductDeduplicatesAllDigits() throws Exception {
    for (String sql : new String[] {"select count(distinct a*b) from t",
                 "select g,count(distinct a*b) from t group by g"}) {
      String plan = plan(sql);
      for (int digit = 0; digit < 4; ++digit) {
        assertTrue(plan, plan.contains("$DECIMAL_PRODUCT_KEY_" + digit));
      }
      assertFalse(plan, plan.contains("COUNT(DISTINCT"));
      assertTrue(plan, plan.contains("SUM("));
    }
  }

  @Test
  public void explicitDoubleAndNonDistinctAreNotReinterpreted() throws Exception {
    for (String sql : new String[] {"select count(distinct cast(a as double)*b) from t",
                 "select count(a*b) from t",
                 "select count(distinct a) from t"}) {
      String plan = plan(sql);
      assertFalse(plan, plan.contains("$DECIMAL_PRODUCT_"));
    }
  }
}
