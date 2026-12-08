/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package com.mapd.calcite.parser;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.apache.calcite.plan.RelOptUtil;
import org.apache.calcite.prepare.HeavyDBPlanner;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.RelRoot;
import org.apache.calcite.rel.type.RelDataType;
import org.apache.calcite.rel.type.RelDataTypeFactory;
import org.apache.calcite.schema.SchemaPlus;
import org.apache.calcite.schema.impl.AbstractTable;
import org.apache.calcite.sql.type.SqlTypeName;
import org.apache.calcite.sql2rel.HeavyDBSqlToRelConverter;
import org.apache.calcite.tools.FrameworkConfig;
import org.apache.calcite.tools.Frameworks;
import org.junit.Test;

public class GuardedNullSafeFilterTest {
  private static final String KEY = "IS NOT DISTINCT FROM($0, $2)";
  private static final String FROM = " from T l, T r";
  private static final String SELECT = "select l.i, r.i" + FROM + " where ";
  private static final String PREDICATE = "l.s is not distinct from r.s";
  private static final String EXPANDED =
          "(l.s=r.s) is true or (l.s is null and r.s is null)";

  private static String plan(String sql, boolean optimize) throws Exception {
    SchemaPlus schema = Frameworks.createRootSchema(true);
    for (String table : new String[] {"T", "REQUIRED_T"}) {
      schema.add(table, new AbstractTable() {
        @Override
        public RelDataType getRowType(RelDataTypeFactory types) {
          return types.builder()
                  .add("S", SqlTypeName.VARCHAR)
                  .nullable(table.equals("T"))
                  .add("I", SqlTypeName.INTEGER)
                  .nullable(true)
                  .build();
        }
      });
    }
    FrameworkConfig config = Frameworks.newConfigBuilder()
                                     .defaultSchema(schema)
                                     .sqlToRelConverterConfig(HeavyDBSqlToRelConverter.config()
                                                     .withExpandPredicate((a, b) -> true))
                                     .build();
    try (HeavyDBPlanner planner = new HeavyDBPlanner(config)) {
      RelRoot root = planner.getRelRoot(planner.validate(planner.parse(sql)));
      root = HeavyDBParser.replaceIsTrue(planner.getTypeFactory(), root);
      if (optimize) {
        RelNode rel = planner.optimizeRATree(root.project(), false, false, false, true, true);
        root = HeavyDBParser.replaceIsTrue(planner.getTypeFactory(), root.withRel(rel));
      }
      return RelOptUtil.toString(root.rel);
    }
  }

  @Test
  public void commaJoinOnSortedCaseResultExposesNullSafeKey() throws Exception {
    final String inputs = " from (select i, case when i=0 then cast(null as varchar)"
            + " else s end as k from T order by i desc fetch first 4 rows only) p,"
            + " (select i, s as k from T order by i fetch first 4 rows only) q";
    String plan = plan("select p.i,q.i" + inputs
                    + " where p.k is not distinct from q.k", true);
    assertTrue(plan, plan.contains("IS NOT DISTINCT FROM($1, $3)"));
    assertTrue(plan, plan.contains("fetch=[4]"));
    assertTrue(plan, plan.contains("CASE("));
  }

  @Test
  public void guardsBecomeKeysWithoutLosingOtherConjuncts() throws Exception {
    for (String predicate : new String[] {PREDICATE, EXPANDED}) {
      for (boolean optimized : new boolean[] {false, true}) {
        String ra = plan(SELECT + "(" + predicate + ") and l.i = r.i", optimized);
        assertTrue(ra, ra.contains(KEY));
        assertTrue(ra, ra.contains("=($1, $3)"));
      }
    }
  }

  @Test
  public void oneNullableInputUsesEqualityOnlyAsAPositiveFilter() throws Exception {
    for (String from : new String[] {" from T l, REQUIRED_T r", " from REQUIRED_T l, T r"}) {
      for (String predicate : new String[] {PREDICATE, EXPANDED}) {
        for (boolean optimized : new boolean[] {false, true}) {
          String ra = plan("select l.i,r.i" + from + " where (" + predicate
                          + ") and l.i=r.i", optimized);
          assertTrue(ra, ra.contains("=($0, $2)"));
          assertTrue(ra, ra.contains("=($1, $3)"));
          assertFalse(ra, ra.contains("IS NOT DISTINCT FROM(") || ra.contains("IS NOT NULL(=("));
        }
      }
      String projection = plan("select " + PREDICATE + from, false);
      assertTrue(projection, projection.contains("IS NOT NULL(=("));
    }
  }

  @Test
  public void leavesUnguardedOrAndNonKeyContextsAlone() throws Exception {
    for (String sql : new String[] {SELECT + "l.s=r.s or (l.s is null and r.s is null)",
                 SELECT + "(l.s=r.s) is true or (l.s is null and r.i is null)",
                 SELECT + "not (" + EXPANDED + ")",
                 SELECT + "(" + EXPANDED + ") or l.i=r.i",
                 SELECT + "l.i is not distinct from r.i",
                 "select " + PREDICATE + FROM}) {
      String ra = plan(sql, false);
      assertFalse(ra, ra.contains("IS NOT DISTINCT FROM("));
    }
  }
}
