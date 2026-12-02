/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package com.mapd.parser.server;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import org.apache.calcite.plan.RelOptUtil;
import org.apache.calcite.prepare.HeavyDBPlanner;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.type.RelDataType;
import org.apache.calcite.rel.type.RelDataTypeFactory;
import org.apache.calcite.schema.SchemaPlus;
import org.apache.calcite.schema.impl.AbstractTable;
import org.apache.calcite.sql.type.SqlTypeName;
import org.apache.calcite.sql2rel.HeavyDBSqlToRelConverter;
import org.apache.calcite.tools.FrameworkConfig;
import org.apache.calcite.tools.Frameworks;
import org.junit.Test;

import java.nio.file.Paths;
import java.util.concurrent.TimeUnit;

public class ScalableDecimalPlannerTest {
  @Test
  public void serverStartupSelectsTheProductDistinctPlan() throws Exception {
    // Fresh JVMs test the startup snapshot without changing a shared test planner.
    String java = Paths.get(System.getProperty("java.home"), "bin", "java").toString();
    String cp = System.getProperty(
            "surefire.test.class.path", System.getProperty("java.class.path"));
    String logDir = System.getProperty("LOG_DIR", System.getProperty("java.io.tmpdir"));
    for (String mode : new String[] {"absent", "false", "true"}) {
      Process child = new ProcessBuilder(java,
              "-ea",
              "-Xmx256m",
              "-DLOG_DIR=" + logDir,
              "-D" + HeavyDBPlanner.SCALABLE_DECIMAL_OPS_PROPERTY + "="
                      + !Boolean.parseBoolean(mode),
              "-cp",
              cp,
              getClass().getName(),
              mode)
                              .inheritIO()
                              .start();
      try {
        assertTrue(mode, child.waitFor(60, TimeUnit.SECONDS));
        assertEquals(mode, 0, child.exitValue());
      } finally {
        child.destroyForcibly();
      }
    }
  }

  public static void main(String[] args) throws Exception {
    String mode = args[0];
    boolean enabled = Boolean.parseBoolean(mode);
    CalciteServerCaller.configureFromArgs("absent".equals(mode)
                    ? new String[] {"-d", "."}
                    : new String[] {"-d", ".", "--enable-scalable-decimal-ops=" + mode});
    SchemaPlus schema = Frameworks.createRootSchema(true);
    schema.add("T", new AbstractTable() {
      @Override
      public RelDataType getRowType(RelDataTypeFactory f) {
        RelDataType d = f.createTypeWithNullability(
                f.createSqlType(SqlTypeName.DECIMAL, 18, 6), true);
        return f.builder().add("G", SqlTypeName.INTEGER).add("A", d).add("B", d).build();
      }
    });
    FrameworkConfig cfg =
            Frameworks.newConfigBuilder()
                    .sqlToRelConverterConfig(
                            HeavyDBSqlToRelConverter.config().withExpandPredicate(
                                    (a, b) -> true))
                    .defaultSchema(schema)
                    .build();
    for (boolean experimental : new boolean[] {false, true}) {
      for (boolean grouped : new boolean[] {false, true}) {
        String sql = "select " + (grouped ? "g," : "") + "count(distinct a*b) from t"
                + (grouped ? " group by g" : "");
        try (HeavyDBPlanner planner = new HeavyDBPlanner(cfg)) {
          RelNode ra = planner.rel(planner.validate(planner.parse(sql))).project();
          String plan = RelOptUtil.toString(
                  planner.optimizeRATree(ra, false, false, experimental, true, true));
          for (int i = 0; i < 4; ++i) {
            assertEquals(plan, enabled, plan.contains("$DECIMAL_PRODUCT_KEY_" + i));
          }
          if (enabled) {
            assertTrue(plan, plan.contains("SUM("));
          } else {
            assertTrue(plan, plan.contains("*("));
            // The independent experimental DISTINCT rule may group the
            // ordinary scalar product before counting instead.
            if (!experimental) {
              assertTrue(plan, plan.contains("COUNT(DISTINCT"));
            }
          }
        }
      }
    }
  }
}
