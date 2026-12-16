/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.rel.rules;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import com.google.common.collect.ImmutableList;
import com.mapd.calcite.parser.HeavyDBTable;

import org.apache.calcite.plan.RelOptRule;
import org.apache.calcite.plan.RelOptUtil;
import org.apache.calcite.plan.hep.HepPlanner;
import org.apache.calcite.plan.hep.HepProgramBuilder;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.core.Filter;
import org.apache.calcite.rel.core.Join;
import org.apache.calcite.rel.core.JoinRelType;
import org.apache.calcite.rel.core.Project;
import org.apache.calcite.rel.core.RelFactories;
import org.apache.calcite.rel.core.TableScan;
import org.apache.calcite.rel.metadata.RelMetadataQuery;
import org.apache.calcite.rel.type.RelDataType;
import org.apache.calcite.rel.type.RelDataTypeFactory;
import org.apache.calcite.rex.RexBuilder;
import org.apache.calcite.rex.RexNode;
import org.apache.calcite.rex.RexUtil;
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

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import ai.heavy.thrift.server.TColumnType;
import ai.heavy.thrift.server.TDatumType;
import ai.heavy.thrift.server.TEncodingType;
import ai.heavy.thrift.server.TTableDetails;
import ai.heavy.thrift.server.TTypeInfo;

public class HeavyDBJoinTreeKeysetReductionRuleTest {
  @Test
  public void chooseAnExecutableEdgeBeforeAPartiallyBoundPredicate() {
    final ImmutableBitSet ternary = ImmutableBitSet.of(0, 1, 2);
    final ImmutableBitSet binary = ImmutableBitSet.of(0, 2);
    assertFalse(HeavyDBJoinTreeKeysetReductionRule.connectsAvailableFactors(
            ternary, 1, ImmutableBitSet.of(0, 1)));
    assertTrue(HeavyDBJoinTreeKeysetReductionRule.connectsAvailableFactors(binary, 2, binary));
    assertTrue(HeavyDBJoinTreeKeysetReductionRule.connectsAvailableFactors(ternary, 1, ternary));
    assertFalse(HeavyDBJoinTreeKeysetReductionRule.connectsAvailableFactors(
            ImmutableBitSet.of(2), 2, binary));
  }

  private static final double LARGE_ROW_COUNT = 2_000_000.0;

  @Test
  public void sizesUniqueLookupByItsMatchingKeyDomain() {
    for (Double estimate : new Double[]{null, 128_000_001.0}) {
      for (boolean fixedSourceKey : new boolean[]{true, false}) {
        for (boolean uniqueTargetKey : new boolean[]{true, false}) {
          checkLookupSize(LARGE_ROW_COUNT, estimate, null, fixedSourceKey, uniqueTargetKey,
                  fixedSourceKey && uniqueTargetKey);
        }
      }
    }
  }

  @Test
  public void respectsLookupAndScanBudgetsIndependently() {
    checkLookupSize(Double.POSITIVE_INFINITY, null, null, true, true, true);
    checkLookupSize(Double.POSITIVE_INFINITY, null, null, false, true, false);
    checkLookupSize(9_000_000_000.0, null, null, true, true, false);
    checkLookupSize(LARGE_ROW_COUNT, null, 128_000_000.0, false, true, true);
    checkLookupSize(LARGE_ROW_COUNT, null, 128_000_001.0, false, true, false);
  }

  private static void checkLookupSize(double targetRows, Double semiRows,
          Double maxSourceRows, boolean fixedSourceKey, boolean uniqueTargetKey,
          boolean expectedBarrier) {
    final FrameworkConfig config = Frameworks.newConfigBuilder()
            .defaultSchema(Frameworks.createRootSchema(true)).build();
    config.getDefaultSchema().add(tableName(0), new TestTable(LARGE_ROW_COUNT, true));
    config.getDefaultSchema().add(tableName(1), new TestTable(targetRows,
            ImmutableList.of(ImmutableBitSet.of(uniqueTargetKey ? 0 : 2))) {
      @Override
      public RelDataType getRowType(RelDataTypeFactory types) {
        return types.builder().add("id", SqlTypeName.INTEGER)
                .add("payload", SqlTypeName.DOUBLE)
                .add("other_key", SqlTypeName.INTEGER).build();
      }
    });
    for (int i = 2; i < 6; ++i) {
      config.getDefaultSchema().add(tableName(i), new TestTable(LARGE_ROW_COUNT, false));
    }
    final RelBuilder rb = RelBuilder.create(config);
    rb.scan(tableName(0));
    rb.filter(rb.equals(rb.field(fixedSourceKey ? 0 : 1), rb.literal(7)));
    for (int i = 1; i < 6; ++i) {
      rb.scan(tableName(i)).join(JoinRelType.INNER,
              rb.equals(rb.field(2, 0, 0), rb.field(2, 1, 0)));
    }
    final RelNode tree = rb.build();
    tree.getCluster().setMetadataQuerySupplier(() -> new RelMetadataQuery() {
      @Override
      public Double getRowCount(RelNode rel) {
        if (!Double.isFinite(targetRows) && rel instanceof TableScan
                && ((TableScan) rel).getTable().getQualifiedName().contains(tableName(1))) {
          return null;
        }
        return rel instanceof Join && ((Join) rel).getJoinType() == JoinRelType.SEMI
                ? semiRows : super.getRowCount(rel);
      }

      @Override
      public Double getMaxRowCount(RelNode rel) {
        return maxSourceRows != null && rel instanceof Project
                        && rel.getRowType().getFieldCount() == 1
                ? maxSourceRows : super.getMaxRowCount(rel);
      }
    });
    tree.getCluster().invalidateMetadataQuery();
    final RelNode result = optimize(tree, HeavyDBJoinTreeKeysetReductionRule.INSTANCE);
    final String plan = RelOptUtil.toString(result);
    assertEquals(plan, tree.getRowType(), result.getRowType());
    assertEquals(plan, expectedBarrier, plan.contains("payload=[ANY_VALUE($1)]"));
  }

  @Test
  public void seedsFromOutputPredicateOnlyWhenOrdinalsStillMatch() {
    for (boolean swap : new boolean[]{false, true}) {
      final RelNode join = starJoin(6, false, true, JoinRelType.INNER, false);
      final RelBuilder rb = RelFactories.LOGICAL_BUILDER.create(join.getCluster(), null);
      rb.push(join);
      if (swap) {
        final List<RexNode> fields = new ArrayList<>(rb.fields());
        Collections.swap(fields, 0, 1);
        rb.project(fields);
      }
      rb.filter(rb.call(SqlStdOperatorTable.GREATER_THAN, rb.field(1), rb.literal(10)));
      final RelNode before = rb.build();
      final RelNode after =
              optimize(before, HeavyDBJoinTreeKeysetReductionRule.FILTER_INSTANCE);
      final String plan = RelOptUtil.toString(after);
      assertTrue(plan, before.getRowType().equals(after.getRowType()));
      if (swap) {
        assertFalse(plan, plan.contains("joinType=[semi]"));
      } else {
        assertTrue(plan, plan.contains("joinType=[semi]"));
      }
    }
  }

  @Test
  public void reducesLargeJoinTreeFromFilteredUniqueSeed() {
    final RelNode optimized =
            optimize(starJoin(6, true, true, JoinRelType.INNER, false),
                    HeavyDBJoinTreeKeysetReductionRule.INSTANCE);
    final String plan = RelOptUtil.toString(optimized);

    assertTrue(plan, plan.contains("joinType=[semi]"));
    assertTrue(plan, plan.contains("LogicalFilter(condition=[>($1, 10)])"));
  }

  @Test
  public void filteredUniqueSeedDoesNotGroupComplexPayloads() {
    for (SqlTypeName payload : new SqlTypeName[] {
            SqlTypeName.DOUBLE, SqlTypeName.VARCHAR, SqlTypeName.GEOMETRY, SqlTypeName.ARRAY}) {
      final FrameworkConfig config = Frameworks.newConfigBuilder()
              .defaultSchema(Frameworks.createRootSchema(true)).build();
      config.getDefaultSchema().add(tableName(0), new TestTable(LARGE_ROW_COUNT, true) {
        @Override
        public RelDataType getRowType(RelDataTypeFactory types) {
          return types.builder().add("id", SqlTypeName.INTEGER).add("attr",
                  payload == SqlTypeName.ARRAY
                          ? types.createArrayType(types.createSqlType(SqlTypeName.INTEGER), -1)
                          : types.createSqlType(payload)).build();
        }
      });
      final RelBuilder rb = RelBuilder.create(config);
      rb.scan(tableName(0)).filter(rb.call(SqlStdOperatorTable.GREATER_THAN, rb.field(0), rb.literal(1)));
      for (int i = 1; i < 6; ++i) {
        config.getDefaultSchema().add(tableName(i), new TestTable(LARGE_ROW_COUNT, true));
        rb.scan(tableName(i)).join(JoinRelType.INNER,
                rb.equals(rb.field(2, 0, 0), rb.field(2, 1, 0)));
      }
      RelNode before = rb.build();
      RelNode after = optimize(before, HeavyDBJoinTreeKeysetReductionRule.INSTANCE);
      String plan = RelOptUtil.toString(after);
      assertEquals(before.getRowType(), after.getRowType());
      assertEquals(plan, payload == SqlTypeName.DOUBLE, plan.contains("attr=[ANY_VALUE("));
      if (payload != SqlTypeName.DOUBLE) assertFalse(plan, plan.contains("joinType=[semi]"));
    }
  }

  @Test
  public void requiresSixJoinFactors() {
    final RelNode optimized =
            optimize(starJoin(5, true, true, JoinRelType.INNER, false),
                    HeavyDBJoinTreeKeysetReductionRule.INSTANCE);
    final String plan = RelOptUtil.toString(optimized);

    assertFalse(plan, plan.contains("joinType=[semi]"));
  }

  @Test
  public void requiresFilteredOrLocalSeed() {
    final RelNode optimized =
            optimize(starJoin(6, false, true, JoinRelType.INNER, false),
                    HeavyDBJoinTreeKeysetReductionRule.INSTANCE);
    final String plan = RelOptUtil.toString(optimized);

    assertFalse(plan, plan.contains("joinType=[semi]"));
  }

  @Test
  public void requiresKnownKeysetUniqueness() {
    final RelNode optimized =
            optimize(starJoin(6, true, false, JoinRelType.INNER, false),
                    HeavyDBJoinTreeKeysetReductionRule.INSTANCE);
    final String plan = RelOptUtil.toString(optimized);

    assertFalse(plan, plan.contains("joinType=[semi]"));
  }

  @Test
  public void rejectsOuterJoinTrees() {
    final RelNode optimized =
            optimize(starJoin(6, true, true, JoinRelType.LEFT, false),
                    HeavyDBJoinTreeKeysetReductionRule.INSTANCE);
    final String plan = RelOptUtil.toString(optimized);

    assertFalse(plan, plan.contains("joinType=[semi]"));
    assertTrue(plan, plan.contains("joinType=[left]"));
  }

  @Test
  public void localJoinConditionCanSeedReduction() {
    final RelNode optimized =
            optimize(starJoin(6, false, true, JoinRelType.INNER, true),
                    HeavyDBJoinTreeKeysetReductionRule.INSTANCE);
    final String plan = RelOptUtil.toString(optimized);

    assertTrue(plan, plan.contains("joinType=[semi]"));
    assertTrue(plan, plan.contains(">($1, 10)"));
  }

  @Test
  public void preservesCrossFactorResidualPredicates() {
    final RelNode optimized =
            optimize(starJoin(6, true, true, JoinRelType.INNER, false, true),
                    HeavyDBJoinTreeKeysetReductionRule.INSTANCE);
    final String plan = RelOptUtil.toString(optimized);

    assertTrue(plan, plan.contains("joinType=[semi]"));
    assertTrue(plan, plan.contains("<("));
  }

  @Test
  public void rejectsNondeterministicFilteredSeed() {
    final RelNode optimized = optimize(nondeterministicSeedJoin(),
            HeavyDBJoinTreeKeysetReductionRule.INSTANCE);
    final String plan = RelOptUtil.toString(optimized);

    assertFalse(plan, plan.contains("joinType=[semi]"));
    assertTrue(plan, plan.contains("RAND()"));
  }

  @Test
  public void projectMatchCanRemoveSingleTargetFilteredSeed() {
    final RelNode optimized =
            optimize(singleTargetSeedJoin(),
                    HeavyDBJoinTreeKeysetReductionRule.PROJECT_INSTANCE);
    final String plan = RelOptUtil.toString(optimized);

    assertTrue(plan, plan.contains("joinType=[semi]"));
    assertTrue(plan, plan.contains("LogicalFilter(condition=[>($1, 10)])"));
    assertTrue(plan, countOccurrences(plan, "joinType=[inner]") <= 4);
  }

  @Test
  public void projectMatchKeepsSeedThatConnectsMultipleTargets() {
    final RelNode optimized =
            optimize(projectWithoutSeed(starJoin(6, true, true, JoinRelType.INNER, false)),
                    HeavyDBJoinTreeKeysetReductionRule.PROJECT_INSTANCE);
    final String plan = RelOptUtil.toString(optimized);

    assertTrue(plan, plan.contains("joinType=[semi]"));
    assertTrue(plan, countOccurrences(plan, "joinType=[inner]") >= 5);
  }

  @Test
  public void projectMatchKeepsNonUniqueSeedMultiplicity() {
    final RelNode optimized =
            optimize(singleTargetNonUniqueSeedJoin(),
                    HeavyDBJoinTreeKeysetReductionRule.PROJECT_INSTANCE);
    final String plan = RelOptUtil.toString(optimized);

    // A distinct seed keyset can reduce the target, but it cannot replace the
    // original non-unique seed because the inner join must retain seed duplicates.
    assertTrue(plan, plan.contains("joinType=[semi]"));
    assertTrue(plan, countOccurrences(plan, "joinType=[inner]") >= 5);
  }

  @Test
  public void projectMatchKeepsMultiKeySeedCorrelation() {
    final RelNode optimized =
            optimize(multiKeySeedJoin(),
                    HeavyDBJoinTreeKeysetReductionRule.PROJECT_INSTANCE);
    final String plan = RelOptUtil.toString(optimized);

    // Independent key domains cannot replace the original two-column equality:
    // values from different source rows must not be combined into a false match.
    assertTrue(plan, plan.contains("joinType=[semi]"));
    assertTrue(plan, countOccurrences(plan, "joinType=[inner]") >= 5);
  }

  private static RelNode starJoin(int factorCount,
          boolean filteredSeed,
          boolean uniqueSeed,
          JoinRelType firstJoinType,
          boolean localSeedCondition) {
    return starJoin(
            factorCount, filteredSeed, uniqueSeed, firstJoinType, localSeedCondition, false);
  }

  private static RelNode starJoin(int factorCount,
          boolean filteredSeed,
          boolean uniqueSeed,
          JoinRelType firstJoinType,
          boolean localSeedCondition,
          boolean crossFactorResidual) {
    assertTrue(factorCount >= 2);
    final RelBuilder relBuilder = relBuilder(factorCount, uniqueSeed);
    relBuilder.scan(tableName(0));
    if (filteredSeed) {
      relBuilder.filter(relBuilder.call(SqlStdOperatorTable.GREATER_THAN,
              relBuilder.field("payload"),
              relBuilder.literal(10)));
    }
    for (int factor = 1; factor < factorCount; ++factor) {
      relBuilder.scan(tableName(factor));
      if (factor == 1) {
        if (localSeedCondition || crossFactorResidual) {
          final ImmutableList.Builder<org.apache.calcite.rex.RexNode> conditions =
                  ImmutableList.builder();
          conditions.add(relBuilder.equals(relBuilder.field(2, 0, 0),
                  relBuilder.field(2, 1, 0)));
          if (localSeedCondition) {
            conditions.add(relBuilder.call(SqlStdOperatorTable.GREATER_THAN,
                    relBuilder.field(2, 0, 1),
                    relBuilder.literal(10)));
          }
          if (crossFactorResidual) {
            conditions.add(relBuilder.call(SqlStdOperatorTable.LESS_THAN,
                    relBuilder.field(2, 0, 1),
                    relBuilder.field(2, 1, 1)));
          }
          relBuilder.join(firstJoinType, conditions.build());
        } else {
          relBuilder.join(firstJoinType,
                  relBuilder.equals(relBuilder.field(2, 0, 0),
                          relBuilder.field(2, 1, 0)));
        }
      } else {
        relBuilder.join(JoinRelType.INNER,
                relBuilder.equals(relBuilder.field(2, 0, 0),
                        relBuilder.field(2, 1, 0)));
      }
    }
    return relBuilder.build();
  }

  private static RelNode singleTargetSeedJoin() {
    final int factorCount = 6;
    final RelBuilder relBuilder = relBuilder(factorCount, true);
    relBuilder.scan(tableName(0));
    relBuilder.filter(relBuilder.call(SqlStdOperatorTable.GREATER_THAN,
            relBuilder.field("payload"),
            relBuilder.literal(10)));
    relBuilder.scan(tableName(1));
    relBuilder.join(JoinRelType.INNER,
            relBuilder.equals(relBuilder.field(2, 0, 0),
                    relBuilder.field(2, 1, 0)));
    for (int factor = 2; factor < factorCount; ++factor) {
      relBuilder.scan(tableName(factor));
      relBuilder.join(JoinRelType.INNER,
              relBuilder.equals(relBuilder.field(2, 0, (factor - 1) * 2),
                      relBuilder.field(2, 1, 0)));
    }
    return projectWithoutSeed(relBuilder.build());
  }

  private static RelNode nondeterministicSeedJoin() {
    final int factorCount = 6;
    final RelBuilder relBuilder = relBuilder(factorCount, true);
    relBuilder.scan(tableName(0));
    relBuilder.filter(relBuilder.call(SqlStdOperatorTable.LESS_THAN,
            relBuilder.call(SqlStdOperatorTable.RAND),
            relBuilder.literal(0.5)));
    for (int factor = 1; factor < factorCount; ++factor) {
      relBuilder.scan(tableName(factor));
      relBuilder.join(JoinRelType.INNER,
              relBuilder.equals(relBuilder.field(2, 0, 0),
                      relBuilder.field(2, 1, 0)));
    }
    return relBuilder.build();
  }

  private static RelNode singleTargetNonUniqueSeedJoin() {
    final int factorCount = 6;
    final RelBuilder relBuilder = relBuilder(factorCount, false, true);
    relBuilder.scan(tableName(0));
    relBuilder.filter(relBuilder.call(SqlStdOperatorTable.GREATER_THAN,
            relBuilder.field("payload"),
            relBuilder.literal(10)));
    relBuilder.scan(tableName(1));
    relBuilder.join(JoinRelType.INNER,
            relBuilder.equals(relBuilder.field(2, 0, 0),
                    relBuilder.field(2, 1, 0)));
    for (int factor = 2; factor < factorCount; ++factor) {
      relBuilder.scan(tableName(factor));
      relBuilder.join(JoinRelType.INNER,
              relBuilder.equals(relBuilder.field(2, 0, (factor - 1) * 2),
                      relBuilder.field(2, 1, 0)));
    }
    return projectWithoutSeed(relBuilder.build());
  }

  private static RelNode multiKeySeedJoin() {
    final int factorCount = 6;
    final FrameworkConfig config =
            Frameworks.newConfigBuilder()
                    .defaultSchema(Frameworks.createRootSchema(true))
                    .build();
    for (int factor = 0; factor < factorCount; ++factor) {
      final ImmutableList<ImmutableBitSet> keys = factor == 0
              ? ImmutableList.of(ImmutableBitSet.of(0), ImmutableBitSet.of(1))
              : ImmutableList.of();
      config.getDefaultSchema().add(
              tableName(factor), new TestTable(LARGE_ROW_COUNT, keys));
    }

    final RelBuilder relBuilder = RelBuilder.create(config);
    relBuilder.scan(tableName(0));
    relBuilder.filter(relBuilder.call(SqlStdOperatorTable.GREATER_THAN,
            relBuilder.field("payload"),
            relBuilder.literal(10)));
    relBuilder.scan(tableName(1));
    relBuilder.join(JoinRelType.INNER,
            relBuilder.equals(relBuilder.field(2, 0, 0),
                    relBuilder.field(2, 1, 0)),
            relBuilder.equals(relBuilder.field(2, 0, 1),
                    relBuilder.field(2, 1, 1)));
    for (int factor = 2; factor < factorCount; ++factor) {
      relBuilder.scan(tableName(factor));
      relBuilder.join(JoinRelType.INNER,
              relBuilder.equals(relBuilder.field(2, 0, (factor - 1) * 2),
                      relBuilder.field(2, 1, 0)));
    }
    return projectWithoutSeed(relBuilder.build());
  }

  private static RelNode projectWithoutSeed(RelNode rel) {
    final RelBuilder relBuilder =
            org.apache.calcite.rel.core.RelFactories.LOGICAL_BUILDER.create(
                    rel.getCluster(), null);
    relBuilder.push(rel);
    final ImmutableList.Builder<org.apache.calcite.rex.RexNode> projects =
            ImmutableList.builder();
    for (int field = 2; field < rel.getRowType().getFieldCount(); ++field) {
      projects.add(relBuilder.field(field));
    }
    relBuilder.project(projects.build());
    return relBuilder.build();
  }

  private static RelNode optimize(RelNode rel, RelOptRule rule) {
    final HepProgramBuilder programBuilder = new HepProgramBuilder();
    programBuilder.addRuleInstance(rule);
    final HepPlanner planner = new HepPlanner(programBuilder.build());
    planner.setRoot(rel);
    return planner.findBestExp();
  }

  private static RelBuilder relBuilder(int factorCount, boolean uniqueSeed) {
    return relBuilder(factorCount, uniqueSeed, false);
  }

  private static RelBuilder relBuilder(
          int factorCount, boolean uniqueSeed, boolean uniqueTarget) {
    final FrameworkConfig config =
            Frameworks.newConfigBuilder()
                    .defaultSchema(Frameworks.createRootSchema(true))
                    .build();
    for (int factor = 0; factor < factorCount; ++factor) {
      config.getDefaultSchema().add(tableName(factor),
              new TestTable(LARGE_ROW_COUNT,
                      (factor == 0 && uniqueSeed) ||
                              (factor == 1 && uniqueTarget)));
    }
    return RelBuilder.create(config);
  }

  private static String tableName(int factor) {
    return "t" + factor;
  }

  private static RelNode domainJoin(boolean unique, JoinRelType type, boolean permute,
          boolean computed, boolean residual) {
    return domainJoin(unique, type, permute, computed, residual, 4096);
  }

  private static RelNode domainJoin(boolean unique, JoinRelType type, boolean permute,
          boolean computed, boolean residual, double rows) {
    return domainJoin(unique, type, permute, computed, residual, rows, 12_000_000, false);
  }

  private static RelNode domainJoin(boolean unique, JoinRelType type, boolean permute,
          boolean computed, boolean residual, Double rows, double driverRows, boolean filterDriver) {
    final FrameworkConfig config = Frameworks.newConfigBuilder()
            .defaultSchema(Frameworks.createRootSchema(true)).build();
    config.getDefaultSchema().add("driver", new TestTable(driverRows, false));
    config.getDefaultSchema().add("dim", new TestTable(rows,
            unique ? ImmutableList.of(ImmutableBitSet.of(0)) : ImmutableList.of()));
    final RelBuilder b = RelBuilder.create(config);
    b.scan("driver").scan("dim");
    b.join(type, b.equals(b.field(2, 0, 0), b.field(2, 1, 0)));
    if (residual) {
      b.scan("dim");
      b.join(type, b.equals(b.field(2, 0, 1), b.field(2, 1, 0)));
    }
    if (permute) {
      b.project(b.field(2), b.field(3), b.field(0), b.field(1));
    }
    final int first = permute ? 0 : 2;
    final RexNode left = b.field(first + 1);
    final RexNode right = b.field(residual ? 5 : first);
    final List<RexNode> filters = new ArrayList<>();
    filters.add(b.equals(computed ? b.call(SqlStdOperatorTable.PLUS, left, b.literal(1)) : left,
            b.literal(7)));
    filters.add(b.equals(right, b.literal(8)));
    if (filterDriver) {
      filters.add(b.equals(b.field(1), b.literal(5)));
    }
    if (residual) {
      filters.add(b.or(b.equals(b.field(0), b.literal(3)), b.equals(b.field(2), b.literal(5))));
    }
    return b.filter(filters).build();
  }

  @Test
  public void lookupDomainsKeepPermutationAndCrossInputResidual() {
    for (boolean aliases : new boolean[]{true, false}) {
      final RelNode before = domainJoin(true, JoinRelType.INNER, !aliases, false, aliases);
      final RelNode after =
              optimize(before, HeavyDBJoinTreeKeysetReductionRule.lookupDomains(16_384));
      final String plan = RelOptUtil.toString(after);
      assertEquals(before.getRowType(), after.getRowType());
      assertTrue(plan, plan.contains("=($1, 7)"));
      assertTrue(plan, plan.contains(aliases ? "=($1, 8)" : "=($0, 8)"));
      assertEquals(plan, aliases ? 3 : 1, countOccurrences(plan, "LogicalFilter("));
      assertTrue(plan, plan.indexOf("table=[[driver]]") < plan.indexOf("table=[[dim]]"));
      if (aliases) {
        assertTrue(plan, plan.startsWith("LogicalFilter(condition=[OR("));
      } else {
        assertTrue(plan, plan.startsWith("LogicalProject("));
      }
    }
  }

  @Test
  public void declineLookupFoldedToEmptyJoinLeaf() {
    final Filter filter =
            (Filter) domainJoin(true, JoinRelType.INNER, false, false, true);
    final RexBuilder rex = filter.getCluster().getRexBuilder();
    // Keep the conflicting predicate above the joins until the rule runs.
    final RexNode ref = rex.makeInputRef(filter.getInput(), 3);
    final RexNode conflict = rex.makeCall(SqlStdOperatorTable.EQUALS, ref,
            rex.makeExactLiteral(java.math.BigDecimal.valueOf(6), ref.getType()));
    final RexNode condition =
            RexUtil.composeConjunction(rex, ImmutableList.of(filter.getCondition(), conflict));
    assertEquals(4, RelOptUtil.conjunctions(condition).size());
    final RelNode input = filter.copy(filter.getTraitSet(), filter.getInput(), condition);
    assertEquals(RelOptUtil.toString(input), RelOptUtil.toString(
            optimize(input, HeavyDBJoinTreeKeysetReductionRule.lookupDomains(100_000))));
  }

  @Test
  public void lookupDomainsRequireEncodedStringFiltersAndPayloads() {
    for (String unencoded : new String[]{"", "brand", "label"}) {
      final TTableDetails details = new TTableDetails();
      for (String name : new String[]{"id", "brand", "container", "label"}) {
        final boolean key = name.equals("id");
        TTypeInfo type = new TTypeInfo();
        type.setType(key ? TDatumType.INT : TDatumType.STR);
        type.setEncoding(key || name.equals(unencoded) ? TEncodingType.NONE : TEncodingType.DICT);
        TColumnType column = new TColumnType();
        column.setCol_name(name);
        column.setCol_type(type);
        details.addToRow_desc(column);
      }
      final FrameworkConfig config = Frameworks.newConfigBuilder()
              .defaultSchema(Frameworks.createRootSchema(true)).build();
      config.getDefaultSchema().add("driver", new TestTable(LARGE_ROW_COUNT, false));
      // Supply only the statistics; column origins and encodings come from HeavyDBTable.
      config.getDefaultSchema().add("products", new HeavyDBTable(details) {
        @Override
        public Statistic getStatistic() {
          return Statistics.of(64.0, ImmutableList.of(ImmutableBitSet.of(0)));
        }
      });
      final RelBuilder b = RelBuilder.create(config);
      b.scan("driver").scan("products");
      b.join(JoinRelType.INNER, b.equals(b.field(2, 0, 0), b.field(2, 1, 0)));
      final RelNode before = b.filter(b.equals(b.field(3), b.literal("blue")),
                                     b.equals(b.field(4), b.literal("box"))).build();
      final String original = RelOptUtil.toString(before);
      assertEquals(original, RelOptUtil.toString(
              optimize(before, HeavyDBJoinTreeKeysetReductionRule.lookupDomains(0))));
      final RelNode after = optimize(before, HeavyDBJoinTreeKeysetReductionRule.lookupDomains(128));
      if (unencoded.isEmpty()) {
        assertTrue(RelOptUtil.toString(after), after instanceof Join);
        assertTrue(((Join) after).getRight() instanceof Filter);
        final Filter pushed = (Filter) ((Join) after).getRight();
        final List<RexNode> conditions = RelOptUtil.conjunctions(pushed.getCondition());
        assertEquals(2, conditions.size());
        b.push(pushed.getInput());
        assertTrue(conditions.contains(b.equals(b.field(1), b.literal("blue"))));
        assertTrue(conditions.contains(b.equals(b.field(2), b.literal("box"))));
        assertEquals(before.getRowType(), after.getRowType());
      } else {
        assertEquals(RelOptUtil.toString(before), RelOptUtil.toString(after));
      }
    }
  }

  @Test
  public void largeLookupNeedsTwoColumnsAndSpaceForTheWholeRow() {
    final RelOptRule rule = HeavyDBJoinTreeKeysetReductionRule.lookupDomains(6_000_000);
    final RelNode fits = domainJoin(true, JoinRelType.INNER, false, false, false, 1_000_000);
    assertTrue(RelOptUtil.toString(optimize(fits, rule)).startsWith("LogicalJoin("));
    // Four million row ids plus two fields consume all twelve million words.
    final RelNode wide = domainJoin(true, JoinRelType.INNER, false, false, false, 4_000_000);
    assertEquals(RelOptUtil.toString(wide), RelOptUtil.toString(optimize(wide, rule)));
  }

  @Test
  public void declineUnsafeOrOverBudgetDomains() {
    for (RelNode before : new RelNode[]{
                 domainJoin(false, JoinRelType.INNER, false, false, false),
                 domainJoin(true, JoinRelType.INNER, false, false, false, 4096.0, 999_999, false),
                 domainJoin(true, JoinRelType.INNER, false, false, false, null, LARGE_ROW_COUNT, false),
                 domainJoin(true, JoinRelType.INNER, false, false, false, 4096.0, LARGE_ROW_COUNT, true),
                 domainJoin(true, JoinRelType.INNER, false, false, true, 1_000_000),
                 domainJoin(true, JoinRelType.LEFT, false, false, false),
                 domainJoin(true, JoinRelType.INNER, false, true, false)}) {
      assertEquals(RelOptUtil.toString(before), RelOptUtil.toString(
              optimize(before, HeavyDBJoinTreeKeysetReductionRule.lookupDomains(6_000_000))));
    }
    final RelNode input = domainJoin(true, JoinRelType.INNER, false, false, false);
    assertEquals(RelOptUtil.toString(input), RelOptUtil.toString(
            optimize(input, HeavyDBJoinTreeKeysetReductionRule.lookupDomains(0))));
    assertEquals(RelOptUtil.toString(input), RelOptUtil.toString(
            optimize(input, HeavyDBJoinTreeKeysetReductionRule.lookupDomains(4096))));
    final RelNode aliases = domainJoin(true, JoinRelType.INNER, false, false, true);
    assertEquals(RelOptUtil.toString(aliases), RelOptUtil.toString(
            optimize(aliases, HeavyDBJoinTreeKeysetReductionRule.lookupDomains(8192))));
  }

  private static int countOccurrences(String text, String token) {
    int count = 0;
    int index = 0;
    while ((index = text.indexOf(token, index)) >= 0) {
      ++count;
      index += token.length();
    }
    return count;
  }

  private static class TestTable extends AbstractTable {
    private final Double rowCount;
    private final ImmutableList<ImmutableBitSet> keys;

    TestTable(double rowCount, boolean key) {
      this(rowCount,
              key ? ImmutableList.of(ImmutableBitSet.of(0)) : ImmutableList.of());
    }

    TestTable(Double rowCount, ImmutableList<ImmutableBitSet> keys) {
      this.rowCount = rowCount;
      this.keys = keys;
    }

    @Override
    public RelDataType getRowType(RelDataTypeFactory typeFactory) {
      return typeFactory.builder()
              .add("id", SqlTypeName.INTEGER)
              .add("payload", SqlTypeName.INTEGER)
              .build();
    }

    @Override
    public Statistic getStatistic() {
      return Statistics.of(rowCount, keys, Collections.emptyList(), Collections.emptyList());
    }
  }
}
