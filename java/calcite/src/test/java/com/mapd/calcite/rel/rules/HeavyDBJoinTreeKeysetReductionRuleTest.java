/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.rel.rules;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import com.google.common.collect.ImmutableList;

import org.apache.calcite.plan.RelOptRule;
import org.apache.calcite.plan.RelOptUtil;
import org.apache.calcite.plan.hep.HepPlanner;
import org.apache.calcite.plan.hep.HepProgramBuilder;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.core.Join;
import org.apache.calcite.rel.core.JoinRelType;
import org.apache.calcite.rel.core.Project;
import org.apache.calcite.rel.core.RelFactories;
import org.apache.calcite.rel.core.TableScan;
import org.apache.calcite.rel.metadata.RelMetadataQuery;
import org.apache.calcite.rel.type.RelDataType;
import org.apache.calcite.rel.type.RelDataTypeFactory;
import org.apache.calcite.rex.RexNode;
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

  @Test
  public void prioritizesFilteredLookupAndRetainsRange() {
    final RelNode before = lookupGraph(2, true, LARGE_ROW_COUNT, JoinRelType.INNER, false);
    final RelNode after = optimize(before, HeavyDBJoinTreeKeysetReductionRule.FILTERED_LOOKUPS);
    final String plan = RelOptUtil.toString(after);
    assertEquals(before.getRowType(), after.getRowType());
    assertTrue(plan, plan.contains("table=[[t2]]") && plan.contains("table=[[t1]]"));
    assertTrue(plan, plan.indexOf("table=[[t2]]") < plan.indexOf("table=[[t1]]"));
    assertTrue(plan, plan.contains("LogicalFilter(condition=[SEARCH($4,"));
    assertTrue(plan, plan.contains("LogicalFilter(condition=[=($0, 7)])"));
    assertTrue(plan, plan.contains("LogicalProject(payload=[$1])"));
    assertTrue(plan, plan.indexOf("table=[[t1]]") < plan.indexOf("table=[[t3]]"));
    assertEquals(5, countOccurrences(plan, "LogicalJoin("));
    assertEquals(2, countOccurrences(plan, "LogicalFilter("));
    assertFalse(plan, plan.contains("LogicalAggregate("));
  }

  @Test
  public void remapsChainedLookupAndKeepsItsEqualityAboveTheJoin() {
    final RelNode input =
            lookupGraph(2, true, LARGE_ROW_COUNT, JoinRelType.INNER, false, false, true);
    final RelNode result = optimize(input, HeavyDBJoinTreeKeysetReductionRule.FILTERED_LOOKUPS);
    final String plan = RelOptUtil.toString(result);
    assertEquals(input.getRowType(), result.getRowType());
    assertTrue(plan, plan.indexOf("table=[[t2]]") < plan.indexOf("table=[[t1]]"));
    assertTrue(plan, plan.contains("LogicalJoin(condition=[=($2, $7)]"));
    assertTrue(plan, plan.contains("=($8, 3)"));
    assertTrue(plan, plan.contains("SEARCH($4,"));
    assertEquals(2, countOccurrences(plan, "LogicalFilter("));
  }

  @Test
  public void respectsProjectionBudgetWithoutGuessingSelectivity() {
    final RelNode input = lookupGraph(2, true, 200_000_000.0, JoinRelType.INNER, false);
    final String plan = RelOptUtil.toString(input);
    assertEquals(plan, RelOptUtil.toString(
            optimize(input, HeavyDBJoinTreeKeysetReductionRule.filteredLookups(128_000_000L))));
    assertFalse(plan.equals(RelOptUtil.toString(
            optimize(input, HeavyDBJoinTreeKeysetReductionRule.filteredLookups(512_000_000L)))));
    // Fits the row budget, but a single 8-byte slot would exceed 2 GiB.
    final RelNode tooWide = lookupGraph(2, true, 300_000_000.0, JoinRelType.INNER, false);
    assertEquals(RelOptUtil.toString(tooWide), RelOptUtil.toString(
            optimize(tooWide, HeavyDBJoinTreeKeysetReductionRule.filteredLookups(512_000_000L))));
  }

  @Test
  public void declinesUnsafeOrUnprofitableLookupMoves() {
    for (RelNode input : new RelNode[]{
                 lookupGraph(2, false, LARGE_ROW_COUNT, JoinRelType.INNER, false),
                 lookupGraph(2, true, LARGE_ROW_COUNT, JoinRelType.INNER, false, true),
                 lookupGraph(2, true, 800_000_000.0, JoinRelType.INNER, false),
                 lookupGraph(2, true, null, JoinRelType.INNER, false),
                 lookupGraph(2, true, LARGE_ROW_COUNT, JoinRelType.INNER, false, false, false, null),
                 lookupGraph(2, true, LARGE_ROW_COUNT, JoinRelType.INNER, false, false, false, LARGE_ROW_COUNT),
                 lookupGraph(2, true, LARGE_ROW_COUNT, JoinRelType.LEFT, false),
                 lookupGraph(2, true, LARGE_ROW_COUNT, JoinRelType.INNER, true),
                 lookupGraph(1, true, LARGE_ROW_COUNT, JoinRelType.INNER, false),
                 lookupGraph(0, true, LARGE_ROW_COUNT, JoinRelType.INNER, false)}) {
      assertEquals(RelOptUtil.toString(input),
              RelOptUtil.toString(
                      optimize(input, HeavyDBJoinTreeKeysetReductionRule.FILTERED_LOOKUPS)));
    }
  }

  private static RelNode lookupGraph(int filtered, boolean unique, Double rows,
          JoinRelType firstJoinType, boolean swap) {
    return lookupGraph(filtered, unique, rows, firstJoinType, swap, false);
  }

  private static RelNode lookupGraph(int filtered, boolean unique, Double rows,
          JoinRelType firstJoinType, boolean swap, boolean keepPayload) {
    return lookupGraph(filtered, unique, rows, firstJoinType, swap, keepPayload, false);
  }

  private static RelNode lookupGraph(int filtered, boolean unique, Double rows,
          JoinRelType firstJoinType, boolean swap, boolean keepPayload, boolean chain) {
    return lookupGraph(filtered, unique, rows, firstJoinType, swap, keepPayload, chain, 4_000_000_000.0);
  }

  private static RelNode lookupGraph(int filtered, boolean unique, Double rows,
          JoinRelType firstJoinType, boolean swap, boolean keepPayload, boolean chain,
          Double driverRows) {
    final FrameworkConfig config = Frameworks.newConfigBuilder()
            .defaultSchema(Frameworks.createRootSchema(true)).build();
    config.getDefaultSchema().add(tableName(0), new TestTable(driverRows, ImmutableList.of()));
    for (int i = 1; i < 6; ++i) {
      // Use the second column as the key to check ordinal remapping.
      config.getDefaultSchema().add(tableName(i), i == filtered
                      ? new TestTable(rows, unique ? ImmutableList.of(ImmutableBitSet.of(1))
                                                   : ImmutableList.of())
                      : new TestTable(LARGE_ROW_COUNT, true));
    }
    final RelBuilder rb = RelBuilder.create(config);
    rb.scan(tableName(0));
    for (int i = 1; i < 6; ++i) {
      rb.scan(tableName(i));
      rb.join(i == 1 ? firstJoinType : JoinRelType.INNER,
              rb.equals(rb.field(2, 0, chain && i == 4 ? 5 : 0),
                      rb.field(2, 1, i == filtered ? 1 : 0)));
    }
    if (swap) {
      final List<RexNode> fields = new ArrayList<>(rb.fields());
      Collections.swap(fields, 3, 4);
      rb.project(fields);
    }
    rb.filter(rb.equals(rb.field(2 * filtered), rb.literal(7)),
            rb.getRexBuilder().makeBetween(rb.field(3), rb.literal(5), rb.literal(10)),
            chain ? rb.equals(rb.field(9), rb.literal(3)) : rb.literal(true));
    rb.project(rb.field(0), rb.field(keepPayload ? 4 : 5), rb.field(11));
    return rb.build();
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
