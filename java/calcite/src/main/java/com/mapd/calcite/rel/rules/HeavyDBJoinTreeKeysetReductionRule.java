/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Copyright 2026 HEAVY.AI, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.mapd.calcite.rel.rules;

import com.mapd.calcite.parser.HeavyDBTable;

import org.apache.calcite.plan.Convention;
import org.apache.calcite.plan.RelOptRule;
import org.apache.calcite.plan.RelOptRuleCall;
import org.apache.calcite.plan.RelOptRuleOperand;
import org.apache.calcite.plan.RelOptUtil;
import org.apache.calcite.plan.hep.HepRelVertex;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.core.Aggregate;
import org.apache.calcite.rel.core.AggregateCall;
import org.apache.calcite.rel.core.CorrelationId;
import org.apache.calcite.rel.core.Filter;
import org.apache.calcite.rel.core.Join;
import org.apache.calcite.rel.core.JoinRelType;
import org.apache.calcite.rel.core.Project;
import org.apache.calcite.rel.core.RelFactories;
import org.apache.calcite.rel.core.TableScan;
import org.apache.calcite.rel.core.Values;
import org.apache.calcite.rel.logical.LogicalAggregate;
import org.apache.calcite.rel.logical.LogicalJoin;
import org.apache.calcite.rel.logical.LogicalProject;
import org.apache.calcite.rel.metadata.RelColumnOrigin;
import org.apache.calcite.rel.metadata.RelMetadataQuery;
import org.apache.calcite.rel.rules.MultiJoin;
import org.apache.calcite.rel.type.RelDataTypeField;
import org.apache.calcite.rex.RexBuilder;
import org.apache.calcite.rex.RexCall;
import org.apache.calcite.rex.RexInputRef;
import org.apache.calcite.rex.RexLiteral;
import org.apache.calcite.rex.RexNode;
import org.apache.calcite.rex.RexPermuteInputsShuttle;
import org.apache.calcite.rex.RexShuttle;
import org.apache.calcite.rex.RexUtil;
import org.apache.calcite.schema.Table;
import org.apache.calcite.sql.SqlKind;
import org.apache.calcite.sql.fun.SqlStdOperatorTable;
import org.apache.calcite.sql.type.SqlTypeName;
import org.apache.calcite.tools.RelBuilderFactory;
import org.apache.calcite.util.ImmutableBitSet;
import org.apache.calcite.util.mapping.Mappings;

import com.google.common.collect.ImmutableList;
import com.google.common.collect.ImmutableSet;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Iterator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Queue;
import java.util.Set;

/**
 * Applies exact filtered-keyset reductions to large inner join trees.
 *
 * <p>Hep can expose small two-way {@code MultiJoin}s before the complete graph;
 * this rule works on the final left-deep inner join tree, flattens it into
 * factors, applies unique-key semijoin-equivalent reductions, and rebuilds the
 * original left-to-right factor order.
 */
public class HeavyDBJoinTreeKeysetReductionRule extends RelOptRule {
  public static final HeavyDBJoinTreeKeysetReductionRule INSTANCE =
          new HeavyDBJoinTreeKeysetReductionRule(RelFactories.LOGICAL_BUILDER);
  public static final HeavyDBJoinTreeKeysetReductionRule FILTER_INSTANCE =
          new HeavyDBJoinTreeKeysetReductionRule(operand(Filter.class, any()),
                  RelFactories.LOGICAL_BUILDER,
                  "HeavyDBFilteredJoinTreeKeysetReductionRule",
                  false);
  public static final HeavyDBJoinTreeKeysetReductionRule PROJECT_INSTANCE =
          new HeavyDBJoinTreeKeysetReductionRule(
                  operand(Project.class, operand(Join.class, any())),
                  RelFactories.LOGICAL_BUILDER,
                  "HeavyDBJoinTreeKeysetReductionProjectRule",
                  true);

  private static final int MIN_JOIN_FACTOR_COUNT = 6;
  private static final double MIN_LOCAL_FILTERED_REDUCE_ROWS = 1_000_000.0;
  private static final double MAX_REDUCIBLE_TARGET_ROWS = 2_000_000_000.0;
  private static final double MAX_SEED_REDUCIBLE_TARGET_ROWS = 8_000_000_000.0;
  private static final double MAX_MATERIALIZED_KEYSET_REDUCTION_ROWS = 128_000_000.0;
  private final boolean matchProject;

  public HeavyDBJoinTreeKeysetReductionRule(RelBuilderFactory relBuilderFactory) {
    this(operand(Join.class, any()),
            relBuilderFactory,
            "HeavyDBJoinTreeKeysetReductionRule",
            false);
  }

  private HeavyDBJoinTreeKeysetReductionRule(RelOptRuleOperand operand,
          RelBuilderFactory relBuilderFactory,
          String description,
          boolean matchProject) {
    super(operand, relBuilderFactory, description);
    this.matchProject = matchProject;
  }

  @Override
  public void onMatch(RelOptRuleCall call) {
    final Project parentProject = matchProject ? call.rel(0) : null;
    final Filter seed = call.rel(0) instanceof Filter ? call.rel(0) : null;
    final Join rootJoin = seed == null ? (matchProject ? call.rel(1) : call.rel(0))
                                       : joinBelowSeed(seed);
    if (rootJoin == null) {
      return;
    }
    if (rootJoin.getJoinType() != JoinRelType.INNER ||
            !rootJoin.getSystemFieldList().isEmpty() ||
            !RelOptUtil.getVariablesUsed(rootJoin).isEmpty()) {
      return;
    }
    optimizeJoinTree(call, rootJoin, parentProject, seed);
  }

  // Graph lowering may leave a dimension predicate above one or more renames.
  // Cross only projections that preserve every ordinal. An expression, reordered
  // field, hint or correlation belongs to its original query block.
  private static Join joinBelowSeed(Filter filter) {
    if (!filter.getVariablesSet().isEmpty() || !filter.getHints().isEmpty()) {
      return null;
    }
    for (RexNode conjunct : RelOptUtil.conjunctions(filter.getCondition())) {
      if (!(conjunct instanceof RexCall)
              || !SqlKind.BINARY_COMPARISON.contains(conjunct.getKind())) {
        return null;
      }
      final List<RexNode> args = ((RexCall) conjunct).getOperands();
      if (args.size() != 2
              || !((args.get(0) instanceof RexInputRef && args.get(1) instanceof RexLiteral)
                      || (args.get(1) instanceof RexInputRef && args.get(0) instanceof RexLiteral))) {
        return null;
      }
    }
    RelNode node = unwrap(filter.getInput());
    while (node instanceof Project) {
      final Project project = (Project) node;
      if (!project.getVariablesSet().isEmpty() || !project.getHints().isEmpty()
              || !RexUtil.isIdentity(project.getProjects(), project.getInput().getRowType())) {
        return null;
      }
      node = unwrap(project.getInput());
    }
    return node instanceof Join ? (Join) node : null;
  }

  private static void optimizeJoinTree(
          RelOptRuleCall call, Join rootJoin, Project parentProject, Filter seed) {
    final RexBuilder rexBuilder = rootJoin.getCluster().getRexBuilder();
    final FlattenedJoin flattened = flattenJoinTree(rootJoin, rexBuilder, 0);
    if (flattened == null || flattened.factors.size() < MIN_JOIN_FACTOR_COUNT ||
            !allFactorsDeterministic(flattened.factors)) {
      return;
    }

    if (seed != null) {
      for (RexNode conjunct : RelOptUtil.conjunctions(seed.getCondition())) {
        flattened.conditions.add(
                rewriteInputRefs(rexBuilder, conjunct, flattened.outputToGlobal));
      }
    }
    final List<JoinCondition> conditions = getJoinConditions(flattened);
    final Set<Integer> filteredInputSeeds = getFilteredInputSeeds(flattened.factors);
    final Map<Integer, List<RexNode>> localConditions =
            getLocalConditions(flattened, conditions);
    if (filteredInputSeeds.isEmpty() && localConditions.isEmpty()) {
      return;
    }

    final RelMetadataQuery mq = call.getMetadataQuery();
    final Map<Integer, Set<Integer>> uniqueColumns = getUniqueColumns(mq, flattened);
    final List<KeysetEdge> keysetEdges = getKeysetEdges(flattened, conditions);
    final Map<Integer, RelNode> reducedFactors = new HashMap<Integer, RelNode>();
    final Map<ColumnKey, KeysetSource> keysetSources =
            new HashMap<ColumnKey, KeysetSource>();
    final Set<Integer> localSeedFactors = new HashSet<Integer>();
    final Set<Integer> joinReducedFactors = new HashSet<Integer>();
    final Set<KeysetEdge> coveredReductionEdges = new HashSet<KeysetEdge>();
    final Queue<Integer> workQueue = new ArrayDeque<Integer>();

    final Set<Integer> seedFactors = new HashSet<Integer>(filteredInputSeeds);
    seedFactors.addAll(localConditions.keySet());
    for (Integer factor : seedFactors) {
      final List<RexNode> filters = localConditions.get(factor);
      final RelNode filteredFactor = filters == null || filters.isEmpty()
              ? flattened.factors.get(factor)
              : RelFactories.LOGICAL_BUILDER
                        .create(flattened.factors.get(factor).getCluster(), null)
                        .push(flattened.factors.get(factor))
                        .filter(filters)
                        .build();
      reducedFactors.put(factor, filteredFactor);
      localSeedFactors.add(factor);
      workQueue.add(factor);
      final ImmutableBitSet originFactors = ImmutableBitSet.of(factor);
      addUniqueKeysetSources(
              keysetSources, uniqueColumns, factor, filteredFactor, originFactors);
      addDistinctKeysetSourcesForUniqueTargets(mq,
              keysetSources,
              uniqueColumns,
              keysetEdges,
              factor,
              filteredFactor,
              originFactors);
    }

    Integer drivingReduction = null;
    while (!workQueue.isEmpty()) {
      final int sourceFactor = workQueue.remove();
      for (KeysetEdge edge : keysetEdges) {
        if (edge.sourceFactor != sourceFactor ||
                joinReducedFactors.contains(edge.targetFactor)) {
          continue;
        }
        final KeysetSource keysetSource =
                keysetSources.get(new ColumnKey(sourceFactor, edge.sourceKey));
        if (keysetSource == null) {
          continue;
        }
        if (keysetSource.originFactors.get(edge.targetFactor)) {
          continue;
        }
        final boolean targetKeyUnique =
                isKnownUnique(uniqueColumns, edge.targetFactor, edge.targetKey);
        if (!isWorthReducing(mq, flattened, sourceFactor, edge.targetFactor,
                    localSeedFactors, targetKeyUnique, keysetSource)) {
          continue;
        }
        final RelNode targetBase = reducedFactors.containsKey(edge.targetFactor)
                ? reducedFactors.get(edge.targetFactor)
                : flattened.factors.get(edge.targetFactor);
        if (localSeedFactors.contains(edge.targetFactor) &&
                !isMaterializableReduction(mq, targetBase)) {
          continue;
        }
        final RelNode semiJoin =
                createReducedTarget(rexBuilder,
                        targetBase,
                        edge.targetKey,
                        keysetSource.rel,
                        keysetSource.key);
        final boolean fits = isMaterializableReduction(mq, semiJoin)
                || (targetKeyUnique && hasBoundedKeyDomain(mq, keysetSource));
        if (!localSeedFactors.contains(sourceFactor) && !fits) {
          continue;
        }
        // A reduced factor can also feed the next keyset. Establish its
        // materialization boundary before publishing it as a source.
        final RelNode reducedTarget =
                createJoinReducedUniqueMaterializationBarrier(mq,
                        semiJoin,
                        fits,
                        uniqueColumns.get(edge.targetFactor));
        if (reducedTarget == null) {
          continue;
        }
        if (reducedTarget == semiJoin) {
          // Without a unique key, grouping would remove duplicate probe rows.
          // Only the driving input may stay an unmaterialized semi join.
          if (drivingReduction != null) {
            continue;
          }
          drivingReduction = edge.targetFactor;
        }
        final ImmutableBitSet originFactors =
                keysetSource.originFactors.rebuild().set(edge.targetFactor).build();
        reducedFactors.put(edge.targetFactor, reducedTarget);
        keysetSources.put(new ColumnKey(edge.targetFactor, edge.targetKey),
                new KeysetSource(createKeysetSource(reducedTarget,
                                         edge.targetKey,
                                         isKnownUnique(uniqueColumns,
                                                 edge.targetFactor,
                                                 edge.targetKey)),
                        0,
                        originFactors));
        coveredReductionEdges.add(edge);
        addUniqueKeysetSources(
                keysetSources, uniqueColumns, edge.targetFactor, reducedTarget, originFactors);
        addDistinctKeysetSourcesForUniqueTargets(mq,
                keysetSources,
                uniqueColumns,
                keysetEdges,
                edge.targetFactor,
                reducedTarget,
                originFactors);
        joinReducedFactors.add(edge.targetFactor);
        workQueue.add(edge.targetFactor);
      }
    }

    final ImmutableBitSet projectRefs = parentProject == null
            ? ImmutableBitSet.range(0, flattened.nextStart)
            : RelOptUtil.InputFinder.bits(parentProject.getProjects(), null);
    final ImmutableBitSet prunedFactors = parentProject == null
            ? ImmutableBitSet.of()
            : getProjectPrunableSeedFactors(flattened,
                    conditions,
                    projectRefs,
                    uniqueColumns,
                    localSeedFactors,
                    coveredReductionEdges);
    final List<JoinCondition> rebuildConditions =
            pruneConditionsForRemovedFactors(
                    removeAppliedLocalConditions(conditions, localConditions.keySet()),
                    prunedFactors);

    final List<Integer> joinOrder =
            chooseJoinOrder(mq,
                    flattened,
                    rebuildConditions,
                    uniqueColumns,
                    prunedFactors,
                    localSeedFactors,
                    drivingReduction);
    final boolean localSeedOrderChange = parentProject != null &&
            !localSeedFactors.isEmpty() && !isIdentityJoinOrder(joinOrder, prunedFactors);

    if (joinReducedFactors.isEmpty() && prunedFactors.isEmpty() &&
            !localSeedOrderChange) {
      return;
    }

    final List<RelNode> newFactors = new ArrayList<RelNode>(flattened.factors);
    for (Map.Entry<Integer, RelNode> entry : reducedFactors.entrySet()) {
      newFactors.set(entry.getKey(), entry.getValue());
    }
    for (int factor = 0; factor < newFactors.size(); ++factor) {
      if (prunedFactors.get(factor)) {
        continue;
      }
      final RelNode newFactor = createFilteredUniqueMaterializationBarrier(
              mq, newFactors.get(factor), uniqueColumns.get(factor));
      if (newFactor == null) {
        return;
      }
      newFactors.set(factor, newFactor);
    }
    final JoinPlan plan =
            rebuildJoinTree(mq,
                    rexBuilder,
                    flattened,
                    newFactors,
                    rebuildConditions,
                    uniqueColumns,
                    prunedFactors,
                    localSeedFactors,
                    joinOrder);
    if (plan != null) {
      call.transformTo(parentProject == null
                      ? createTopProject(plan,
                                seed == null ? rootJoin.getRowType() : seed.getRowType())
                      : createParentProject(plan, parentProject));
    }
  }

  private static FlattenedJoin flattenJoinTree(
          RelNode rel, RexBuilder rexBuilder, int nextGlobalStart) {
    final RelNode current = unwrap(rel);
    if (current instanceof Join) {
      final Join join = (Join) current;
      if (join.getJoinType() != JoinRelType.INNER || !join.getHints().isEmpty() ||
              !join.getSystemFieldList().isEmpty() ||
              !join.getVariablesSet().isEmpty() ||
              !RexUtil.isDeterministic(join.getCondition())) {
        return null;
      }
      final FlattenedJoin left = flattenJoinTree(join.getLeft(), rexBuilder, nextGlobalStart);
      if (left == null) {
        return null;
      }
      final FlattenedJoin right = flattenJoinTree(join.getRight(), rexBuilder, left.nextStart);
      if (right == null) {
        return null;
      }

      final FlattenedJoin result = new FlattenedJoin();
      result.factors.addAll(left.factors);
      result.factors.addAll(right.factors);
      result.factorStarts.addAll(left.factorStarts);
      result.factorStarts.addAll(right.factorStarts);
      result.conditions.addAll(left.conditions);
      result.conditions.addAll(right.conditions);
      result.nextStart = right.nextStart;

      final int[] localToGlobal = new int[join.getRowType().getFieldCount()];
      for (int i = 0; i < left.outputToGlobal.length; ++i) {
        localToGlobal[i] = left.outputToGlobal[i];
      }
      for (int i = 0; i < right.outputToGlobal.length; ++i) {
        localToGlobal[left.outputToGlobal.length + i] = right.outputToGlobal[i];
      }
      for (RexNode conjunct : RelOptUtil.conjunctions(join.getCondition())) {
        result.conditions.add(rewriteInputRefs(rexBuilder, conjunct, localToGlobal));
      }
      result.outputToGlobal = localToGlobal;
      return result;
    }

    final FlattenedJoin result = new FlattenedJoin();
    result.factors.add(current);
    result.factorStarts.add(nextGlobalStart);
    result.nextStart = nextGlobalStart + current.getRowType().getFieldCount();
    result.outputToGlobal = new int[current.getRowType().getFieldCount()];
    for (int i = 0; i < result.outputToGlobal.length; ++i) {
      result.outputToGlobal[i] = nextGlobalStart + i;
    }
    return result;
  }

  private static RexNode rewriteInputRefs(
          RexBuilder rexBuilder, RexNode condition, int[] localToGlobal) {
    return condition.accept(new RexShuttle() {
      @Override
      public RexNode visitInputRef(RexInputRef inputRef) {
        return rexBuilder.makeInputRef(inputRef.getType(), localToGlobal[inputRef.getIndex()]);
      }
    });
  }

  private static List<JoinCondition> getJoinConditions(FlattenedJoin flattened) {
    final List<JoinCondition> conditions = new ArrayList<JoinCondition>();
    for (RexNode condition : flattened.conditions) {
      conditions.add(new JoinCondition(condition, factorsForCondition(flattened, condition)));
    }
    return conditions;
  }

  private static ImmutableBitSet factorsForCondition(
          FlattenedJoin flattened, RexNode condition) {
    final ImmutableBitSet.Builder builder = ImmutableBitSet.builder();
    for (Integer ref : RelOptUtil.InputFinder.bits(condition)) {
      final Integer factor = factorForRef(flattened, ref);
      if (factor != null) {
        builder.set(factor);
      }
    }
    return builder.build();
  }

  private static Map<Integer, List<RexNode>> getLocalConditions(
          FlattenedJoin flattened, List<JoinCondition> conditions) {
    final Map<Integer, List<RexNode>> localConditions =
            new HashMap<Integer, List<RexNode>>();
    for (JoinCondition condition : conditions) {
      if (condition.factors.cardinality() != 1) {
        continue;
      }
      final int factor = condition.factors.nextSetBit(0);
      localConditions
              .computeIfAbsent(factor, key -> new ArrayList<RexNode>())
              .add(shiftToFactor(flattened, factor, condition.node));
    }
    return localConditions;
  }

  // After join ordering, a selective lookup can still have its point filters
  // above the probe. Preserve the spine and its column order. A cross-input
  // disjunction must stay above the join even when it implies local domains.
  // Without a server-provided budget, retain the original plan.
  public static final RelOptRule LOOKUP_DOMAINS =
          lookupDomains(Long.getLong("heavydb.maxProjectedRowsPerDevice", 0L));

  static RelOptRule lookupDomains(long budget) {
    return new RelOptRule(operand(Filter.class, any()), "HeavyDBLookupDomains") {
      @Override
      public void onMatch(RelOptRuleCall call) {
        if (budget > 0) {
          pushLookupDomains(call, call.rel(0), budget);
        }
      }
    };
  }

  private static boolean isPointPredicate(RexNode node) {
    if (!(node instanceof RexCall)) {
      return false;
    }
    final RexCall cmp = (RexCall) node;
    final List<RexNode> args = cmp.getOperands();
    if (cmp.getOperator() == SqlStdOperatorTable.AND
            || cmp.getOperator() == SqlStdOperatorTable.OR) {
      return args.stream().allMatch(HeavyDBJoinTreeKeysetReductionRule::isPointPredicate);
    }
    if (args.size() != 2 || !(args.get(0) instanceof RexInputRef)
            || !(args.get(1) instanceof RexLiteral)) {
      return false;
    }
    final RexLiteral literal = (RexLiteral) args.get(1);
    return (cmp.getOperator() == SqlStdOperatorTable.EQUALS && !literal.isNull())
            || (cmp.getOperator() == SqlStdOperatorTable.SEARCH
                    && literal.getValue() instanceof org.apache.calcite.util.Sarg
                    && ((org.apache.calcite.util.Sarg<?>) literal.getValue()).isPoints());
  }

  private static double domainScanRows(RelNode scan) {
    final Table table = ((TableScan) scan).getTable().unwrap(Table.class);
    // A default estimate from RelOptTable isn't an explicit scan budget.
    final Double rows = table == null ? null : table.getStatistic().getRowCount();
    return rows == null || !Double.isFinite(rows) ? 0 : rows;
  }

  private static void pushLookupDomains(RelOptRuleCall call, Filter filter, long budget) {
    if (!filter.getHints().isEmpty() || !filter.getVariablesSet().isEmpty()
            || !isPointPredicate(filter.getCondition())) {
      return;
    }
    RelNode input = unwrap(filter.getInput());
    final Project rename = input instanceof Project ? (Project) input : null;
    if (rename != null) {
      if (!rename.getHints().isEmpty() || !rename.getVariablesSet().isEmpty()
              || rename.getPermutation() == null) {
        return;
      }
      input = unwrap(rename.getInput());
    }
    if (!(input instanceof Join) || !RelOptUtil.getVariablesUsed(input).isEmpty()) {
      return;
    }
    final RexBuilder rex = filter.getCluster().getRexBuilder();
    final FlattenedJoin tree = flattenJoinTree(input, rex, 0);
    if (tree == null || !tree.factors.stream().allMatch(
            r -> r instanceof TableScan && ((TableScan) r).getHints().isEmpty())) {
      return;
    }
    final double driver = domainScanRows(tree.factors.get(0));
    if (driver < MIN_LOCAL_FILTERED_REDUCE_ROWS) {
      return;
    }
    final List<Join> spine = new ArrayList<>();
    while (input instanceof Join) {
      final Join join = (Join) input;
      if (!(unwrap(join.getRight()) instanceof TableScan)) {
        return;
      }
      spine.add(join);
      input = unwrap(join.getLeft());
    }
    final List<JoinCondition> edges = getJoinConditions(tree);
    for (JoinCondition edge : edges) {
      if (equalityPairFromCondition(tree, edge) == null
              || !((RexCall) edge.node).getOperands().stream().allMatch(r ->
                      r instanceof RexInputRef
                      && SqlTypeName.INT_TYPES.contains(r.getType().getSqlTypeName()))) {
        return;
      }
    }
    final RelMetadataQuery mq = call.getMetadataQuery();
    final List<RexNode> residual = new ArrayList<>();
    final List<JoinCondition> movable = new ArrayList<>();
    final Set<Integer> columns = new HashSet<>();
    for (RexNode condition : RelOptUtil.conjunctions(filter.getCondition())) {
      if (condition.isA(SqlKind.OR)) {
        residual.add(condition);
        continue;
      }
      final RexNode raw = rename == null ? condition : RelOptUtil.pushPastProject(condition, rename);
      final ImmutableBitSet factors = factorsForCondition(tree, raw);
      if (factors.cardinality() != 1 || factors.get(0)) {
        return;
      }
      final int factor = factors.nextSetBit(0);
      final int ref = RelOptUtil.InputFinder.bits(raw).nextSetBit(0);
      final int local = ref - tree.factorStarts.get(factor);
      final RelNode scan = tree.factors.get(factor);
      final SqlTypeName type = scan.getRowType().getFieldList().get(local).getType().getSqlTypeName();
      if (!SqlTypeName.INT_TYPES.contains(type) && !(SqlTypeName.CHAR_TYPES.contains(type)
                      && isDictionaryEncodedString(mq, scan, local))) {
        return;
      }
      columns.add(ref);
      movable.add(new JoinCondition(raw, factors));
    }
    // Tiny lookups can share the restrictions across aliases. Larger
    // lookups each need two independently referenced columns below.
    if (columns.size() < 2) {
      return;
    }
    final Map<Integer, List<RexNode>> domains = getLocalConditions(tree, movable);
    final Map<Integer, Set<Integer>> keys = getUniqueColumns(mq, tree);
    double remaining = budget;
    // Charge one row id and one word per fixed-width column. Keep the
    // combined lookup footprint below one key per row of this probe.
    double remainingWords = driver;
    for (int i = 1; i < tree.factors.size(); ++i) {
      if (!hasUniqueLookupCondition(tree, ImmutableBitSet.range(i), i, edges, keys)) {
        return;
      }
      if (domains.containsKey(i)) {
        final RelNode build = tree.factors.get(i);
        final double rows = domainScanRows(build);
        final double words = rows * (1.0 + build.getRowType().getFieldCount());
        if (!(rows > 0 && rows < remaining && words < remainingWords)
                || (rows >= MIN_LOCAL_FILTERED_REDUCE_ROWS
                        && RelOptUtil.InputFinder.bits(domains.get(i), null).cardinality() < 2)) {
          return;
        }
        remaining -= rows;
        remainingWords -= words;
        // Materialization may expose even unreferenced columns of the scan.
        for (RelDataTypeField field : build.getRowType().getFieldList()) {
          final SqlTypeName type = field.getType().getSqlTypeName();
          if (!SqlTypeName.NUMERIC_TYPES.contains(type)
                  && !SqlTypeName.DATETIME_TYPES.contains(type) && type != SqlTypeName.BOOLEAN
                  && !(SqlTypeName.CHAR_TYPES.contains(type)
                          && isDictionaryEncodedString(mq, build, field.getIndex()))) {
            return;
          }
        }
      }
    }
    for (int i = 1; i < tree.factors.size(); ++i) {
      final Join join = spine.get(spine.size() - i);
      RelNode build = tree.factors.get(i);
      if (domains.containsKey(i)) {
        build = call.builder().push(build).filter(domains.get(i)).build();
        // A contradiction can fold to empty Values. In a longer chain,
        // pruning the right join input can leave an empty left join leaf.
        if (!(build instanceof Filter)) {
          return;
        }
      }
      input = join.copy(join.getTraitSet(), join.getCondition(), input, build,
              join.getJoinType(), join.isSemiJoinDone());
    }
    if (rename != null) {
      input = rename.copy(rename.getTraitSet(), input, rename.getProjects(), rename.getRowType());
    }
    if (!residual.isEmpty()) {
      input = filter.copy(filter.getTraitSet(), input, RexUtil.composeConjunction(rex, residual));
    }
    call.transformTo(input);
  }

  private static RexNode shiftToFactor(
          FlattenedJoin flattened, int factor, RexNode condition) {
    final RelNode input = flattened.factors.get(factor);
    final RexBuilder rexBuilder = input.getCluster().getRexBuilder();
    final int start = flattened.factorStarts.get(factor);
    final int[] localToFactor = new int[flattened.nextStart];
    for (int i = 0; i < input.getRowType().getFieldCount(); ++i) {
      localToFactor[start + i] = i;
    }
    return condition.accept(new RexShuttle() {
      @Override
      public RexNode visitInputRef(RexInputRef inputRef) {
        return rexBuilder.makeInputRef(inputRef.getType(), localToFactor[inputRef.getIndex()]);
      }
    });
  }

  private static Set<Integer> getFilteredInputSeeds(List<RelNode> factors) {
    final Set<Integer> seeds = new HashSet<Integer>();
    for (int factor = 0; factor < factors.size(); ++factor) {
      final RelNode input = unwrap(factors.get(factor));
      if (!containsJoinLikeNode(input) && containsFilter(input)) {
        seeds.add(factor);
      }
    }
    return seeds;
  }

  private static boolean containsFilter(RelNode rel) {
    if (rel instanceof Filter) {
      return true;
    }
    for (RelNode input : rel.getInputs()) {
      if (containsFilter(unwrap(input))) {
        return true;
      }
    }
    return false;
  }

  private static boolean containsJoinLikeNode(RelNode rel) {
    if (rel instanceof Join || rel instanceof MultiJoin) {
      return true;
    }
    for (RelNode input : rel.getInputs()) {
      if (containsJoinLikeNode(unwrap(input))) {
        return true;
      }
    }
    return false;
  }

  private static boolean allFactorsDeterministic(List<RelNode> factors) {
    for (RelNode factor : factors) {
      if (!isDeterministicRel(factor)) {
        return false;
      }
    }
    return true;
  }

  private static boolean isDeterministicRel(RelNode rel) {
    final RelNode current = unwrap(rel);
    if (!RelOptUtil.getVariablesUsed(current).isEmpty()) {
      return false;
    }
    if (current instanceof TableScan || current instanceof Values) {
      return true;
    }
    if (current instanceof Filter) {
      final Filter filter = (Filter) current;
      return RexUtil.isDeterministic(filter.getCondition()) &&
              isDeterministicRel(filter.getInput());
    }
    if (current instanceof Project) {
      final Project project = (Project) current;
      for (RexNode expression : project.getProjects()) {
        if (!RexUtil.isDeterministic(expression)) {
          return false;
        }
      }
      return isDeterministicRel(project.getInput());
    }
    if (current instanceof Aggregate) {
      final Aggregate aggregate = (Aggregate) current;
      for (AggregateCall aggregateCall : aggregate.getAggCallList()) {
        if (!HeavyDBAggregateCallUtils.isDeterministic(aggregateCall)) {
          return false;
        }
      }
      return isDeterministicRel(aggregate.getInput());
    }
    if (current instanceof Join) {
      final Join join = (Join) current;
      return join.getHints().isEmpty() && join.getSystemFieldList().isEmpty() &&
              join.getVariablesSet().isEmpty() &&
              RexUtil.isDeterministic(join.getCondition()) &&
              isDeterministicRel(join.getLeft()) &&
              isDeterministicRel(join.getRight());
    }
    if (current instanceof MultiJoin) {
      final MultiJoin multiJoin = (MultiJoin) current;
      if ((multiJoin.getJoinFilter() != null &&
                  !RexUtil.isDeterministic(multiJoin.getJoinFilter())) ||
              (multiJoin.getPostJoinFilter() != null &&
                      !RexUtil.isDeterministic(multiJoin.getPostJoinFilter()))) {
        return false;
      }
      for (RexNode condition : multiJoin.getOuterJoinConditions()) {
        if (condition != null && !RexUtil.isDeterministic(condition)) {
          return false;
        }
      }
      return allFactorsDeterministic(multiJoin.getInputs());
    }
    return false;
  }

  private static Map<Integer, Set<Integer>> getUniqueColumns(
          RelMetadataQuery mq, FlattenedJoin flattened) {
    final Map<Integer, Set<Integer>> uniqueColumns = new HashMap<Integer, Set<Integer>>();
    for (int factor = 0; factor < flattened.factors.size(); ++factor) {
      final RelNode input = flattened.factors.get(factor);
      final Set<Integer> factorUniqueColumns = new HashSet<Integer>();
      for (int localRef = 0; localRef < input.getRowType().getFieldCount(); ++localRef) {
        try {
          if (areColumnsUnique(mq, input, ImmutableBitSet.of(localRef))) {
            factorUniqueColumns.add(localRef);
          }
        } catch (RuntimeException ex) {
          // Treat metadata failures as unknown uniqueness.
        }
      }
      uniqueColumns.put(factor, factorUniqueColumns);
    }
    return uniqueColumns;
  }

  private static boolean areColumnsUnique(
          RelMetadataQuery mq, RelNode rel, ImmutableBitSet columns) {
    final Boolean metadataUnique = mq.areColumnsUnique(rel, columns);
    if (metadataUnique != null && metadataUnique) {
      return true;
    }
    final RelNode current = unwrap(rel);
    if (current instanceof TableScan) {
      if (((TableScan) current).getTable().isKey(columns)) {
        return true;
      }
      final Table table = ((TableScan) current).getTable().unwrap(Table.class);
      return table != null && isKnownKey(table.getStatistic(), columns);
    }
    if (current instanceof Filter) {
      return areColumnsUnique(mq, ((Filter) current).getInput(), columns);
    }
    if (current instanceof Join) {
      final Join join = (Join) current;
      if (join.getJoinType() != JoinRelType.SEMI) {
        return false;
      }
      final int leftFieldCount = join.getLeft().getRowType().getFieldCount();
      for (int column : columns) {
        if (column < 0 || column >= leftFieldCount) {
          return false;
        }
      }
      return areColumnsUnique(mq, join.getLeft(), columns);
    }
    if (current instanceof Project) {
      final Project project = (Project) current;
      final List<Integer> childColumns = new ArrayList<Integer>();
      for (int column : columns) {
        final RexInputRef inputRef = column >= 0 && column < project.getProjects().size()
                ? asInputRef(project.getProjects().get(column))
                : null;
        if (inputRef == null) {
          return false;
        }
        childColumns.add(inputRef.getIndex());
      }
      return areColumnsUnique(mq, project.getInput(), ImmutableBitSet.of(childColumns));
    }
    return false;
  }

  private static boolean isKnownKey(
          org.apache.calcite.schema.Statistic statistic, ImmutableBitSet columns) {
    if (statistic == null) {
      return false;
    }
    if (statistic.isKey(columns)) {
      return true;
    }
    final List<ImmutableBitSet> keys = statistic.getKeys();
    if (keys == null) {
      return false;
    }
    for (ImmutableBitSet key : keys) {
      if (columns.contains(key)) {
        return true;
      }
    }
    return false;
  }

  private static void addUniqueKeysetSources(Map<ColumnKey, KeysetSource> keysetSources,
          Map<Integer, Set<Integer>> uniqueColumns,
          int factor,
          RelNode rel,
          ImmutableBitSet originFactors) {
    final Set<Integer> factorUniqueColumns = uniqueColumns.get(factor);
    if (factorUniqueColumns == null) {
      return;
    }
    for (Integer localRef : factorUniqueColumns) {
      keysetSources.put(new ColumnKey(factor, localRef),
              new KeysetSource(createKeysetSource(rel, localRef, true), 0, originFactors));
    }
  }

  private static void addDistinctKeysetSourcesForUniqueTargets(RelMetadataQuery mq,
          Map<ColumnKey, KeysetSource> keysetSources,
          Map<Integer, Set<Integer>> uniqueColumns,
          List<KeysetEdge> edges,
          int factor,
          RelNode rel,
          ImmutableBitSet originFactors) {
    for (KeysetEdge edge : edges) {
      if (edge.sourceFactor != factor ||
              !isKnownUnique(uniqueColumns, edge.targetFactor, edge.targetKey) ||
              isKnownUnique(uniqueColumns, factor, edge.sourceKey)) {
        continue;
      }
      final ColumnKey source = new ColumnKey(factor, edge.sourceKey);
      if (keysetSources.containsKey(source)) {
        continue;
      }
      if (!isMaterializableReduction(mq, rel)) {
        continue;
      }
      final RelNode distinctKeyset = createDistinctKeysetSource(rel, edge.sourceKey);
      if (!isMaterializableReduction(mq, distinctKeyset)) {
        continue;
      }
      keysetSources.put(source,
              new KeysetSource(distinctKeyset, 0, originFactors));
    }
  }

  private static boolean isKnownUnique(
          Map<Integer, Set<Integer>> uniqueColumns, int factor, int localRef) {
    final Set<Integer> factorUniqueColumns = uniqueColumns.get(factor);
    return factorUniqueColumns != null && factorUniqueColumns.contains(localRef);
  }

  private static RelNode createKeysetSource(
          RelNode source, int sourceKey, boolean sourceKeyUnique) {
    return sourceKeyUnique ? createKeyProject(source, sourceKey)
                           : createDistinctKeysetSource(source, sourceKey);
  }

  private static RelNode createKeyProject(RelNode source, int sourceKey) {
    final org.apache.calcite.tools.RelBuilder relBuilder =
            RelFactories.LOGICAL_BUILDER.create(source.getCluster(), null);
    relBuilder.push(source);
    relBuilder.project(relBuilder.field(sourceKey));
    return relBuilder.build();
  }

  private static RelNode createDistinctKeysetSource(RelNode source, int sourceKey) {
    final org.apache.calcite.tools.RelBuilder relBuilder =
            RelFactories.LOGICAL_BUILDER.create(source.getCluster(), null);
    relBuilder.push(createKeyProject(source, sourceKey));
    relBuilder.aggregate(relBuilder.groupKey(0));
    return relBuilder.build();
  }

  private static boolean isMaterializableReduction(RelMetadataQuery mq, RelNode rel) {
    try {
      final Double rowCount = mq.getRowCount(rel);
      return rowCount != null && rowCount >= 0 &&
              rowCount.doubleValue() <= MAX_MATERIALIZED_KEYSET_REDUCTION_ROWS;
    } catch (RuntimeException ex) {
      return false;
    }
  }

  // An equality SEMI on a unique target key returns at most one row per
  // distinct non-null build key. Neither a small estimate on an unrelated
  // column nor uniqueness of some other target column establishes this.
  private static boolean hasBoundedKeyDomain(RelMetadataQuery mq, KeysetSource source) {
    try {
      final Double maxRows = mq.getMaxRowCount(source.rel);
      if (maxRows != null && maxRows >= 0
              && maxRows <= MAX_MATERIALIZED_KEYSET_REDUCTION_ROWS) {
        return true;
      }
      return mq.getPulledUpPredicates(source.rel).constantMap.containsKey(
              source.rel.getCluster().getRexBuilder().makeInputRef(source.rel, source.key));
    } catch (RuntimeException ex) {
      return false;
    }
  }

  private static RelNode createFilteredUniqueMaterializationBarrier(
          RelMetadataQuery mq, RelNode rel, Set<Integer> uniqueColumns) {
    if (uniqueColumns == null || uniqueColumns.isEmpty() || !containsFilter(unwrap(rel)) ||
            containsJoinLikeNode(unwrap(rel)) ||
            rowCount(mq, rel) < MIN_LOCAL_FILTERED_REDUCE_ROWS) {
      return rel;
    }
    return materializeUniqueRows(mq, rel, uniqueColumns);
  }

  private static RelNode createJoinReducedUniqueMaterializationBarrier(
          RelMetadataQuery mq, RelNode rel, boolean fits, Set<Integer> uniqueColumns) {
    if (!areColumnsUnique(mq,
                rel,
                ImmutableBitSet.range(0, rel.getRowType().getFieldCount()))) {
      return rel;
    }
    if (!fits) {
      return null;
    }
    return materializeUniqueRows(mq, rel, uniqueColumns);
  }

  private static RelNode materializeUniqueRows(
          RelMetadataQuery mq, RelNode rel, Set<Integer> uniqueColumns) {
    final List<RelDataTypeField> fields = rel.getRowType().getFieldList();
    if (fields.stream().allMatch(
                field -> SqlTypeName.INT_TYPES.contains(field.getType().getSqlTypeName()))) {
      return LogicalAggregate.create(rel, ImmutableList.of(),
              ImmutableBitSet.range(fields.size()), null, ImmutableList.of());
    }
    // The executor needs a scheduled build, not a DISTINCT on its payload.
    // Group by one proven integral key; there is exactly one payload per
    // surviving group, even if that payload is NULL.
    int key = -1;
    for (RelDataTypeField field : fields) {
      final SqlTypeName type = field.getType().getSqlTypeName();
      if (key < 0 && uniqueColumns.contains(field.getIndex())
              && SqlTypeName.INT_TYPES.contains(type)) {
        key = field.getIndex();
      }
      if (!SqlTypeName.NUMERIC_TYPES.contains(type) && !SqlTypeName.DATETIME_TYPES.contains(type)
              && type != SqlTypeName.BOOLEAN && !(SqlTypeName.CHAR_TYPES.contains(type)
                      && isDictionaryEncodedString(mq, rel, field.getIndex()))) {
        return null;
      }
    }
    if (key < 0) {
      return null;
    }
    final List<AggregateCall> calls = new ArrayList<>();
    final List<Integer> ordinals = new ArrayList<>();
    for (RelDataTypeField field : fields) {
      if (field.getIndex() == key) {
        ordinals.add(0);
      } else {
        calls.add(AggregateCall.create(SqlStdOperatorTable.ANY_VALUE, false,
                ImmutableList.of(field.getIndex()), 1, rel, field.getType(), field.getName()));
        ordinals.add(calls.size());
      }
    }
    final RelNode grouped = LogicalAggregate.create(
            rel, ImmutableList.of(), ImmutableBitSet.of(key), null, calls);
    final org.apache.calcite.tools.RelBuilder builder =
            RelFactories.LOGICAL_BUILDER.create(rel.getCluster(), null);
    builder.push(grouped);
    return builder.project(builder.fields(ordinals), rel.getRowType().getFieldNames()).build();
  }

  // Calcite exposes both dictionary ids and variable-length text as VARCHAR.
  private static boolean isDictionaryEncodedString(RelMetadataQuery mq, RelNode rel, int field) {
    try {
      final RelColumnOrigin origin = mq.getColumnOrigin(rel, field);
      if (origin == null || origin.isDerived()) {
        return false;
      }
      final HeavyDBTable table = origin.getOriginTable().unwrap(HeavyDBTable.class);
      return table != null && table.isDictionaryEncodedString(origin.getOriginColumnOrdinal());
    } catch (RuntimeException ex) {
      return false;
    }
  }

  private static boolean isWorthReducing(RelMetadataQuery mq,
          FlattenedJoin flattened,
          int sourceFactor,
          int targetFactor,
          Set<Integer> localSeedFactors,
          boolean targetKeyUnique,
          KeysetSource source) {
    final RelNode target = flattened.factors.get(targetFactor);
    final double rowCount = rowCount(mq, target);
    final double maxTargetRows = localSeedFactors.contains(sourceFactor)
            ? MAX_SEED_REDUCIBLE_TARGET_ROWS
            : MAX_REDUCIBLE_TARGET_ROWS;
    if (containsJoinLikeNode(unwrap(target))) {
      return false;
    }
    // Keep the scan-cost cutoff for known large tables. An unknown scan can
    // still serve a reduction whose surviving rows have an independent bound.
    if (Double.isFinite(rowCount) ? rowCount > maxTargetRows
            : !(targetKeyUnique && hasBoundedKeyDomain(mq, source))) {
      return false;
    }
    return !localSeedFactors.contains(targetFactor) ||
            rowCount >= MIN_LOCAL_FILTERED_REDUCE_ROWS;
  }

  private static double rowCount(RelMetadataQuery mq, RelNode rel) {
    final double baseRows = maxBaseTableRowCount(rel);
    if (baseRows != Double.POSITIVE_INFINITY) {
      return baseRows;
    }
    try {
      final Double rowCount = mq.getRowCount(rel);
      return rowCount == null ? Double.POSITIVE_INFINITY : rowCount.doubleValue();
    } catch (RuntimeException ex) {
      return Double.POSITIVE_INFINITY;
    }
  }

  private static double maxBaseTableRowCount(RelNode rel) {
    final RelNode current = unwrap(rel);
    if (current instanceof TableScan) {
      final double relOptRows = ((TableScan) current).getTable().getRowCount();
      if (!Double.isNaN(relOptRows) && !Double.isInfinite(relOptRows) &&
              relOptRows >= 0.0) {
        return relOptRows;
      }
      final HeavyDBTable heavyDBTable =
              ((TableScan) current).getTable().unwrap(HeavyDBTable.class);
      if (heavyDBTable != null && heavyDBTable.getRowCountEstimate() != null) {
        return heavyDBTable.getRowCountEstimate().doubleValue();
      }
      final Table table = ((TableScan) current).getTable().unwrap(Table.class);
      if (table != null && table.getStatistic().getRowCount() != null &&
              !Double.isInfinite(table.getStatistic().getRowCount().doubleValue())) {
        return table.getStatistic().getRowCount().doubleValue();
      }
      final Double cachedRows =
              HeavyDBTable.getRowCountEstimate(((TableScan) current).getTable().getQualifiedName());
      if (cachedRows != null) {
        return cachedRows.doubleValue();
      }
      return Double.POSITIVE_INFINITY;
    }
    double rows = -1.0;
    for (RelNode input : current.getInputs()) {
      final double inputRows = maxBaseTableRowCount(input);
      if (inputRows != Double.POSITIVE_INFINITY) {
        rows = Math.max(rows, inputRows);
      }
    }
    return rows < 0.0 ? Double.POSITIVE_INFINITY : rows;
  }

  private static List<KeysetEdge> getKeysetEdges(
          FlattenedJoin flattened, List<JoinCondition> conditions) {
    final EqualityClasses equalityClasses = new EqualityClasses();
    // Prefer an explicit equality for the one unmaterialized driving
    // reduction: a transitive edge cannot justify removing its seed join.
    final Set<KeysetEdge> edges = new LinkedHashSet<>();
    for (JoinCondition condition : conditions) {
      final EqualityPair pair = equalityPairFromCondition(flattened, condition);
      if (pair != null) {
        edges.add(new KeysetEdge(pair.left.factor, pair.right.factor, pair.left.key, pair.right.key));
        edges.add(new KeysetEdge(pair.right.factor, pair.left.factor, pair.right.key, pair.left.key));
        equalityClasses.union(pair.left, pair.right);
      }
    }

    for (Set<ColumnKey> columns : equalityClasses.groups()) {
      for (ColumnKey source : columns) {
        for (ColumnKey target : columns) {
          if (source.factor == target.factor) {
            continue;
          }
          edges.add(new KeysetEdge(source.factor, target.factor, source.key, target.key));
        }
      }
    }
    return new ArrayList<>(edges);
  }

  private static RelNode createReducedTarget(RexBuilder rexBuilder,
          RelNode target,
          int targetKey,
          RelNode source,
          int sourceKey) {
    final RexNode joinCondition = RelOptUtil.createEquiJoinCondition(target,
            ImmutableList.of(targetKey),
            source,
            ImmutableList.of(sourceKey),
            rexBuilder);
    return LogicalJoin.create(target,
            source,
            ImmutableList.of(),
            joinCondition,
            ImmutableSet.<CorrelationId>of(),
            JoinRelType.SEMI);
  }

  private static ImmutableBitSet getProjectPrunableSeedFactors(FlattenedJoin flattened,
          List<JoinCondition> conditions,
          ImmutableBitSet projectRefs,
          Map<Integer, Set<Integer>> uniqueColumns,
          Set<Integer> localSeedFactors,
          Set<KeysetEdge> coveredReductionEdges) {
    final ImmutableBitSet.Builder pruned = ImmutableBitSet.builder();
    for (Integer factor : localSeedFactors) {
      if (projectRefs.intersects(factorRefs(flattened, factor))) {
        continue;
      }
      if (canRemoveSeedFactor(
                  flattened, conditions, uniqueColumns, factor, coveredReductionEdges)) {
        pruned.set(factor);
      }
    }
    return pruned.build();
  }

  private static boolean canRemoveSeedFactor(FlattenedJoin flattened,
          List<JoinCondition> conditions,
          Map<Integer, Set<Integer>> uniqueColumns,
          int factor,
          Set<KeysetEdge> coveredReductionEdges) {
    int connectedFactor = -1;
    int connectingConditionCount = 0;
    for (JoinCondition condition : conditions) {
      if (!condition.factors.get(factor)) {
        continue;
      }
      if (condition.factors.cardinality() == 1) {
        continue;
      }
      ++connectingConditionCount;
      final EqualityPair pair = equalityPairFromCondition(flattened, condition);
      if (pair == null) {
        return false;
      }
      final int otherFactor = pair.left.factor == factor ? pair.right.factor
                                                          : pair.left.factor;
      final int seedKey = pair.left.factor == factor ? pair.left.key : pair.right.key;
      if (!isKnownUnique(uniqueColumns, factor, seedKey)) {
        return false;
      }
      if (connectedFactor < 0) {
        connectedFactor = otherFactor;
      } else if (connectedFactor != otherFactor) {
        return false;
      }
      if (pair.left.factor == factor) {
        if (!coveredReductionEdges.contains(new KeysetEdge(
                    pair.left.factor, pair.right.factor, pair.left.key, pair.right.key))) {
          return false;
        }
      } else if (pair.right.factor == factor) {
        if (!coveredReductionEdges.contains(new KeysetEdge(
                    pair.right.factor, pair.left.factor, pair.right.key, pair.left.key))) {
          return false;
        }
      }
    }
    // Per-column semijoins preserve each key domain independently, not the
    // correlation between two keys from the same source row. Removing the source is
    // therefore exact only for a single connecting equality. A multi-column removal
    // requires one composite-key semijoin, which this rule does not build yet.
    return connectedFactor >= 0 && connectingConditionCount == 1;
  }

  private static ImmutableBitSet factorRefs(FlattenedJoin flattened, int factor) {
    return ImmutableBitSet.range(flattened.factorStarts.get(factor),
            flattened.factorStarts.get(factor) +
                    flattened.factors.get(factor).getRowType().getFieldCount());
  }

  private static List<JoinCondition> pruneConditionsForRemovedFactors(
          List<JoinCondition> conditions, ImmutableBitSet prunedFactors) {
    if (prunedFactors.isEmpty()) {
      return conditions;
    }
    final List<JoinCondition> remaining = new ArrayList<JoinCondition>();
    for (JoinCondition condition : conditions) {
      if (!condition.factors.intersects(prunedFactors)) {
        remaining.add(condition);
      }
    }
    return remaining;
  }

  private static List<JoinCondition> removeAppliedLocalConditions(
          List<JoinCondition> conditions, Set<Integer> locallyFilteredFactors) {
    final List<JoinCondition> remaining = new ArrayList<JoinCondition>();
    for (JoinCondition condition : conditions) {
      if (condition.factors.cardinality() == 1 &&
              locallyFilteredFactors.contains(condition.factors.nextSetBit(0))) {
        continue;
      }
      remaining.add(condition);
    }
    return remaining;
  }

  private static JoinPlan rebuildJoinTree(RelMetadataQuery mq,
          RexBuilder rexBuilder,
          FlattenedJoin flattened,
          List<RelNode> factors,
          List<JoinCondition> sourceConditions,
          Map<Integer, Set<Integer>> uniqueColumns,
          ImmutableBitSet prunedFactors,
          Set<Integer> localSeedFactors,
          List<Integer> joinOrder) {
    final List<JoinCondition> remainingConditions =
            new ArrayList<JoinCondition>(sourceConditions);
    if (joinOrder.isEmpty()) {
      return null;
    }
    JoinPlan current = createLeafPlan(flattened, factors, joinOrder.get(0));
    for (int orderIdx = 1; orderIdx < joinOrder.size(); ++orderIdx) {
      final int factor = joinOrder.get(orderIdx);
      current = addFactorToPlan(rexBuilder,
              current,
              createLeafPlan(flattened, factors, factor),
              removeReadyConditions(remainingConditions,
                      current.factors.rebuild().set(factor).build()));
    }
    if (!remainingConditions.isEmpty()) {
      final RexNode condition =
              RexUtil.composeConjunction(
                      rexBuilder, JoinCondition.nodes(remainingConditions))
                      .accept(new RexPermuteInputsShuttle(current.mapping, current.rel));
      current = new JoinPlan(RelFactories.LOGICAL_BUILDER
                                     .create(current.rel.getCluster(), null)
                                     .push(current.rel)
                                     .filter(condition)
                                     .build(),
              current.mapping,
              current.factors);
    }
    return current;
  }

  private static List<Integer> chooseJoinOrder(RelMetadataQuery mq,
          FlattenedJoin flattened,
          List<JoinCondition> conditions,
          Map<Integer, Set<Integer>> uniqueColumns,
          ImmutableBitSet prunedFactors,
          Set<Integer> localSeedFactors,
          Integer drivingReduction) {
    final List<Integer> order = new ArrayList<Integer>();
    final BitSet remaining = new BitSet(flattened.factors.size());
    remaining.set(0, flattened.factors.size());
    for (int factor : prunedFactors) {
      remaining.clear(factor);
    }
    int seed = -1;
    double seedRows = -1.0;
    for (int factor = remaining.nextSetBit(0);
            factor >= 0;
            factor = remaining.nextSetBit(factor + 1)) {
      if (drivingReduction != null && factor == drivingReduction) {
        seed = factor;
        break;
      }
      final double rows = rowCount(mq, flattened.factors.get(factor));
      if (seed < 0 || rows > seedRows) {
        seed = factor;
        seedRows = rows;
      }
    }
    if (seed < 0) {
      return order;
    }
    final ImmutableBitSet.Builder joinedBuilder = ImmutableBitSet.builder();
    joinedBuilder.set(seed);
    ImmutableBitSet joined = joinedBuilder.build();
    remaining.clear(seed);
    order.add(seed);

    while (!remaining.isEmpty()) {
      int best = -1;
      double bestRows = Double.POSITIVE_INFINITY;
      boolean bestLocalSeed = false;
      boolean bestUniqueLookup = false;
      for (int factor = remaining.nextSetBit(0);
              factor >= 0;
              factor = remaining.nextSetBit(factor + 1)) {
        if (!hasConnectingCondition(joined, factor, conditions)) {
          continue;
        }
        final double rows = rowCount(mq, flattened.factors.get(factor));
        final boolean localSeed = localSeedFactors.contains(factor);
        final boolean uniqueLookup = hasUniqueLookupCondition(
                flattened, joined, factor, conditions, uniqueColumns);
        if (best < 0 || (localSeed && !bestLocalSeed) ||
                (localSeed == bestLocalSeed && uniqueLookup && !bestUniqueLookup) ||
                (localSeed == bestLocalSeed && uniqueLookup == bestUniqueLookup &&
                        rows < bestRows)) {
          best = factor;
          bestRows = rows;
          bestLocalSeed = localSeed;
          bestUniqueLookup = uniqueLookup;
        }
      }
      if (best < 0) {
        for (int factor = remaining.nextSetBit(0);
                factor >= 0;
                factor = remaining.nextSetBit(factor + 1)) {
          final double rows = rowCount(mq, flattened.factors.get(factor));
          if (best < 0 || rows < bestRows) {
            best = factor;
            bestRows = rows;
          }
        }
      }
      order.add(best);
      remaining.clear(best);
      joined = joined.rebuild().set(best).build();
    }
    return order;
  }

  private static boolean isIdentityJoinOrder(
          List<Integer> joinOrder, ImmutableBitSet prunedFactors) {
    int orderIdx = 0;
    for (Integer factor : joinOrder) {
      while (prunedFactors.get(orderIdx)) {
        ++orderIdx;
      }
      if (factor != orderIdx) {
        return false;
      }
      ++orderIdx;
    }
    return true;
  }

  private static boolean hasConnectingCondition(
          ImmutableBitSet joined, int factor, List<JoinCondition> conditions) {
    final ImmutableBitSet available = joined.set(factor);
    for (JoinCondition condition : conditions) {
      if (connectsAvailableFactors(condition.factors, factor, available)) {
        return true;
      }
    }
    return false;
  }

  static boolean connectsAvailableFactors(ImmutableBitSet predicate, int next,
          ImmutableBitSet available) {
    return predicate.get(next) && predicate.cardinality() > 1 && available.contains(predicate);
  }

  private static boolean hasUniqueLookupCondition(FlattenedJoin flattened,
          ImmutableBitSet joined,
          int factor,
          List<JoinCondition> conditions,
          Map<Integer, Set<Integer>> uniqueColumns) {
    for (JoinCondition condition : conditions) {
      if (!condition.factors.get(factor) || !condition.factors.intersects(joined)) {
        continue;
      }
      final EqualityPair pair = equalityPairFromCondition(flattened, condition);
      if (pair == null) {
        continue;
      }
      if (pair.left.factor == factor && joined.get(pair.right.factor) &&
              isKnownUnique(uniqueColumns, factor, pair.left.key)) {
        return true;
      }
      if (pair.right.factor == factor && joined.get(pair.left.factor) &&
              isKnownUnique(uniqueColumns, factor, pair.right.key)) {
        return true;
      }
    }
    return false;
  }

  private static RelNode createTopProject(JoinPlan plan, org.apache.calcite.rel.type.RelDataType rowType) {
    final org.apache.calcite.tools.RelBuilder relBuilder =
            RelFactories.LOGICAL_BUILDER.create(plan.rel.getCluster(), null);
    relBuilder.push(plan.rel);
    final List<RexNode> projects = relBuilder.fields(plan.mapping);
    relBuilder.build();
    return new LogicalProject(plan.rel.getCluster(),
            plan.rel.getCluster().traitSetOf(Convention.NONE),
            ImmutableList.of(),
            plan.rel,
            projects,
            rowType);
  }

  private static RelNode createParentProject(JoinPlan plan, Project parentProject) {
    final RexPermuteInputsShuttle shuttle =
            RexPermuteInputsShuttle.of(plan.mapping);
    final List<RexNode> projects = new ArrayList<RexNode>();
    for (RexNode project : parentProject.getProjects()) {
      projects.add(project.accept(shuttle));
    }
    return parentProject.copy(parentProject.getTraitSet(),
            plan.rel,
            projects,
            parentProject.getRowType());
  }

  private static JoinPlan addFactorToPlan(RexBuilder rexBuilder,
          JoinPlan current,
          JoinPlan right,
          List<RexNode> readyConditions) {
    final ImmutableBitSet newFactors =
            current.factors.rebuild().addAll(right.factors).build();
    final Mappings.TargetMapping combinedMapping =
            Mappings.merge(current.mapping,
                    Mappings.offsetTarget(
                            right.mapping, current.rel.getRowType().getFieldCount()));
    final RexNode condition =
            RexUtil.composeConjunction(rexBuilder, readyConditions)
                    .accept(new RexPermuteInputsShuttle(combinedMapping,
                            current.rel,
                            right.rel));
    final RelNode join = LogicalJoin.create(current.rel,
            right.rel,
            ImmutableList.of(),
            condition,
            ImmutableSet.<CorrelationId>of(),
            JoinRelType.INNER);
    return new JoinPlan(join, combinedMapping, newFactors);
  }

  private static JoinPlan createLeafPlan(
          FlattenedJoin flattened, List<RelNode> factors, int factor) {
    final int factorFieldCount = factors.get(factor).getRowType().getFieldCount();
    final Mappings.TargetMapping mapping = Mappings.offsetSource(
            Mappings.createIdentity(factorFieldCount),
            flattened.factorStarts.get(factor),
            flattened.nextStart);
    return new JoinPlan(factors.get(factor), mapping, ImmutableBitSet.of(factor));
  }

  private static List<RexNode> removeReadyConditions(
          List<JoinCondition> conditions, ImmutableBitSet joinedFactors) {
    final List<RexNode> readyConditions = new ArrayList<RexNode>();
    final Iterator<JoinCondition> iterator = conditions.iterator();
    while (iterator.hasNext()) {
      final JoinCondition condition = iterator.next();
      if (joinedFactors.contains(condition.factors)) {
        readyConditions.add(condition.node);
        iterator.remove();
      }
    }
    return readyConditions;
  }

  private static EqualityPair equalityPairFromCondition(
          FlattenedJoin flattened, JoinCondition condition) {
    if (condition.factors.cardinality() != 2 || condition.node.getKind() != SqlKind.EQUALS ||
            !(condition.node instanceof RexCall)) {
      return null;
    }
    final List<RexNode> operands = ((RexCall) condition.node).getOperands();
    if (operands.size() != 2) {
      return null;
    }
    final RexInputRef leftRef = asInputRef(operands.get(0));
    final RexInputRef rightRef = asInputRef(operands.get(1));
    if (leftRef == null || rightRef == null) {
      return null;
    }
    final Integer leftFactor = factorForRef(flattened, leftRef.getIndex());
    final Integer rightFactor = factorForRef(flattened, rightRef.getIndex());
    if (leftFactor == null || rightFactor == null || leftFactor.equals(rightFactor)) {
      return null;
    }
    return new EqualityPair(
            new ColumnKey(leftFactor,
                    leftRef.getIndex() - flattened.factorStarts.get(leftFactor)),
            new ColumnKey(rightFactor,
                    rightRef.getIndex() - flattened.factorStarts.get(rightFactor)));
  }

  private static Integer factorForRef(FlattenedJoin flattened, int ref) {
    for (int factor = 0; factor < flattened.factors.size(); ++factor) {
      final int start = flattened.factorStarts.get(factor);
      final int end = start + flattened.factors.get(factor).getRowType().getFieldCount();
      if (ref >= start && ref < end) {
        return factor;
      }
    }
    return null;
  }

  private static RexInputRef asInputRef(RexNode node) {
    return node instanceof RexInputRef ? (RexInputRef) node : null;
  }

  private static RelNode unwrap(RelNode rel) {
    if (rel instanceof HepRelVertex) {
      return unwrap(((HepRelVertex) rel).getCurrentRel());
    }
    return rel;
  }

  private static class FlattenedJoin {
    final List<RelNode> factors = new ArrayList<RelNode>();
    final List<Integer> factorStarts = new ArrayList<Integer>();
    final List<RexNode> conditions = new ArrayList<RexNode>();
    int[] outputToGlobal;
    int nextStart;
  }

  private static class JoinPlan {
    final RelNode rel;
    final Mappings.TargetMapping mapping;
    final ImmutableBitSet factors;

    JoinPlan(RelNode rel, Mappings.TargetMapping mapping, ImmutableBitSet factors) {
      this.rel = rel;
      this.mapping = mapping;
      this.factors = factors;
    }
  }

  private static class JoinCondition {
    final RexNode node;
    final ImmutableBitSet factors;

    JoinCondition(RexNode node, ImmutableBitSet factors) {
      this.node = node;
      this.factors = factors;
    }

    static List<RexNode> nodes(List<JoinCondition> conditions) {
      final List<RexNode> nodes = new ArrayList<RexNode>();
      for (JoinCondition condition : conditions) {
        nodes.add(condition.node);
      }
      return nodes;
    }
  }

  private static class EqualityPair {
    final ColumnKey left;
    final ColumnKey right;

    EqualityPair(ColumnKey left, ColumnKey right) {
      this.left = left;
      this.right = right;
    }
  }

  private static class EqualityClasses {
    final Map<ColumnKey, ColumnKey> parent = new HashMap<ColumnKey, ColumnKey>();

    void union(ColumnKey left, ColumnKey right) {
      final ColumnKey leftRoot = find(left);
      final ColumnKey rightRoot = find(right);
      if (!leftRoot.equals(rightRoot)) {
        parent.put(rightRoot, leftRoot);
      }
    }

    ColumnKey find(ColumnKey key) {
      ColumnKey current = parent.get(key);
      if (current == null) {
        parent.put(key, key);
        return key;
      }
      if (!current.equals(key)) {
        current = find(current);
        parent.put(key, current);
      }
      return current;
    }

    Set<Set<ColumnKey>> groups() {
      final Map<ColumnKey, Set<ColumnKey>> grouped =
              new HashMap<ColumnKey, Set<ColumnKey>>();
      for (ColumnKey key : new HashSet<ColumnKey>(parent.keySet())) {
        grouped.computeIfAbsent(find(key), ignored -> new HashSet<ColumnKey>())
                .add(key);
      }
      return new HashSet<Set<ColumnKey>>(grouped.values());
    }
  }

  private static class KeysetEdge {
    final int sourceFactor;
    final int targetFactor;
    final int sourceKey;
    final int targetKey;

    KeysetEdge(int sourceFactor, int targetFactor, int sourceKey, int targetKey) {
      this.sourceFactor = sourceFactor;
      this.targetFactor = targetFactor;
      this.sourceKey = sourceKey;
      this.targetKey = targetKey;
    }

    @Override
    public boolean equals(Object other) {
      if (!(other instanceof KeysetEdge)) {
        return false;
      }
      final KeysetEdge that = (KeysetEdge) other;
      return sourceFactor == that.sourceFactor && targetFactor == that.targetFactor &&
              sourceKey == that.sourceKey && targetKey == that.targetKey;
    }

    @Override
    public int hashCode() {
      int result = sourceFactor;
      result = 31 * result + targetFactor;
      result = 31 * result + sourceKey;
      result = 31 * result + targetKey;
      return result;
    }
  }

  private static class ColumnKey {
    final int factor;
    final int key;

    ColumnKey(int factor, int key) {
      this.factor = factor;
      this.key = key;
    }

    @Override
    public boolean equals(Object other) {
      if (!(other instanceof ColumnKey)) {
        return false;
      }
      final ColumnKey that = (ColumnKey) other;
      return factor == that.factor && key == that.key;
    }

    @Override
    public int hashCode() {
      return 31 * factor + key;
    }
  }

  private static class KeysetSource {
    final RelNode rel;
    final int key;
    final ImmutableBitSet originFactors;

    KeysetSource(RelNode rel, int key, ImmutableBitSet originFactors) {
      this.rel = rel;
      this.key = key;
      this.originFactors = originFactors;
    }
  }
}
