/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.parser;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import org.apache.calcite.plan.RelOptRule;
import org.apache.calcite.plan.RelOptRuleCall;
import org.apache.calcite.plan.hep.HepRelVertex;
import org.apache.calcite.rel.RelCollations;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.core.AggregateCall;
import org.apache.calcite.rel.core.Project;
import org.apache.calcite.rel.core.RelFactories;
import org.apache.calcite.rel.logical.LogicalAggregate;
import org.apache.calcite.rel.logical.LogicalProject;
import org.apache.calcite.rel.type.RelDataType;
import org.apache.calcite.rex.RexInputRef;
import org.apache.calcite.rex.RexNode;
import org.apache.calcite.rex.RexOver;
import org.apache.calcite.rex.RexShuttle;
import org.apache.calcite.rex.RexSubQuery;
import org.apache.calcite.sql.fun.SqlStdOperatorTable;
import org.apache.calcite.sql.type.SqlTypeName;
import org.apache.calcite.tools.RelBuilder;

/**
 * Expands ST_Extent(g) aggregate calls into the primitive aggregate
 * machinery: the grouped-aggregate buffer cannot carry variable-length
 * results, but an extent is a fixed-shape envelope over four scalar
 * reductions. Each ST_Extent(g) becomes
 *
 *   Project  -> ST_MakeEnvelope(xmin, ymin, xmax, ymax)  (fused w/ parent)
 *   Aggregate-> MIN(xmin_of_g), MIN(ymin_of_g), MAX(xmax_of_g), MAX(ymax_of_g)
 *   Project  -> ST_XMin(g), ST_YMin(g), ST_XMax(g), ST_YMax(g)
 *
 * Two structural requirements drive the shape:
 *
 * 1. The accessor project must merge INTO the aggregate's input project
 *    (the standard sql2rel shape puts group keys and agg args in a
 *    project over the scan). Stacking a second project binds the
 *    accessor's geo operand to a projected field — geospatial columns in
 *    intermediate results are unsupported and abort in
 *    codegenFixedLengthColVar.
 *
 * 2. The ST_MakeEnvelope must be fused into the PARENT project's exprs,
 *    not emitted as a new project layer. A separate project outputting
 *    geo is not coalesced into its parent (first rex isn't a bare input),
 *    so consumers bind to a temp-table geo ColumnVar — same abort. The
 *    fused form is exactly what sql2rel emits for hand-written
 *    ST_MakeEnvelope(MIN(ST_XMin(g)),...), which codegen handles.
 *
 * Companion rule STExtentBareRule covers aggregates with no project
 * parent (e.g. bare SELECT ... GROUP BY, Sort over aggregate). Its
 * inserted envelope project can stack under an expression project; the
 * planner program also carries CoreRules.PROJECT_MERGE so that pair
 * collapses to this same fused shape regardless of fire order.
 */
public class STExtentRule extends RelOptRule {
  public STExtentRule() {
    super(operand(LogicalProject.class,
            operand(LogicalAggregate.class, any())),
            RelFactories.LOGICAL_BUILDER,
            "STExtentRule");
  }

  @Override
  public void onMatch(RelOptRuleCall call) {
    final LogicalProject top = call.rel(0);
    final LogicalAggregate agg = call.rel(1);
    final List<AggregateCall> origCalls = agg.getAggCallList();

    if (!STExtentCommon.hasSupportedExtentCall(origCalls)
            || agg.getGroupType()
                    != org.apache.calcite.rel.core.Aggregate.Group.SIMPLE) {
      return;
    }
    // The parent project is rewritten with a rex shuttle that substitutes
    // extent-field refs; window/subquery shapes are out of scope.
    for (RexNode r : top.getProjects()) {
      if (r instanceof RexOver || r instanceof RexSubQuery) {
        return;
      }
    }

    final RelBuilder b = call.builder();
    final int groupCount = agg.getGroupCount();

    // Inner accessor project: merged through the aggregate's input
    // project so accessor operands bind to physical columns.
    final STExtentCommon.InnerSpec inner =
            STExtentCommon.buildInnerProject(b, agg, origCalls);
    b.push(inner.base);
    b.project(inner.exprs, inner.names);
    final List<int[]> extentFieldIdx = inner.extentFieldIdx;

    // New aggregate: same group set; each extent call becomes four scalar
    // reductions (MIN xmin, MIN ymin, MAX xmax, MAX ymax).
    final RelDataType dbl = b.getTypeFactory().createTypeWithNullability(
            b.getTypeFactory().createSqlType(SqlTypeName.DOUBLE), true);
    final List<AggregateCall> newCalls =
            STExtentCommon.buildAggCalls(origCalls, extentFieldIdx, dbl);
    b.aggregate(b.groupKey(agg.getGroupSet()), newCalls);

    // Field map from old aggregate output ordinals to new aggregate output
    // ordinals: group fields keep their indices; non-extent calls take one
    // field each; extent calls take four (xmin, ymin, xmax, ymax).
    final RelDataType newAggRowType = b.peek().getRowType();
    final int[] remap = new int[groupCount + origCalls.size()];
    for (int g = 0; g < groupCount; g++) {
      remap[g] = g;
    }
    int aggField = groupCount;
    for (int ci = 0; ci < origCalls.size(); ci++) {
      remap[groupCount + ci] = aggField;
      aggField += extentFieldIdx.get(ci) == null ? 1 : 4;
    }

    // Fused outer project: rewrite the original parent project's exprs,
    // substituting refs to extent-call outputs with ST_MakeEnvelope over
    // the four new aggregate fields. Group fields and non-extent outputs
    // become refs at their remapped ordinals.
    final List<RexNode> outProjs = new ArrayList<>();
    final RexShuttle shuttle = new RexShuttle() {
      @Override
      public RexNode visitInputRef(RexInputRef ref) {
        final int idx = ref.getIndex();
        if (idx < groupCount) {
          return ref;
        }
        final int ci = idx - groupCount;
        if (extentFieldIdx.get(ci) == null) {
          return b.getRexBuilder().makeInputRef(
                  newAggRowType.getFieldList().get(remap[idx]).getType(),
                  remap[idx]);
        }
        final int base = remap[idx];
        return b.getRexBuilder().makeCall(new HeavyDBSqlOperatorTable.ST_MakeEnvelope(),
                b.getRexBuilder().makeInputRef(
                        newAggRowType.getFieldList().get(base).getType(), base),
                b.getRexBuilder().makeInputRef(
                        newAggRowType.getFieldList().get(base + 1).getType(), base + 1),
                b.getRexBuilder().makeInputRef(
                        newAggRowType.getFieldList().get(base + 2).getType(), base + 2),
                b.getRexBuilder().makeInputRef(
                        newAggRowType.getFieldList().get(base + 3).getType(), base + 3));
      }
    };
    for (RexNode r : top.getProjects()) {
      outProjs.add(shuttle.apply(r));
    }
    b.project(outProjs, top.getRowType().getFieldNames());
    call.transformTo(b.build());
  }
}

/**
 * Shared expansion pieces for STExtentRule (project-parented aggregates)
 * and STExtentBareRule (aggregate as root or under non-project parents).
 */
final class STExtentCommon {
  private STExtentCommon() {}

  static boolean isExtentCall(AggregateCall c) {
    return "ST_Extent".equalsIgnoreCase(c.getAggregation().getName());
  }

  static boolean hasSupportedExtentCall(List<AggregateCall> calls) {
    boolean any = false;
    for (AggregateCall c : calls) {
      if (!isExtentCall(c)) {
        continue;
      }
      any = true;
      if (c.isDistinct() || c.getArgList().size() != 1 || c.hasFilter()) {
        return false;
      }
    }
    return any;
  }

  static final class InnerSpec {
    RelNode base;
    List<RexNode> exprs;
    List<String> names;
    List<int[]> extentFieldIdx;
  }

  /**
   * Builds the inner accessor project over the aggregate input. When the
   * input is itself a project the accessor exprs are composed at the
   * input's input level so geo operands bind to physical columns.
   */
  static InnerSpec buildInnerProject(
          RelBuilder b, LogicalAggregate agg, List<AggregateCall> origCalls) {
    RelNode input = agg.getInput();
    while (input instanceof HepRelVertex) {
      input = ((HepRelVertex) input).getCurrentRel();
    }
    final Project inProj = input instanceof Project ? (Project) input : null;
    final InnerSpec spec = new InnerSpec();
    spec.base = inProj != null ? inProj.getInput() : input;
    final RelDataType inputRowType = input.getRowType();
    spec.exprs = new ArrayList<>();
    spec.names = new ArrayList<>(inputRowType.getFieldNames());
    if (inProj != null) {
      spec.exprs.addAll(inProj.getProjects());
    } else {
      for (int i = 0; i < inputRowType.getFieldCount(); i++) {
        spec.exprs.add(b.getRexBuilder().makeInputRef(
                inputRowType.getFieldList().get(i).getType(), i));
      }
    }
    spec.extentFieldIdx = new ArrayList<>();
    for (AggregateCall c : origCalls) {
      if (!isExtentCall(c)) {
        spec.extentFieldIdx.add(null);
        continue;
      }
      final int argOrd = c.getArgList().get(0);
      final RexNode arg = spec.exprs.get(argOrd);
      final int base = spec.exprs.size();
      spec.exprs.add(b.getRexBuilder().makeCall(
              new HeavyDBSqlOperatorTable.ST_XMin(), arg));
      spec.exprs.add(b.getRexBuilder().makeCall(
              new HeavyDBSqlOperatorTable.ST_YMin(), arg));
      spec.exprs.add(b.getRexBuilder().makeCall(
              new HeavyDBSqlOperatorTable.ST_XMax(), arg));
      spec.exprs.add(b.getRexBuilder().makeCall(
              new HeavyDBSqlOperatorTable.ST_YMax(), arg));
      for (int k = 0; k < 4; k++) {
        spec.names.add("x" + (base + k));
      }
      spec.extentFieldIdx.add(new int[] {base, base + 1, base + 2, base + 3});
    }
    return spec;
  }

  /**
   * Builds the replacement aggregate calls: extent calls become
   * MIN(xmin)/MIN(ymin)/MAX(xmax)/MAX(ymax) over the appended accessor
   * fields; other calls pass through unchanged.
   */
  static List<AggregateCall> buildAggCalls(
          List<AggregateCall> origCalls, List<int[]> extentFieldIdx, RelDataType dbl) {
    final List<AggregateCall> newCalls = new ArrayList<>();
    for (int ci = 0; ci < origCalls.size(); ci++) {
      final int[] idx = extentFieldIdx.get(ci);
      if (idx == null) {
        newCalls.add(origCalls.get(ci));
        continue;
      }
      newCalls.add(AggregateCall.create(SqlStdOperatorTable.MIN,
              false,
              false,
              false,
              Collections.singletonList(idx[0]),
              -1,
              RelCollations.EMPTY,
              dbl,
              "xmin"));
      newCalls.add(AggregateCall.create(SqlStdOperatorTable.MIN,
              false,
              false,
              false,
              Collections.singletonList(idx[1]),
              -1,
              RelCollations.EMPTY,
              dbl,
              "ymin"));
      newCalls.add(AggregateCall.create(SqlStdOperatorTable.MAX,
              false,
              false,
              false,
              Collections.singletonList(idx[2]),
              -1,
              RelCollations.EMPTY,
              dbl,
              "xmax"));
      newCalls.add(AggregateCall.create(SqlStdOperatorTable.MAX,
              false,
              false,
              false,
              Collections.singletonList(idx[3]),
              -1,
              RelCollations.EMPTY,
              dbl,
              "ymax"));
    }
    return newCalls;
  }

  /**
   * Builds the ST_MakeEnvelope expression over the four new-aggregate
   * fields starting at {@code base} of {@code aggRowType}.
   */
  static RexNode makeEnvelope(
          RelBuilder b, RelDataType aggRowType, int base) {
    return b.getRexBuilder().makeCall(new HeavyDBSqlOperatorTable.ST_MakeEnvelope(),
            b.getRexBuilder().makeInputRef(
                    aggRowType.getFieldList().get(base).getType(), base),
            b.getRexBuilder().makeInputRef(
                    aggRowType.getFieldList().get(base + 1).getType(), base + 1),
            b.getRexBuilder().makeInputRef(
                    aggRowType.getFieldList().get(base + 2).getType(), base + 2),
            b.getRexBuilder().makeInputRef(
                    aggRowType.getFieldList().get(base + 3).getType(), base + 3));
  }
}
