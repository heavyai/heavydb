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

package org.apache.calcite.rel.rules;

import org.apache.calcite.plan.RelOptRuleCall;
import org.apache.calcite.plan.hep.HepRelVertex;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.logical.LogicalFilter;
import org.apache.calcite.rel.logical.LogicalProject;
import org.apache.calcite.rel.logical.LogicalUnion;
import org.apache.calcite.rex.RexCall;
import org.apache.calcite.rex.RexInputRef;
import org.apache.calcite.rex.RexLiteral;
import org.apache.calcite.rex.RexNode;
import org.apache.calcite.sql.SqlKind;
import org.apache.calcite.tools.RelBuilder;
import org.apache.calcite.tools.RelBuilderFactory;
import org.apache.calcite.util.NlsString;

import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Prunes UNION ALL branches whose discriminator literal cannot satisfy an
 * equality filter above the union.
 *
 * <p>This is intentionally type-preserving: branches are removed from the
 * UNION rather than replaced with zero-column empty VALUES nodes. The latter
 * is what FILTER_REDUCE_EXPRESSIONS produces for the DGGS multi-resolution
 * view shape; it makes EXPLAIN look pruned but leaves invalid/mismatched input
 * types that fail during HeavyDB deserialization.
 */
public class UnionFilterConstantPruningRule extends QueryOptimizationRules {
  public UnionFilterConstantPruningRule(RelBuilderFactory relBuilderFactory) {
    super(operand(LogicalFilter.class, operand(LogicalUnion.class, any())),
            relBuilderFactory,
            "UnionFilterConstantPruningRule");
  }

  private static RelNode unwrap(RelNode rel) {
    while (rel instanceof HepRelVertex) {
      rel = ((HepRelVertex) rel).getCurrentRel();
    }
    return rel;
  }

  private static String literalKey(RexNode node) {
    if (!(node instanceof RexLiteral)) {
      return null;
    }
    RexLiteral literal = (RexLiteral) node;
    Object value = literal.getValue();
    if (value == null) {
      return null;
    }
    // Keys must compare literals by SQL value, not textual form: DECIMAL 1.0
    // and 1.00 stringify differently but compare equal under '=', and SQL '='
    // pads CHARs so 'abc' equals 'abc '. The type-family prefix keeps distinct
    // types (e.g. numeric 1 vs char '1' vs DATE) from producing colliding
    // keys.
    String key;
    if (value instanceof BigDecimal) {
      BigDecimal bd = (BigDecimal) value;
      // stripTrailingZeros has inconsistent behavior on zero across JDKs
      // (e.g. "0.00" -> "0E+2"); canonicalize every zero to the same key.
      key = (bd.signum() == 0 ? BigDecimal.ZERO : bd.stripTrailingZeros())
              .toPlainString();
    } else if (value instanceof NlsString) {
      key = trimTrailingSpaces(((NlsString) value).getValue());
    } else {
      key = value.toString();
    }
    return literal.getType().getSqlTypeName().getFamily() + ":" + key;
  }

  private static String trimTrailingSpaces(String s) {
    int end = s.length();
    while (end > 0 && s.charAt(end - 1) == ' ') {
      end--;
    }
    return s.substring(0, end);
  }

  private static void collectEqualityConstraints(
          RexNode node, Map<Integer, Set<String>> constraints) {
    if (!(node instanceof RexCall)) {
      return;
    }
    RexCall call = (RexCall) node;
    if (call.getKind() == SqlKind.AND) {
      for (RexNode operand : call.getOperands()) {
        collectEqualityConstraints(operand, constraints);
      }
      return;
    }
    if (call.getKind() != SqlKind.EQUALS || call.getOperands().size() != 2) {
      return;
    }
    RexNode left = call.getOperands().get(0);
    RexNode right = call.getOperands().get(1);
    RexInputRef input = null;
    RexNode literal = null;
    if (left instanceof RexInputRef && right instanceof RexLiteral) {
      input = (RexInputRef) left;
      literal = right;
    } else if (right instanceof RexInputRef && left instanceof RexLiteral) {
      input = (RexInputRef) right;
      literal = left;
    }
    if (input == null) {
      return;
    }
    String key = literalKey(literal);
    if (key != null) {
      constraints.computeIfAbsent(input.getIndex(), k -> new HashSet<>()).add(key);
    }
  }

  private static void flattenUnionAll(RelNode rel, List<RelNode> branches) {
    rel = unwrap(rel);
    if (rel instanceof LogicalUnion && ((LogicalUnion) rel).all) {
      for (RelNode input : rel.getInputs()) {
        flattenUnionAll(input, branches);
      }
    } else {
      branches.add(rel);
    }
  }

  private static boolean branchCompatible(
          RelNode branch, Map<Integer, Set<String>> constraints, boolean[] sawConstant) {
    branch = unwrap(branch);
    if (!(branch instanceof LogicalProject)) {
      return true;
    }
    LogicalProject project = (LogicalProject) branch;
    List<RexNode> projects = project.getProjects();
    for (Map.Entry<Integer, Set<String>> entry : constraints.entrySet()) {
      int index = entry.getKey();
      if (index < 0 || index >= projects.size()) {
        return true;
      }
      String branchValue = literalKey(projects.get(index));
      if (branchValue == null) {
        continue;
      }
      sawConstant[0] = true;
      if (!entry.getValue().contains(branchValue)) {
        return false;
      }
    }
    return true;
  }

  @Override
  public void onMatch(RelOptRuleCall call) {
    LogicalFilter filter = call.rel(0);
    LogicalUnion union = call.rel(1);
    if (!union.all) {
      return;
    }

    Map<Integer, Set<String>> constraints = new HashMap<>();
    collectEqualityConstraints(filter.getCondition(), constraints);
    if (constraints.isEmpty()) {
      return;
    }

    List<RelNode> branches = new ArrayList<>();
    flattenUnionAll(union, branches);
    if (branches.size() < 2) {
      return;
    }

    boolean[] sawConstant = new boolean[] {false};
    List<RelNode> kept = new ArrayList<>();
    for (RelNode branch : branches) {
      if (branchCompatible(branch, constraints, sawConstant)) {
        kept.add(branch);
      }
    }

    if (!sawConstant[0] || kept.size() == branches.size()) {
      return;
    }

    RelNode replacementInput;
    RelBuilder builder = call.builder();
    if (kept.isEmpty()) {
      // RelBuilder.empty() preserves the UNION row type, unlike reducing each
      // branch independently to a zero-column LogicalValues node.
      builder.push(union).empty();
      replacementInput = builder.build();
    } else if (kept.size() == 1) {
      replacementInput = kept.get(0);
    } else {
      replacementInput = LogicalUnion.create(kept, true);
    }

    builder.push(replacementInput);
    builder.filter(filter.getCondition());
    call.transformTo(builder.build());
  }
}
