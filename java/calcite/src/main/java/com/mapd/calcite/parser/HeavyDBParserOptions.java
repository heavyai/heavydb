/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.parser;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.ArrayList;
import java.util.List;

public final class HeavyDBParserOptions {
  final static Logger HEAVYDBLOGGER = LoggerFactory.getLogger(HeavyDBParserOptions.class);

  private List<FilterPushDownInfo> filterPushDownInfo;
  private boolean legacySyntax;
  private boolean isExplain;
  private boolean isExplainDetail;
  private boolean isViewOptimizeEnabled;
  private boolean isWatchdogEnabled;
  private boolean experimentalQueryRewritesEnabled;
  private boolean trustUnenforcedTableConstraints;
  private boolean bigintCount;
  private boolean windowFunctions;
  private boolean unionEnabled = true;
  private boolean nullDivByZero;

  public boolean nullDivByZero() {
    return nullDivByZero;
  }

  public void setNullDivByZero(boolean enabled) {
    nullDivByZero = enabled;
  }

  public boolean isUnionEnabled() {
    return unionEnabled;
  }

  public void setUnionEnabled(boolean enabled) {
    unionEnabled = enabled;
  }

  public void setExecutionFeatures(boolean bigintCount, boolean windowFunctions) {
    this.bigintCount = bigintCount;
    this.windowFunctions = windowFunctions;
  }

  public boolean hasBigintCount() {
    return bigintCount;
  }

  public boolean hasWindowFunctions() {
    return windowFunctions;
  }

  public HeavyDBParserOptions(List<FilterPushDownInfo> inFilterPushDownInfo,
          boolean inLegacySyntax,
          boolean inIsExplain,
          boolean inIsExplainDetail,
          boolean inIsViewOptimzeEnabled,
          boolean inWatchdogEnabled,
          boolean inExperimentalQueryRewritesEnabled,
          boolean inTrustUnenforcedTableConstraints) {
    filterPushDownInfo = inFilterPushDownInfo;
    legacySyntax = inLegacySyntax;
    isExplain = inIsExplain;
    isExplainDetail = inIsExplainDetail;
    isViewOptimizeEnabled = inIsViewOptimzeEnabled;
    isWatchdogEnabled = inWatchdogEnabled;
    experimentalQueryRewritesEnabled = inExperimentalQueryRewritesEnabled;
    trustUnenforcedTableConstraints = inTrustUnenforcedTableConstraints;
  }

  public HeavyDBParserOptions() {
    filterPushDownInfo = new ArrayList<>();
    legacySyntax = true;
    isExplain = false;
    isExplainDetail = false;
    isViewOptimizeEnabled = false;
    isWatchdogEnabled = false;
    experimentalQueryRewritesEnabled = false;
    trustUnenforcedTableConstraints = false;
  }

  /**
   * @return the filterPushDownInfo
   */
  public List<FilterPushDownInfo> getFilterPushDownInfo() {
    return filterPushDownInfo;
  }

  /**
   * @param filterPushDownInfo the filterPushDownInfo to set
   */
  public void setFilterPushDownInfo(List<FilterPushDownInfo> filterPushDownInfo) {
    this.filterPushDownInfo = filterPushDownInfo;
  }

  /**
   * @return the legacySyntax
   */
  public boolean isLegacySyntax() {
    return legacySyntax;
  }

  /**
   * @param legacySyntax the legacySyntax to set
   */
  public void setLegacySyntax(boolean legacySyntax) {
    this.legacySyntax = legacySyntax;
  }

  /**
   * @return the isExplain
   */
  public boolean isExplain() {
    return isExplain;
  }

  public boolean isExplainDetail() {
    return isExplainDetail;
  }

  /**
   * @param isExplain the isExplain to set
   */
  public void setExplain(boolean isExplain) {
    this.isExplain = isExplain;
  }

  public static class FilterPushDownInfo {
    public FilterPushDownInfo(
            final int input_prev, final int input_start, final int input_next) {
      this.input_prev = input_prev;
      this.input_start = input_start;
      this.input_next = input_next;
    }

    public int input_prev;
    public int input_start;
    public int input_next;
  }

  /**
   * @return the isViewOptimizeEnabled
   */
  public boolean isViewOptimizeEnabled() {
    return isViewOptimizeEnabled;
  }

  /**
   * @param isViewOptimizeEnabled the isViewOptimizeEnabled to set
   */
  public void setViewOptimizeEnabled(boolean isViewOptimizeEnabled) {
    this.isViewOptimizeEnabled = isViewOptimizeEnabled;
  }

  public boolean isWatchdogEnabled() {
    return isWatchdogEnabled;
  }

  public void setWatchdogEnabled(boolean isWatchdogEnabled) {
    this.isWatchdogEnabled = isWatchdogEnabled;
  }

  public boolean isExperimentalQueryRewritesEnabled() {
    return experimentalQueryRewritesEnabled;
  }

  public void setExperimentalQueryRewritesEnabled(
          boolean experimentalQueryRewritesEnabled) {
    this.experimentalQueryRewritesEnabled = experimentalQueryRewritesEnabled;
  }

  public boolean trustUnenforcedTableConstraints() {
    return trustUnenforcedTableConstraints;
  }

  public void setTrustUnenforcedTableConstraints(
          boolean trustUnenforcedTableConstraints) {
    this.trustUnenforcedTableConstraints = trustUnenforcedTableConstraints;
  }
}
