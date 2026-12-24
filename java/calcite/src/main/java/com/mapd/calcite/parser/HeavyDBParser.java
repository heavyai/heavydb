/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.parser;

import static org.apache.calcite.sql.parser.SqlParserPos.ZERO;

import com.google.common.collect.ImmutableList;
import com.mapd.common.SockTransportProperties;
import com.mapd.metadata.MetaConnect;
import com.mapd.parser.extension.ddl.ExtendedSqlParser;
import com.mapd.parser.extension.ddl.JsonSerializableDdl;
import com.mapd.parser.hint.HeavyDBHintStrategyTable;

import org.apache.calcite.DataContexts;
import org.apache.calcite.avatica.util.Casing;
import org.apache.calcite.config.CalciteConnectionConfig;
import org.apache.calcite.config.CalciteConnectionConfigImpl;
import org.apache.calcite.config.CalciteConnectionProperty;
import org.apache.calcite.jdbc.CalciteSchema;
import org.apache.calcite.plan.Context;
import org.apache.calcite.plan.RelOptTable;
import org.apache.calcite.plan.RelOptUtil;
import org.apache.calcite.prepare.HeavyDBPlanner;
import org.apache.calcite.prepare.SqlIdentifierCapturer;
import org.apache.calcite.rel.RelNode;
import org.apache.calcite.rel.RelRoot;
import org.apache.calcite.rel.RelShuttleImpl;
import org.apache.calcite.rel.hint.RelHint;
import org.apache.calcite.rel.RelVisitor;
import org.apache.calcite.rel.RelWriter;
import org.apache.calcite.rel.core.AggregateCall;
import org.apache.calcite.rel.core.Join;
import org.apache.calcite.rel.core.JoinRelType;
import org.apache.calcite.rel.core.TableModify;
import org.apache.calcite.rel.core.TableModify.Operation;
import org.apache.calcite.rel.externalize.HeavyDBRelWriterImpl;
import org.apache.calcite.rel.logical.LogicalAggregate;
import org.apache.calcite.rel.logical.LogicalFilter;
import org.apache.calcite.rel.logical.LogicalProject;
import org.apache.calcite.rel.logical.LogicalTableModify;
import org.apache.calcite.util.ImmutableBitSet;
import org.apache.calcite.util.mapping.MappingType;
import org.apache.calcite.util.mapping.Mappings;
import com.google.common.collect.ImmutableSet;
import org.apache.calcite.rel.type.RelDataType;
import org.apache.calcite.rel.type.RelDataTypeFactory;
import org.apache.calcite.rel.type.RelDataTypeSystem;
import org.apache.calcite.rex.*;
import org.apache.calcite.runtime.CalciteException;
import org.apache.calcite.schema.SchemaPlus;
import org.apache.calcite.sql.*;
import org.apache.calcite.sql.dialect.CalciteSqlDialect;
import org.apache.calcite.sql.fun.SqlCase;
import org.apache.calcite.sql.fun.SqlStdOperatorTable;
import org.apache.calcite.sql.parser.SqlParseException;
import org.apache.calcite.sql.parser.SqlParser;
import org.apache.calcite.sql.parser.SqlParserPos;
import org.apache.calcite.sql.type.SqlTypeName;
import org.apache.calcite.sql.type.SqlTypeUtil;
import org.apache.calcite.sql.type.SqlTypeCoercionRule;
import org.apache.calcite.sql.util.SqlBasicVisitor;
import org.apache.calcite.sql.util.SqlShuttle;
import org.apache.calcite.sql.util.SqlVisitor;
import org.apache.calcite.sql.validate.SqlConformanceEnum;
import org.apache.calcite.sql.validate.SqlValidator;
import org.apache.calcite.sql2rel.HeavyDBSqlToRelConverter;
import org.apache.calcite.tools.*;
import org.apache.calcite.util.Pair;
import org.apache.calcite.util.Util;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.lang.reflect.Field;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.BiPredicate;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import ai.heavy.thrift.server.TColumnType;
import ai.heavy.thrift.server.TEncodingType;
import ai.heavy.thrift.server.TTableDetails;

public final class HeavyDBParser {

  public static final ThreadLocal<HeavyDBParser> CURRENT_PARSER = new ThreadLocal<>();
  private static final EnumSet<SqlKind> SCALAR =
          EnumSet.of(SqlKind.SCALAR_QUERY, SqlKind.SELECT);
  private static final EnumSet<SqlKind> EXISTS = EnumSet.of(SqlKind.EXISTS);
  private static final EnumSet<SqlKind> DELETE = EnumSet.of(SqlKind.DELETE);
  private static final EnumSet<SqlKind> UPDATE = EnumSet.of(SqlKind.UPDATE);
  private static final EnumSet<SqlKind> IN = EnumSet.of(SqlKind.IN);
  private static final EnumSet<SqlKind> ARRAY_VALUE =
          EnumSet.of(SqlKind.ARRAY_VALUE_CONSTRUCTOR);
  private static final EnumSet<SqlKind> OTHER_FUNCTION =
          EnumSet.of(SqlKind.OTHER_FUNCTION);

  final static Logger HEAVYDBLOGGER = LoggerFactory.getLogger(HeavyDBParser.class);

  private final Supplier<HeavyDBSqlOperatorTable> dbSqlOperatorTable;
  private final String dataDir;

  private int callCount = 0;
  private final int dbPort;
  private HeavyDBUser dbUser;
  private final Map<HeavyDBView, HeavyDBView.Expansion> viewExpansions =
          new IdentityHashMap<>();
  private SockTransportProperties sock_transport_properties = null;

  private static Map<String, Boolean> SubqueryCorrMemo = new ConcurrentHashMap<>();

  public HeavyDBParser(String dataDir,
          final Supplier<HeavyDBSqlOperatorTable> dbSqlOperatorTable,
          int dbPort,
          SockTransportProperties skT) {
    this.dataDir = dataDir;
    this.dbSqlOperatorTable = dbSqlOperatorTable;
    this.dbPort = dbPort;
    this.sock_transport_properties = skT;
  }

  public void clearMemo() {
    SubqueryCorrMemo.clear();
  }

  private static final Context DB_CONNECTION_CONTEXT = new Context() {
    HeavyDBTypeSystem myTypeSystem = new HeavyDBTypeSystem();
    CalciteConnectionConfig config = new CalciteConnectionConfigImpl(new Properties()) {
      {
        properties.put(CalciteConnectionProperty.CASE_SENSITIVE.camelName(),
                String.valueOf(false));
        properties.put(CalciteConnectionProperty.CONFORMANCE.camelName(),
                String.valueOf(SqlConformanceEnum.LENIENT));
      }

      @SuppressWarnings("unchecked")
      public <T extends Object> T typeSystem(
              java.lang.Class<T> typeSystemClass, T defaultTypeSystem) {
        return (T) myTypeSystem;
      };

      public boolean caseSensitive() {
        return false;
      };

      public org.apache.calcite.sql.validate.SqlConformance conformance() {
        return SqlConformanceEnum.LENIENT;
      };
    };

    @Override
    public <C> C unwrap(Class<C> aClass) {
      if (aClass.isInstance(config)) {
        return aClass.cast(config);
      }
      return null;
    }
  };

  private HeavyDBPlanner getPlanner() {
    return getPlanner(true, false);
  }

  private boolean isCorrelated(SqlNode expression) {
    String queryString = expression.toSqlString(CalciteSqlDialect.DEFAULT).getSql();
    Boolean isCorrelatedSubquery = SubqueryCorrMemo.get(queryString);
    if (null != isCorrelatedSubquery) {
      return isCorrelatedSubquery;
    }

    try {
      HeavyDBParser parser = new HeavyDBParser(
              dataDir, dbSqlOperatorTable, dbPort, sock_transport_properties);
      HeavyDBParserOptions options = new HeavyDBParserOptions();
      parser.setUser(dbUser);
      parser.processSql(expression, options);
    } catch (Exception e) {
      // if we are not able to parse, then assume correlated
      SubqueryCorrMemo.put(queryString, true);
      return true;
    }
    SubqueryCorrMemo.put(queryString, false);
    return false;
  }

  private boolean isHashJoinableType(TColumnType type) {
    switch (type.getCol_type().type) {
      case TINYINT:
      case SMALLINT:
      case INT:
      case BIGINT: {
        return true;
      }
      case STR: {
        return type.col_type.encoding == TEncodingType.DICT;
      }
      default: {
        return false;
      }
    }
  }

  private boolean isColumnHashJoinable(
          List<String> joinColumnIdentifier, MetaConnect mc) {
    try {
      TTableDetails tableDetails = mc.get_table_details(joinColumnIdentifier.get(0));
      return null
              != tableDetails.row_desc.stream()
                         .filter(c
                                 -> c.col_name.toLowerCase(Locale.ROOT)
                                                 .equals(joinColumnIdentifier.get(1)
                                                                 .toLowerCase(
                                                                         Locale.ROOT))
                                         && isHashJoinableType(c))
                         .findFirst()
                         .orElse(null);
    } catch (Exception e) {
      return false;
    }
  }

  private boolean isColumnDefinedInTable(
          String colName, String tableName, MetaConnect mc) {
    try {
      TTableDetails tableDetails = mc.get_table_details(tableName);
      return null
              != tableDetails.row_desc.stream()
                         .filter(colType
                                 -> colType.col_name.toLowerCase(Locale.ROOT)
                                            .equals(colName.toLowerCase(Locale.ROOT)))
                         .findFirst()
                         .orElse(null);
    } catch (Exception e) {
      final String regex = "Table .* does not exist for DB";
      Pattern pattern = Pattern.compile(regex);
      Matcher matcher = pattern.matcher(e.getMessage());
      if (matcher.find()) {
        // skip checking the existence of the column
        return true;
      }
      throw new RuntimeException(e);
    }
  }

  private String getSqlIdentifierOperandNameAt(SqlNode sqlIdentifier, int index) {
    assert sqlIdentifier instanceof SqlIdentifier;
    assert ((SqlIdentifier) sqlIdentifier).names.size() > index;
    return ((SqlIdentifier) sqlIdentifier).names.get(index);
  }

  private HeavyDBPlanner getPlanner(final boolean allowSubQueryExpansion,
          final boolean isWatchdogEnabled) {
    HeavyDBUser user = new HeavyDBUser(dbUser.getUser(),
            dbUser.getSession(),
            dbUser.getDB(),
            -1,
            ImmutableList.of());
    final MetaConnect mc =
            new MetaConnect(dbPort, dataDir, user, this, sock_transport_properties);
    BiPredicate<SqlNode, SqlNode> expandPredicate = new BiPredicate<SqlNode, SqlNode>() {
      @Override
      public boolean test(SqlNode root, SqlNode expression) {
        if (!allowSubQueryExpansion) {
          return false;
        }

        if (expression.isA(EXISTS) || expression.isA(IN)) {
          // try to expand subquery by EXISTS and IN clauses by default
          // note that current Calcite decorrelator fails to flat
          // NOT-IN clause in some cases, so we do not decorrelate it for now

          if (expression.isA(IN)) {
            // If we enable watchdog, we suffer from large projection exception in many
            // cases since decorrelation needs de-duplication step which adds project -
            // aggregate logic. And the added project is the source of the exception when
            // its underlying table is large. Thus, we enable IN-clause decorrelation
            // under watchdog iff we explicitly have correlated join in IN-clause
            if (expression instanceof SqlCall) {
              SqlCall outerSelectCall = (SqlCall) expression;
              if (outerSelectCall.getOperandList().size() == 2) {
                // if IN clause is correlated, its second operand of corresponding
                // expression is SELECT clause which indicates a correlated subquery.
                // Here, an expression "f.val IN (SELECT ...)" has two operands.
                // Since we have interest in its subquery, so try to check whether
                // the second operand, i.e., call.getOperandList().get(1)
                // is a type of SqlSelect and also is correlated.
                if (outerSelectCall.getOperandList().get(1) instanceof SqlSelect) {
                  // the below checking logic is to allow IN-clause decorrelation
                  // if it has hash joinable IN expression without correlated join
                  // i.e., SELECT ... WHERE a.intVal IN (SELECT b.intVal FROM b) ...;
                  SqlSelect innerSelectCall =
                          (SqlSelect) outerSelectCall.getOperandList().get(1);
                  if (innerSelectCall.hasWhere()) {
                    // IN-clause may have correlated join within subquery's WHERE clause
                    // i.e., f.val IN (SELECT r.val FROM R r WHERE f.val2 = r.val2)
                    // then we have to deccorrelate the IN-clause
                    JoinOperatorChecker joinOperatorChecker = new JoinOperatorChecker();
                    if (joinOperatorChecker.containsExpression(
                                innerSelectCall.getWhere())) {
                      return true;
                    }
                  }
                  boolean hasHashJoinableExpression = false;
                  // when watchdog is enabled, we try to selectively allow decorrelation
                  // iff IN-expression is between two columns that both are hash
                  // joinable
                  Map<String, String> tableAliasMap = new HashMap<>();
                  if (root instanceof SqlSelect) {
                    tableAliasFinder(((SqlSelect) root).getFrom(), tableAliasMap);
                  }
                  tableAliasFinder(innerSelectCall.getFrom(), tableAliasMap);
                  if (outerSelectCall.getOperandList().get(0) instanceof SqlIdentifier
                          && innerSelectCall.getSelectList().get(0)
                                          instanceof SqlIdentifier) {
                    SqlIdentifier outerColIdentifier =
                            (SqlIdentifier) outerSelectCall.getOperandList().get(0);
                    SqlIdentifier innerColIdentifier =
                            (SqlIdentifier) innerSelectCall.getSelectList().get(0);
                    String outerTableName =
                            getSqlIdentifierOperandNameAt(outerColIdentifier, 0);
                    String innerTableName =
                            getSqlIdentifierOperandNameAt(innerColIdentifier, 0);
                    if (tableAliasMap.containsKey(outerTableName)
                            && tableAliasMap.containsKey(innerTableName)) {
                      if (innerSelectCall.getFrom() instanceof SqlBasicCall) {
                        SqlBasicCall innerFromCall =
                                (SqlBasicCall) innerSelectCall.getFrom();
                        if (innerFromCall.getOperandList().get(1)
                                        instanceof SqlIdentifier) {
                          String innerFromTableName = getSqlIdentifierOperandNameAt(
                                  innerFromCall.getOperandList().get(1), 0);
                          String innerFromColName = getSqlIdentifierOperandNameAt(
                                  innerSelectCall.getSelectList().get(0), 1);
                          SqlIdentifier innerFromTableInfo =
                                  (SqlIdentifier) innerFromCall.getOperandList().get(0);
                          // a regular table has a name format as: db.table_name
                          // if not, it is an intermediate one such as CTE, i.e., WITH ...
                          // and it only contains a table_name
                          if (null != innerFromTableInfo
                                  && innerFromTableInfo.names.size() > 1) {
                            String innerFromTableDbName = innerFromTableInfo.names.get(0);
                            // todo: remove this after resolving the issue within Calcite
                            MetaConnect mcForInnerFromTableDB = mc;
                            if (!mc.getDatabases().get(0).equals(innerFromTableDbName)) {
                              // inner from table is defined within a db which is not
                              // equal to the current meta connect instance
                              HeavyDBUser dbUser2 = new HeavyDBUser(dbUser.getUser(),
                                      dbUser.getSession(),
                                      innerFromTableDbName,
                                      -1,
                                      ImmutableList.of());
                              mcForInnerFromTableDB = new MetaConnect(dbPort,
                                      dataDir,
                                      dbUser2,
                                      mc.getParser(),
                                      sock_transport_properties,
                                      innerFromTableDbName);
                            }
                            if (!isColumnDefinedInTable(innerFromColName,
                                        tableAliasMap.getOrDefault(
                                                innerFromTableName, innerFromTableName),
                                        mcForInnerFromTableDB)) {
                              System.out.println("Detected an invalid IN clause: table \""
                                      + innerFromTableName
                                      + "\" does not have a column named \""
                                      + innerFromColName + "\"");
                              throw new CalciteException(
                                      "Detected an invalid IN clause: table \""
                                              + innerFromTableName
                                              + "\" does not have a column named \""
                                              + innerFromColName + "\"",
                                      null);
                            }
                          }
                        }
                      }
                      if (isColumnHashJoinable(
                                  ImmutableList.of(tableAliasMap.get(outerTableName),
                                          outerColIdentifier.names.get(1)),
                                  mc)
                              && isColumnHashJoinable(
                                      ImmutableList.of(tableAliasMap.get(innerTableName),
                                              innerColIdentifier.names.get(1)),
                                      mc)) {
                        hasHashJoinableExpression = true;
                      }
                    }
                  }
                  if (isWatchdogEnabled && !hasHashJoinableExpression) {
                    return false;
                  }
                }
              }
            }
            if (root instanceof SqlSelect) {
              SqlSelect selectCall = (SqlSelect) root;
              if (new ExpressionListedInSelectClauseChecker().containsExpression(
                          selectCall, expression)) {
                // occasionally, Calcite cannot properly decorrelate IN-clause listed in
                // SELECT clause e.g., SELECT x, CASE WHEN x in (SELECT x FROM R) ... FROM
                // ... in that case we disable input query's decorrelation
                return false;
              }
              if (null != selectCall.getWhere()) {
                if (new ExpressionListedAsChildOROperatorChecker().containsExpression(
                            selectCall.getWhere(), expression)) {
                  // Decorrelation logic of the current Calcite cannot cover IN-clause
                  // well if it is listed as a child operand of OR-op
                  return false;
                }
              }
              if (null != selectCall.getHaving()) {
                if (new ExpressionListedAsChildOROperatorChecker().containsExpression(
                            selectCall.getHaving(), expression)) {
                  // Decorrelation logic of the current Calcite cannot cover IN-clause
                  // well if it is listed as a child operand of OR-op
                  return false;
                }
              }
            }
          }

          // otherwise, let's decorrelate the expression
          return true;
        }

        // special handling of sub-queries
        if (expression.isA(SCALAR) && isCorrelated(expression)) {
          // only expand if it is correlated.
          SqlSelect select = null;
          if (expression instanceof SqlCall) {
            SqlCall call = (SqlCall) expression;
            if (call.getOperator().equals(SqlStdOperatorTable.SCALAR_QUERY)) {
              expression = call.getOperandList().get(0);
            }
          }

          if (expression instanceof SqlSelect) {
            select = (SqlSelect) expression;
          }

          if (null != select) {
            if (null != select.getFetch() || null != select.getOffset()
                    || (null != select.getOrderList()
                            && select.getOrderList().size() != 0)) {
              throw new CalciteException(
                      "Correlated sub-queries with ordering not supported.", null);
            }
          }
          return true;
        }

        // per default we do not want to expand
        return false;
      }
    };

    final HeavyDBSchema defaultSchema = new HeavyDBSchema(
            dataDir, this, dbPort, dbUser, sock_transport_properties, dbUser.getDB());
    // The second parameter in createRootSchema sets the caching to false.
    // This forces calcite to query the back end (via MetaConnect) for table
    // details for every call. Otherwise calcite attempts to build up a cache
    // of table meta data values. If the  backend contains a 'view'this process
    // causes the repeated and unnecessary calls from the backend to the main
    // calcite entrypoint (CalciteServerHandler), resulting in connection times
    // outs. TODO validate the backend processing of views
    final SchemaPlus rootSchema = CalciteSchema.createRootSchema(true, false).plus();
    final SchemaPlus defaultSchemaPlus = rootSchema.add(dbUser.getDB(), defaultSchema);
    for (String db : mc.getDatabases()) {
      if (!db.equalsIgnoreCase(dbUser.getDB())) {
        rootSchema.add(db,
                new HeavyDBSchema(
                        dataDir, this, dbPort, dbUser, sock_transport_properties, db));
      }
    }

    SqlParser.Config parserConfig = SqlParser.configBuilder().setConformance(SqlConformanceEnum.LENIENT).setUnquotedCasing(Casing.UNCHANGED)
                             .setCaseSensitive(false).setIdentifierMaxLength(512)
                             .setParserFactory(ExtendedSqlParser.FACTORY).build();

    // 1. Add a reference to expandPredicate, an instance of an anonymous subclass of
    // BiPredicate<SqlNode, SqlNode>) declared earlier in this file.
    // expandPredicate's test method is used in several HeavyAI modifications to the calcite file SqlToRelConverter.
    // 2. simplifyValues=false: keep Project layer over one-row Values so a BIGINT literal of
    // INT64_MAX in SELECT <literal> is not lost in the Values executor path, which collides
    // with an INT64_MAX sentinel marker there (likely EMPTY_KEY_64; not the BIGINT NULL
    // sentinel, which is INT64_MIN).
    HeavyDBSqlToRelConverter.Config sqlToRelConfig = HeavyDBSqlToRelConverter.config()
                                                      .withExpandPredicate(expandPredicate)
                                                      .withInSubQueryThreshold(Integer.MAX_VALUE)
                                                      .withHintStrategyTable(HeavyDBHintStrategyTable.HINT_STRATEGY_TABLE)
                                                      .withRelBuilderConfigTransform(b -> b.withSimplifyValues(false));

    SqlValidator.Config validatorConfig = SqlValidator.Config.DEFAULT
      .withTypeCoercionRules(SqlTypeCoercionRule.lenientInstance());

    final FrameworkConfig config = Frameworks.newConfigBuilder()
                    .defaultSchema(defaultSchemaPlus)
                    .operatorTable(dbSqlOperatorTable.get())
                    .parserConfig(parserConfig)
                    .sqlToRelConverterConfig(sqlToRelConfig)
                    .sqlValidatorConfig(validatorConfig)
                    .typeSystem(createTypeSystem())
                    .executor(new HeavyDBRexExecutor(DataContexts.EMPTY))
                    .context(DB_CONNECTION_CONTEXT)
                    .build();
    HeavyDBPlanner planner = new HeavyDBPlanner(config);
    planner.setRestrictions(dbUser.getRestrictions());
    return planner;
  }

  HeavyDBView.Expansion expandView(HeavyDBView view) {
    HeavyDBView.Expansion plan = viewExpansions.get(view);
    if (plan == null) {
      boolean restricted =
              dbUser.getRestrictions() != null && !dbUser.getRestrictions().isEmpty();
      plan = view.expand(this, restricted);
      // Nested views can populate the same map while this one is being expanded.
      viewExpansions.put(view, plan);
    }
    return plan;
  }

  boolean pinnedViewSourcesAreCurrent() {
    return viewExpansions.values().stream().allMatch(plan -> plan.sources.isCurrent());
  }

  public void setUser(HeavyDBUser dbUser) {
    viewExpansions.clear();
    this.dbUser = dbUser;
  }

  private boolean allowExperimentalRewrites(HeavyDBParserOptions options) {
    // Row policies are injected after the first optimization phase. A key can
    // describe the whole table without describing the rows visible to this user.
    return options.isExperimentalQueryRewritesEnabled()
            && (dbUser.getRestrictions() == null || dbUser.getRestrictions().isEmpty());
  }

  public static class ProcessResult {
    public String json_str;
    public SqlIdentifierCapturer capturer;
    public boolean is_rel_alg;

    public ProcessResult(
            String json_str, SqlIdentifierCapturer capturer, boolean is_rel_alg) {
      this.json_str = json_str;
      this.capturer = capturer;
      this.is_rel_alg = is_rel_alg;
    }
  }

  public ProcessResult process(String sql, final HeavyDBParserOptions parserOptions)
          throws SqlParseException, ValidationException, RelConversionException {
    final HeavyDBPlanner planner = getPlanner(
            true, parserOptions.isWatchdogEnabled());
    final SqlNode sqlNode = parseSql(sql, parserOptions.isLegacySyntax(), planner);
    Pair<String, Boolean> res = processSql(sqlNode, parserOptions);
    SqlIdentifierCapturer capture = captureIdentifiers(sqlNode);
    return new ProcessResult(res.left, capture, res.right);
  }

  public String buildRATreeAndPerformQueryOptimization(
          String query, final HeavyDBParserOptions parserOptions) throws IOException {
    final boolean previousMetadataState = HeavyDBTable.setOptimizerMetadataEnabled(
            allowExperimentalRewrites(parserOptions));
    final boolean previousConstraintTrustState =
            HeavyDBTable.setTrustUnenforcedTableConstraints(
                    parserOptions.trustUnenforcedTableConstraints());
    try {
      HeavyDBSchema schema = new HeavyDBSchema(
              dataDir, this, dbPort, dbUser, sock_transport_properties, dbUser.getDB());
      HeavyDBPlanner planner = getPlanner(
              true, parserOptions.isWatchdogEnabled());

      planner.setFilterPushDownInfo(parserOptions.getFilterPushDownInfo());
      RelRoot optRel = planner.buildRATreeAndPerformQueryOptimization(query, schema);
      optRel = replaceIsTrue(planner.getTypeFactory(), optRel);
      return HeavyDBSerializer.toString(normalizeAggregateGroupKeys(optRel.project()));
    } finally {
      HeavyDBTable.setTrustUnenforcedTableConstraints(previousConstraintTrustState);
      HeavyDBTable.setOptimizerMetadataEnabled(previousMetadataState);
    }
  }

  public Pair<String, Boolean> processSql(
          String sql, final HeavyDBParserOptions parserOptions)
          throws SqlParseException, ValidationException, RelConversionException {
    callCount++;

    final HeavyDBPlanner planner = getPlanner(
            true, parserOptions.isWatchdogEnabled());
    final SqlNode sqlNode = parseSql(sql, parserOptions.isLegacySyntax(), planner);

    return processSql(sqlNode, parserOptions);
  }

  public Pair<String, Boolean> processSql(
          final SqlNode sqlNode, final HeavyDBParserOptions parserOptions)
          throws SqlParseException, ValidationException, RelConversionException {
    callCount++;

    final boolean previousMetadataState = HeavyDBTable.setOptimizerMetadataEnabled(
            allowExperimentalRewrites(parserOptions));
    final boolean previousConstraintTrustState =
            HeavyDBTable.setTrustUnenforcedTableConstraints(
                    parserOptions.trustUnenforcedTableConstraints());
    try {

      if (sqlNode instanceof JsonSerializableDdl) {
        return new Pair<String, Boolean>(
                ((JsonSerializableDdl) sqlNode).toJsonString(), false);
      }

      if (sqlNode instanceof SqlDdl) {
        return new Pair<String, Boolean>(sqlNode.toString(), false);
      }

      final HeavyDBPlanner planner = getPlanner(
              true, parserOptions.isWatchdogEnabled());
      planner.advanceToValidate();

      final RelRoot sqlRel = convertSqlToRelNode(sqlNode, planner, parserOptions);
      RelNode project = sqlRel.project();
      if (project == null) {
        throw new RuntimeException("Cannot convert the sql to AST");
      }
      // Normalize non-prefix Aggregate group keys (a Calcite 1.41.0 decorrelation shape
      // HeavyDB can't execute) before explain/serialization. See normalizeAggregateGroupKeys.
      project = normalizeAggregateGroupKeys(project);
      if (parserOptions.isExplainDetail()) {
        StringWriter sw = new StringWriter();
        RelWriter planWriter = new HeavyDBRelWriterImpl(
                new PrintWriter(sw), SqlExplainLevel.EXPPLAN_ATTRIBUTES, false);
        project.explain(planWriter);
        return new Pair<String, Boolean>(sw.toString(), true);
      } else if (parserOptions.isExplain()) {
        return new Pair<String, Boolean>(RelOptUtil.toString(project), true);
      }
      return new Pair<String, Boolean>(HeavyDBSerializer.toString(project), true);
    } finally {
      HeavyDBTable.setTrustUnenforcedTableConstraints(previousConstraintTrustState);
      HeavyDBTable.setOptimizerMetadataEnabled(previousMetadataState);
    }
  }

  // Calcite 1.41.0 (unlike 1.25.0) can emit a LogicalAggregate whose group keys aren't
  // the leading [0..N) input columns (e.g. group=[1]). RelAggregate stores only a
  // group-key count and assumes the keys are the first N columns, so the C++ RA-DAG
  // builder aborts (CHECK_EQ(i, group[i])).
  //
  // To fix this: project the group columns to the front and re-group on [0..N)
  // , the normalizing Project that 1.25.0 always expected.
  //
  // Aggregate cases:
  //   * prefix group (with/without aggs) -> already valid; left untouched
  //   * non-prefix group                 -> reorder the input and remap aggregate calls
  static RelNode normalizeAggregateGroupKeys(RelNode root) {
    // Skip plans with nothing to rewrite (read-only scan).
    if (!hasNonPrefixGroupAggregate(root)) {
      return root;
    }
    // Rewriting an aggregate inside a DELETE/UPDATE makes RelShuttleImpl rebuild the root
    // TableModify via copy(). HeavyDB builds a DELETE as an UPDATE then reflectively flips
    // the op to DELETE (convertSqlToRelNode), leaving update/source lists set, a state
    // TableModify's constructor rejects, so copy() throws. Repoint the input in place
    // instead so its constructor never re-runs.
    if (root instanceof TableModify) {
      final TableModify modify = (TableModify) root;
      final RelNode newInput = normalizeAggregateGroupKeys(modify.getInput());
      if (newInput != modify.getInput()) {
        modify.replaceInput(0, newInput);
      }
      return modify;
    }
    return root.accept(new RelShuttleImpl() {
      @Override
      public RelNode visit(LogicalAggregate aggregate) {
        final RelNode input = aggregate.getInput().accept(this);
        final ImmutableBitSet groupSet = aggregate.getGroupSet();
        final int groupCount = groupSet.cardinality();
        final boolean isPrefix = groupSet.equals(ImmutableBitSet.range(groupCount));
        // Already prefix: leave as-is, rebuilding only when a descendant changed.
        if (isPrefix) {
          return input == aggregate.getInput()
                  ? aggregate
                  : aggregate.copy(aggregate.getTraitSet(), ImmutableList.of(input));
        }
        // Project the group columns to the front (ascending group-set order preserves
        // the aggregate's output column order), followed by every non-group column.
        // Keeping a full input permutation lets AggregateCall.transform remap arguments,
        // FILTER columns, DISTINCT keys, and ordered-aggregate collations uniformly.
        final RexBuilder rexBuilder = aggregate.getCluster().getRexBuilder();
        final List<String> inNames = input.getRowType().getFieldNames();
        final List<RexNode> projExprs = new ArrayList<>();
        final List<String> projNames = new ArrayList<>();
        final Mappings.TargetMapping inputMapping = Mappings.create(
                MappingType.BIJECTION,
                input.getRowType().getFieldCount(),
                input.getRowType().getFieldCount());
        for (int col : groupSet) {
          inputMapping.set(col, projExprs.size());
          projExprs.add(rexBuilder.makeInputRef(input, col));
          projNames.add(inNames.get(col));
        }
        for (int col = 0; col < input.getRowType().getFieldCount(); ++col) {
          if (groupSet.get(col)) {
            continue;
          }
          inputMapping.set(col, projExprs.size());
          projExprs.add(rexBuilder.makeInputRef(input, col));
          projNames.add(inNames.get(col));
        }
        final RelNode project = LogicalProject.create(
                input, ImmutableList.of(), projExprs, projNames, ImmutableSet.of());
        final ImmutableBitSet newGroupSet = ImmutableBitSet.range(groupCount);
        final List<ImmutableBitSet> remappedGroupSets = new ArrayList<>();
        for (ImmutableBitSet aggregateGroupSet : aggregate.getGroupSets()) {
          remappedGroupSets.add(aggregateGroupSet.permute(inputMapping));
        }
        final List<AggregateCall> remappedCalls = new ArrayList<>();
        for (AggregateCall aggregateCall : aggregate.getAggCallList()) {
          remappedCalls.add(aggregateCall.transform(inputMapping));
        }
        return aggregate.copy(aggregate.getTraitSet(),
                project,
                newGroupSet,
                remappedGroupSets,
                remappedCalls);
      }
    });
  }

  // Returns true iff the plan holds an aggregate whose group keys are not the leading
  // [0..N) prefix.
  private static boolean hasNonPrefixGroupAggregate(RelNode root) {
    final boolean[] found = {false};
    new RelVisitor() {
      @Override
      public void visit(RelNode node, int ordinal, RelNode parent) {
        if (node instanceof LogicalAggregate) {
          final ImmutableBitSet g = ((LogicalAggregate) node).getGroupSet();
          if (!g.equals(ImmutableBitSet.range(g.cardinality()))) {
            found[0] = true;
          }
        }
        super.visit(node, ordinal, parent);
      }
    }.go(root);
    return found[0];
  }

  public HeavyDBPlanner.CompletionResult getCompletionHints(
          String sql, int cursor, List<String> visible_tables) {
    return getPlanner().getCompletionHints(sql, cursor, visible_tables);
  }

  public HashSet<ImmutableList<String>> resolveSelectIdentifiers(
          SqlIdentifierCapturer capturer) {
    HashSet<ImmutableList<String>> resolved = new HashSet<ImmutableList<String>>();

    for (ImmutableList<String> names : capturer.selects) {
      HeavyDBSchema schema = new HeavyDBSchema(
              dataDir, this, dbPort, dbUser, sock_transport_properties, names.get(1));
      HeavyDBTable table = (HeavyDBTable) schema.getTable(names.get(0));
      if (null == table) {
        throw new RuntimeException("table/view not found: " + names.get(0));
      }

      if (table instanceof HeavyDBView) {
        HeavyDBView view = (HeavyDBView) table;
        resolved.addAll(resolveSelectIdentifiers(view.getAccessedObjects()));
      } else {
        resolved.add(names);
      }
    }

    return resolved;
  }

  private String getTableName(SqlNode node) {
    if (node.isA(EnumSet.of(SqlKind.AS))) {
      node = ((SqlCall) node).getOperandList().get(1);
    }
    if (node instanceof SqlIdentifier) {
      SqlIdentifier id = (SqlIdentifier) node;
      return id.names.get(id.names.size() - 1);
    }
    return null;
  }

  // Rewrites a correlated single-column UPDATE whose SET RHS is a scalar subquery
  // into an equivalent SELECT that the rest of the planner can lower into the
  // engine's UPDATE-via-projection path. For example:
  //
  //   UPDATE tble SET x = (SELECT X FROM inner_tble WHERE tble.x = inner_tble.x)
  //
  // becomes (conceptually) a SELECT that LEFT JOINs `inner_tble` against `tble`
  // on the correlation predicate and projects SINGLE_VALUE(inner_tble.X) plus a
  // synthetic rowid column. Downstream code in this file (see rewriteUpdateAsSelect)
  // takes that SELECT and constructs the LogicalTableModify by hand, which is why
  // this rewrite has to reach into the inner subquery: it needs the inner FROM,
  // WHERE, and first projection in their raw SqlNode form.
  //
  // That dependency on a bare SqlSelect is fragile post-CALCITE-7220. With 1.41.0,
  // SqlValidatorImpl.validateUpdate copies the (now-validated) entries from the
  // source select's selectList back into update.getSourceExpressionList(). By the
  // time we run, the entry for `(SELECT X FROM inner_tble WHERE ...)` may have
  // picked up one or both of these wrappings:
  //
  //   1. SCALAR_QUERY(SqlSelect)
  //      Added during sub-query expansion in validation, because the subquery
  //      appears in scalar-expression position. Always present for this shape
  //      after validation.
  //
  //   2. CAST(<inner> AS targetType)
  //      Added by TypeCoercionImpl when the subquery's row type doesn't match
  //      the target column's type (e.g. the encoded vs none-encoded string
  //      updates: `SET str_col = (SELECT other_str FROM ...)` where the two
  //      string columns have different dictionary encodings). Only present
  //      when implicit coercion is needed.
  //
  // So the entry can be any of: SqlSelect, SCALAR_QUERY(SqlSelect),
  // CAST(SqlSelect AS T), or CAST(SCALAR_QUERY(SqlSelect) AS T). We peel CAST
  // first (remembering its type spec for re-application below), then SCALAR_QUERY,
  // and bail out if what remains isn't an SqlSelect. If a CAST was peeled, it has
  // to be put back around `select0` after the SINGLE_VALUE wrap — otherwise the
  // rewritten SELECT silently drops the implicit conversion and we'd write the
  // un-coerced source value into the target column.
  private SqlSelect rewriteSimpleUpdateAsSelect(final SqlUpdate update) {
    SqlNode where = update.getCondition();

    if (update.getSourceExpressionList().size() != 1) {
      return null;
    }

    SqlNode entry = update.getSourceExpressionList().get(0);
    SqlDataTypeSpec implicitCastType = null;
    if (entry instanceof SqlBasicCall
            && ((SqlBasicCall) entry).getOperator().getKind() == SqlKind.CAST
            && ((SqlBasicCall) entry).operand(1) instanceof SqlDataTypeSpec) {
      implicitCastType = (SqlDataTypeSpec) ((SqlBasicCall) entry).operand(1);
      entry = ((SqlBasicCall) entry).operand(0);
    }
    if (entry instanceof SqlBasicCall
            && ((SqlBasicCall) entry).getOperator().getKind() == SqlKind.SCALAR_QUERY) {
      entry = ((SqlBasicCall) entry).operand(0);
    }
    if (!(entry instanceof SqlSelect)) {
      return null;
    }
    final SqlSelect inner = (SqlSelect) entry;

    if (null != inner.getGroup() || null != inner.getFetch() || null != inner.getOffset()
            || (null != inner.getOrderList() && inner.getOrderList().size() != 0)
            || (null != inner.getGroup() && inner.getGroup().size() != 0)
            || null == getTableName(inner.getFrom())) {
      return null;
    }

    if (!isCorrelated(inner)) {
      return null;
    }

    final String updateTableName = getTableName(update.getTargetTable());

    if (null != where) {
      where = where.accept(new SqlShuttle() {
        @Override
        public SqlNode visit(SqlIdentifier id) {
          if (id.isSimple()) {
            id = new SqlIdentifier(Arrays.asList(updateTableName, id.getSimple()),
                    id.getParserPosition());
          }

          return id;
        }
      });
    }

    SqlJoin join = new SqlJoin(ZERO,
            update.getTargetTable(),
            SqlLiteral.createBoolean(false, ZERO),
            SqlLiteral.createSymbol(JoinType.LEFT, ZERO),
            inner.getFrom(),
            SqlLiteral.createSymbol(JoinConditionType.ON, ZERO),
            inner.getWhere());

    SqlNode select0 = inner.getSelectList().get(0);

    boolean wrapInSingleValue = true;
    if (select0 instanceof SqlCall) {
      SqlCall selectExprCall = (SqlCall) select0;
      if (Util.isSingleValue(selectExprCall)) {
        wrapInSingleValue = false;
      }
    }

    if (wrapInSingleValue) {
      if (select0.isA(EnumSet.of(SqlKind.AS))) {
        select0 = ((SqlCall) select0).getOperandList().get(0);
      }
      select0 = new SqlBasicCall(
              SqlStdOperatorTable.SINGLE_VALUE, new SqlNode[] {select0}, ZERO);
    }

    // Re-apply the CAST peeled off the source expression above so the implicit
    // type coercion against the target column survives the rewrite. The cast
    // wraps SINGLE_VALUE(...) (not the inner projection) so it applies to the
    // collapsed scalar value the way the original CAST applied to the subquery
    // result.
    if (implicitCastType != null) {
      select0 = new SqlBasicCall(SqlStdOperatorTable.CAST,
              new SqlNode[] {select0, implicitCastType},
              ZERO);
    }

    // get the fully qualified target table rowid column name
    // no method to get as a List<String> so re-tokenize by "."
    String targetTableQualifiedName = update.getTargetTable().toString();
    List<String> tokens = new ArrayList<>();
    for (String token : targetTableQualifiedName.split("\\.", 0)) {
      tokens.add(token);
    }
    tokens.add("rowid");
    SqlIdentifier targetTableRowIdColumnName =
            new SqlIdentifier(tokens, SqlParserPos.ZERO);

    SqlNodeList selectList = new SqlNodeList(ZERO);
    selectList.add(select0);
    selectList.add(new SqlBasicCall(SqlStdOperatorTable.AS,
            new SqlNode[] {new SqlBasicCall(
                                   new SqlUnresolvedFunction(
                                           new SqlIdentifier("OFFSET_IN_FRAGMENT", ZERO),
                                           null,
                                           null,
                                           null,
                                           null,
                                           SqlFunctionCategory.USER_DEFINED_FUNCTION),
                                   new SqlNode[] {targetTableRowIdColumnName},
                                   SqlParserPos.ZERO),
                    new SqlIdentifier("EXPR$DELETE_OFFSET_IN_FRAGMENT", ZERO)},
            ZERO));

    SqlNodeList groupBy = new SqlNodeList(ZERO);
    groupBy.add(new SqlIdentifier("EXPR$DELETE_OFFSET_IN_FRAGMENT", ZERO));

    SqlSelect select = new SqlSelect(ZERO,
            null,
            selectList,
            join,
            where,
            groupBy,
            null,
            null,
            null,
            null,
            null,
            null);
    return select;
  }

  private LogicalTableModify getDummyUpdate(SqlUpdate update)
          throws SqlParseException, ValidationException, RelConversionException {
    SqlIdentifier targetTable = (SqlIdentifier) update.getTargetTable();
    String targetTableName = targetTable.toString();
    HeavyDBPlanner planner = getPlanner();
    String dummySql = "DELETE FROM " + targetTableName;
    SqlNode dummyNode = planner.parse(dummySql);
    dummyNode = planner.validate(dummyNode);
    RelRoot dummyRoot = planner.rel(dummyNode);
    LogicalTableModify dummyModify = (LogicalTableModify) dummyRoot.rel;
    return dummyModify;
  }

  private RelRoot rewriteUpdateAsSelect(
          SqlUpdate update, HeavyDBParserOptions parserOptions)
          throws SqlParseException, ValidationException, RelConversionException {
    int correlatedQueriesCount[] = new int[1];
    SqlBasicVisitor<Void> correlatedQueriesCounter = new SqlBasicVisitor<Void>() {
      @Override
      public Void visit(SqlCall call) {
        if (call.isA(SCALAR)
                && ((call instanceof SqlBasicCall && call.operandCount() == 1
                            && !call.operand(0).isA(SCALAR))
                        || !(call instanceof SqlBasicCall))) {
          if (isCorrelated(call)) {
            correlatedQueriesCount[0]++;
          }
        }
        return super.visit(call);
      }
    };

    update.accept(correlatedQueriesCounter);
    if (correlatedQueriesCount[0] > 1) {
      throw new CalciteException(
              "table modifications with multiple correlated sub-queries not supported.",
              null);
    }

    boolean allowSubqueryDecorrelation = true;
    SqlNode updateCondition = update.getCondition();
    if (null != updateCondition) {
      boolean hasInClause =
              new FindSqlOperator().containsSqlOperator(updateCondition, SqlKind.IN);
      if (hasInClause) {
        SqlNode updateTargetTable = update.getTargetTable();
        if (null != updateTargetTable && updateTargetTable instanceof SqlIdentifier) {
          SqlIdentifier targetTable = (SqlIdentifier) updateTargetTable;
          if (targetTable.names.size() == 2) {
            final MetaConnect mc = new MetaConnect(dbPort,
                    dataDir,
                    dbUser,
                    this,
                    sock_transport_properties,
                    targetTable.names.get(0));
            TTableDetails updateTargetTableDetails =
                    mc.get_table_details(targetTable.names.get(1));
            if (null != updateTargetTableDetails
                    && updateTargetTableDetails.is_temporary) {
              allowSubqueryDecorrelation = false;
            }
          }
        }
      }
    }

    SqlNodeList sourceExpression = new SqlNodeList(SqlParserPos.ZERO);
    LogicalTableModify dummyModify = getDummyUpdate(update);
    RelOptTable targetTable = dummyModify.getTable();
    RelDataType targetTableType = targetTable.getRowType();

    SqlSelect select = rewriteSimpleUpdateAsSelect(update);
    boolean applyRexCast = null == select;

    if (null == select) {
      for (int i = 0; i < update.getSourceExpressionList().size(); i++) {
        SqlNode targetColumn = update.getTargetColumnList().get(i);
        SqlNode expression = update.getSourceExpressionList().get(i);

        if (!(targetColumn instanceof SqlIdentifier)) {
          throw new RuntimeException("Unknown identifier type!");
        }
        SqlIdentifier id = (SqlIdentifier) targetColumn;
        RelDataType fieldType =
                targetTableType.getField(id.names.get(id.names.size() - 1), false, false)
                        .getType();

        if (expression.isA(ARRAY_VALUE) && null != fieldType.getComponentType()) {
          // apply a cast to all array value elements

          SqlDataTypeSpec elementType = new SqlDataTypeSpec(
                  new SqlBasicTypeNameSpec(fieldType.getComponentType().getSqlTypeName(),
                          fieldType.getPrecision(),
                          fieldType.getScale(),
                          null == fieldType.getCharset() ? null
                                                         : fieldType.getCharset().name(),
                          SqlParserPos.ZERO),
                  SqlParserPos.ZERO);
          SqlCall array_expression = (SqlCall) expression;
          ArrayList<SqlNode> values = new ArrayList<>();

          for (SqlNode value : array_expression.getOperandList()) {
            if (value.isA(EnumSet.of(SqlKind.LITERAL))) {
              SqlNode casted_value = new SqlBasicCall(SqlStdOperatorTable.CAST,
                      new SqlNode[] {value, elementType},
                      value.getParserPosition());
              values.add(casted_value);
            } else {
              values.add(value);
            }
          }

          expression = new SqlBasicCall(HeavyDBSqlOperatorTable.ARRAY_VALUE_CONSTRUCTOR,
                  values.toArray(new SqlNode[0]),
                  expression.getParserPosition());
        }
        sourceExpression.add(expression);
      }

      // get the fully qualified target table rowid column name
      // getQualifiedName() actually returns an ImmutableCollection<String>
      // which cannot be appended, so copy to a fresh regular List<String>
      List<String> tokens = new ArrayList<>();
      for (String token : targetTable.getQualifiedName()) {
        tokens.add(token);
      }
      tokens.add("rowid");
      SqlIdentifier targetTableRowIdColumnName =
              new SqlIdentifier(tokens, SqlParserPos.ZERO);

      sourceExpression.add(new SqlBasicCall(SqlStdOperatorTable.AS,
              new SqlNode[] {
                      new SqlBasicCall(new SqlUnresolvedFunction(
                                               new SqlIdentifier("OFFSET_IN_FRAGMENT",
                                                       SqlParserPos.ZERO),
                                               null,
                                               null,
                                               null,
                                               null,
                                               SqlFunctionCategory.USER_DEFINED_FUNCTION),
                              new SqlNode[] {targetTableRowIdColumnName},
                              SqlParserPos.ZERO),
                      new SqlIdentifier("EXPR$DELETE_OFFSET_IN_FRAGMENT", ZERO)},
              ZERO));

      select = new SqlSelect(SqlParserPos.ZERO,
              null,
              sourceExpression,
              update.getTargetTable(),
              update.getCondition(),
              null,
              null,
              null,
              null,
              null,
              null,
              null);
    }

    HeavyDBPlanner planner = getPlanner(allowSubqueryDecorrelation,
            parserOptions.isWatchdogEnabled());
    SqlNode node = null;
    try {
      node = planner.parse(select.toSqlString(CalciteSqlDialect.DEFAULT).getSql());
      node = planner.validate(node);
    } catch (Exception e) {
      HEAVYDBLOGGER.error("Error processing UPDATE rewrite, rewritten stmt was: "
              + select.toSqlString(CalciteSqlDialect.DEFAULT).getSql());
      throw e;
    }

    RelRoot root = planner.rel(node);
    LogicalProject project = (LogicalProject) root.project();

    ArrayList<String> fields = new ArrayList<String>();
    ArrayList<RexNode> nodes = new ArrayList<RexNode>();
    final RexBuilder builder = new HeavyDBRexBuilder(planner.getTypeFactory());

    for (SqlNode n : update.getTargetColumnList()) {
      if (n instanceof SqlIdentifier) {
        SqlIdentifier id = (SqlIdentifier) n;
        fields.add(id.names.get(id.names.size() - 1));
      } else {
        throw new RuntimeException("Unknown identifier type!");
      }
    }

    // The magical number here when processing the projection
    // is skipping the OFFSET_IN_FRAGMENT() expression used by
    // update and delete
    int idx = 0;
    for (RexNode exp : project.getProjects()) {
      if (applyRexCast && idx + 1 < project.getProjects().size()) {
        RelDataType expectedFieldType =
                targetTableType.getField(fields.get(idx), false, false).getType();
        boolean is_array_kind = exp.isA(ARRAY_VALUE);
        boolean is_func_kind = exp.isA(OTHER_FUNCTION);
        // runtime functions have expression kind == OTHER_FUNCTION, even if they
        // return an array
        if (!exp.getType().equals(expectedFieldType)
                && !(is_array_kind || is_func_kind)) {
          exp = builder.makeCast(expectedFieldType, exp);
        }
      }

      nodes.add(exp);
      idx++;
    }

    ArrayList<RexNode> inputs = new ArrayList<RexNode>();
    int n = 0;
    for (int i = 0; i < fields.size(); i++) {
      inputs.add(
              new RexInputRef(n, project.getRowType().getFieldList().get(n).getType()));
      n++;
    }

    fields.add("EXPR$DELETE_OFFSET_IN_FRAGMENT");
    inputs.add(new RexInputRef(n, project.getRowType().getFieldList().get(n).getType()));

    project = project.copy(
            project.getTraitSet(), project.getInput(), nodes, project.getRowType());

    LogicalTableModify modify = LogicalTableModify.create(targetTable,
            dummyModify.getCatalogReader(),
            project,
            Operation.UPDATE,
            fields,
            inputs,
            true);
    return RelRoot.of(modify, SqlKind.UPDATE);
  }

  RelRoot queryToRelNode(final String sql, final HeavyDBParserOptions parserOptions)
          throws SqlParseException, ValidationException, RelConversionException {
    final HeavyDBPlanner planner = getPlanner(
            true, parserOptions.isWatchdogEnabled());
    final SqlNode sqlNode = parseSql(sql, parserOptions.isLegacySyntax(), planner);
    return convertSqlToRelNode(sqlNode, planner, parserOptions);
  }

  RelRoot convertSqlToRelNode(final SqlNode sqlNode,
          HeavyDBPlanner planner,
          final HeavyDBParserOptions parserOptions)
          throws SqlParseException, ValidationException, RelConversionException {
    SqlNode node = sqlNode;
    boolean allowCorrelatedSubQueryExpansion = true;
    boolean patchUpdateToDelete = false;
    if (node.isA(DELETE)) {
      SqlDelete sqlDelete = (SqlDelete) node;
      node = new SqlUpdate(node.getParserPosition(),
              sqlDelete.getTargetTable(),
              SqlNodeList.EMPTY,
              SqlNodeList.EMPTY,
              sqlDelete.getCondition(),
              sqlDelete.getSourceSelect(),
              sqlDelete.getAlias());

      patchUpdateToDelete = true;
    }
    if (node.isA(UPDATE)) {
      SqlUpdate update = (SqlUpdate) node;
      update = (SqlUpdate) planner.validate(update);
      RelRoot root = rewriteUpdateAsSelect(update, parserOptions);

      if (patchUpdateToDelete) {
        LogicalTableModify modify = (LogicalTableModify) root.rel;

        try {
          Field f = TableModify.class.getDeclaredField("operation");
          f.setAccessible(true);
          f.set(modify, Operation.DELETE);
        } catch (Throwable e) {
          throw new RuntimeException(e);
        }

        root = RelRoot.of(modify, SqlKind.DELETE);
      }

      return root;
    }
    if (parserOptions.isLegacySyntax()) {
      // close original planner
      planner.close();
      // create a new one
      planner = getPlanner(allowCorrelatedSubQueryExpansion,
              parserOptions.isWatchdogEnabled());
      node = parseSql(
              node.toSqlString(CalciteSqlDialect.DEFAULT).toString(), false, planner);
    }

    SqlNode validateR = planner.validate(node);
    planner.setFilterPushDownInfo(parserOptions.getFilterPushDownInfo());
    // check to see if a view is involved in the query
    boolean foundView = false;
    SqlIdentifierCapturer capturer = captureIdentifiers(sqlNode);
    for (ImmutableList<String> names : capturer.selects) {
      HeavyDBSchema schema = new HeavyDBSchema(
              dataDir, this, dbPort, dbUser, sock_transport_properties, names.get(1));
      HeavyDBTable table = (HeavyDBTable) schema.getTable(names.get(0));
      if (null == table) {
        throw new RuntimeException("table/view not found: " + names.get(0));
      }
      if (table instanceof HeavyDBView) {
        foundView = true;
      }
    }
    RelRoot relRootNode = planner.getRelRoot(validateR);
    relRootNode = replaceIsTrue(planner.getTypeFactory(), relRootNode);
    RelNode planningInput = relRootNode.project();
    final List<RelHint> rootHints = relRootNode.hints;
    if (rootHints.stream().anyMatch(HeavyDBPlanner::pinsJoinOrder)) {
      planningInput = HeavyDBSqlToRelConverter.attachHintsToFirstHintable(
              planningInput, rootHints);
    }
    RelNode rootNode = planner.optimizeRATree(
            planningInput,
            parserOptions.isViewOptimizeEnabled(),
            foundView,
            allowExperimentalRewrites(parserOptions),
            parserOptions.hasBigintCount(),
            parserOptions.hasWindowFunctions(),
            parserOptions.isUnionEnabled(),
            parserOptions.nullDivByZero());
    relRootNode = replaceIsTrue(planner.getTypeFactory(),
            new RelRoot(rootNode,
                    relRootNode.validatedRowType,
                    relRootNode.kind,
                    relRootNode.fields,
                    relRootNode.collation,
                    relRootNode.hints));
    rootNode = relRootNode.rel;
    rootNode = HeavyDBSqlToRelConverter.attachHintsToFirstHintable(rootNode, relRootNode.hints);
    planner.close();
    RelRoot rr = new RelRoot(rootNode,
            relRootNode.validatedRowType,
            relRootNode.kind,
            relRootNode.fields,
            relRootNode.collation,
            relRootNode.hints);
    return rr;
  }

  private static RexNode collapseGuardedJoinKeys(RexNode expr, Join join) {
    if (!(expr instanceof RexCall)) {
      return expr;
    }
    final RexCall call = (RexCall) expr;
    if (call.getKind() == SqlKind.AND) {
      final List<RexNode> operands = new ArrayList<>();
      for (RexNode operand : call.getOperands()) {
        operands.add(collapseGuardedJoinKeys(operand, join));
      }
      return operands.equals(call.getOperands()) ? call
              : join.getCluster().getRexBuilder().makeCall(call.getOperator(), operands);
    }
    // Limit the recursive Calcite matcher to the guarded OR at a positive
    // conjunct. Never use a rewritten descendant of a nonmatching expression.
    if (call.getKind() != SqlKind.OR || call.getOperands().size() != 2
            || call.getOperands().stream().noneMatch(op -> op.getKind() == SqlKind.IS_TRUE)) {
      return expr;
    }
    final RexCall key = RelOptUtil.collapseExpandedIsNotDistinctFromExpr(
            call, join.getCluster().getRexBuilder());
    if (key.getKind() != SqlKind.IS_NOT_DISTINCT_FROM
            || !key.getOperands().stream().allMatch(op
                    -> op instanceof RexInputRef && SqlTypeUtil.inCharFamily(op.getType()))) {
      return expr;
    }
    final int leftFields = join.getLeft().getRowType().getFieldCount();
    final int a = ((RexInputRef) key.getOperands().get(0)).getIndex();
    final int b = ((RexInputRef) key.getOperands().get(1)).getIndex();
    if ((a < leftFields) == (b < leftFields)) {
      return expr;
    }
    // With one NOT NULL input there is no both-NULL match. In this positive
    // filter only, FALSE and UNKNOWN both discard the row. Ordinary equality
    // also avoids matching a nullable SQL NULL to a stored empty marker.
    if (key.getOperands().get(0).getType().isNullable()
            != key.getOperands().get(1).getType().isNullable()) {
      return join.getCluster().getRexBuilder().makeCall(
              SqlStdOperatorTable.EQUALS, key.getOperands());
    }
    return key;
  }

  static RelRoot replaceIsTrue(final RelDataTypeFactory typeFactory, RelRoot root) {
    final RexShuttle callShuttle = new RexShuttle() {
      RexBuilder builder = new HeavyDBRexBuilder(typeFactory);

      public RexNode visitCall(RexCall call) {
        call = (RexCall) super.visitCall(call);
        if (call.getKind() == SqlKind.IS_TRUE) {
          return builder.makeCall(SqlStdOperatorTable.AND,
                  builder.makeCall(
                          SqlStdOperatorTable.IS_NOT_NULL, call.getOperands().get(0)),
                  call.getOperands().get(0));
        } else if (call.getKind() == SqlKind.IS_NOT_TRUE) {
          return builder.makeCall(SqlStdOperatorTable.OR,
                  builder.makeCall(
                          SqlStdOperatorTable.IS_NULL, call.getOperands().get(0)),
                  builder.makeCall(SqlStdOperatorTable.NOT, call.getOperands().get(0)));
        } else if (call.getKind() == SqlKind.IS_FALSE) {
          return builder.makeCall(SqlStdOperatorTable.AND,
                  builder.makeCall(
                          SqlStdOperatorTable.IS_NOT_NULL, call.getOperands().get(0)),
                  builder.makeCall(SqlStdOperatorTable.NOT, call.getOperands().get(0)));
        } else if (call.getKind() == SqlKind.IS_NOT_FALSE) {
          return builder.makeCall(SqlStdOperatorTable.OR,
                  builder.makeCall(
                          SqlStdOperatorTable.IS_NULL, call.getOperands().get(0)),
                  call.getOperands().get(0));
        }

        return call;
      }
    };

    RelNode node = root.rel.accept(new RelShuttleImpl() {
      @Override
      public RelNode visit(LogicalFilter filter) {
        if (filter.getInput() instanceof Join) {
          final Join join = (Join) filter.getInput();
          if (join.getJoinType() == JoinRelType.INNER) {
            // SQL-to-Rel guards nullable equality with IS TRUE. Recover the join
            // key before the generic truth lowering hides it from the executor.
            final RexNode condition = collapseGuardedJoinKeys(filter.getCondition(), join);
            if (condition != filter.getCondition()) {
              filter = filter.copy(filter.getTraitSet(), join, condition);
            }
          }
        }
        return super.visit(filter);
      }

      @Override
      protected RelNode visitChild(RelNode parent, int i, RelNode child) {
        RelNode node = super.visitChild(parent, i, child);
        return node.accept(callShuttle);
      }
    });

    return new RelRoot(node,
            root.validatedRowType,
            root.kind,
            root.fields,
            root.collation,
            root.hints);
  }

  private SqlNode parseSql(String sql, final boolean legacy_syntax, Planner planner)
          throws SqlParseException {
    SqlNode parseR = null;
    try {
      parseR = planner.parse(sql);
      HEAVYDBLOGGER.debug(" node is \n" + parseR.toString());
    } catch (SqlParseException ex) {
      HEAVYDBLOGGER.error("failed to parse SQL '" + sql + "' \n" + ex.toString());
      throw ex;
    }

    if (!legacy_syntax) {
      return parseR;
    }

    RelDataTypeFactory typeFactory = planner.getTypeFactory();
    SqlSelect select_node = null;
    if (parseR instanceof SqlSelect) {
      select_node = (SqlSelect) parseR;
      desugar(select_node, typeFactory);
    } else if (parseR instanceof SqlOrderBy) {
      SqlOrderBy order_by_node = (SqlOrderBy) parseR;
      if (order_by_node.query instanceof SqlSelect) {
        select_node = (SqlSelect) order_by_node.query;
        SqlOrderBy new_order_by_node = desugar(select_node, order_by_node, typeFactory);
        if (new_order_by_node != null) {
          return new_order_by_node;
        }
      } else if (order_by_node.query instanceof SqlWith) {
        SqlWith old_with_node = (SqlWith) order_by_node.query;
        if (old_with_node.body instanceof SqlSelect) {
          select_node = (SqlSelect) old_with_node.body;
          desugar(select_node, typeFactory);
        }
      }
    } else if (parseR instanceof SqlWith) {
      SqlWith old_with_node = (SqlWith) parseR;
      if (old_with_node.body instanceof SqlSelect) {
        select_node = (SqlSelect) old_with_node.body;
        desugar(select_node, typeFactory);
      }
    }
    return parseR;
  }

  private void desugar(SqlSelect select_node, RelDataTypeFactory typeFactory) {
    desugar(select_node, null, typeFactory);
  }

  private SqlNode expandCase(SqlCase old_case_node, RelDataTypeFactory typeFactory) {
    SqlNodeList newWhenList =
            new SqlNodeList(old_case_node.getWhenOperands().getParserPosition());
    SqlNodeList newThenList =
            new SqlNodeList(old_case_node.getThenOperands().getParserPosition());
    java.util.Map<String, SqlNode> id_to_expr = new java.util.HashMap<String, SqlNode>();
    for (SqlNode node : old_case_node.getWhenOperands()) {
      SqlNode newCall = expand(node, id_to_expr, typeFactory);
      if (null != newCall) {
        newWhenList.add(newCall);
      } else {
        newWhenList.add(node);
      }
    }
    for (SqlNode node : old_case_node.getThenOperands()) {
      SqlNode newCall = expand(node, id_to_expr, typeFactory);
      if (null != newCall) {
        newThenList.add(newCall);
      } else {
        newThenList.add(node);
      }
    }
    SqlNode new_else_operand = old_case_node.getElseOperand();
    if (null != new_else_operand) {
      SqlNode candidate_else_operand =
              expand(old_case_node.getElseOperand(), id_to_expr, typeFactory);
      if (null != candidate_else_operand) {
        new_else_operand = candidate_else_operand;
      }
    }
    SqlNode new_value_operand = old_case_node.getValueOperand();
    if (null != new_value_operand) {
      SqlNode candidate_value_operand =
              expand(old_case_node.getValueOperand(), id_to_expr, typeFactory);
      if (null != candidate_value_operand) {
        new_value_operand = candidate_value_operand;
      }
    }
    SqlNode newCaseNode = SqlCase.createSwitched(old_case_node.getParserPosition(),
            new_value_operand,
            newWhenList,
            newThenList,
            new_else_operand);
    return newCaseNode;
  }

  private SqlOrderBy desugar(SqlSelect select_node,
          SqlOrderBy order_by_node,
          RelDataTypeFactory typeFactory) {
    HEAVYDBLOGGER.debug("desugar: before: " + select_node.toString());
    desugarExpression(select_node.getFrom(), typeFactory);
    desugarExpression(select_node.getWhere(), typeFactory);
    SqlNodeList select_list = select_node.getSelectList();
    SqlNodeList new_select_list = new SqlNodeList(select_list.getParserPosition());
    java.util.Map<String, SqlNode> id_to_expr = new java.util.HashMap<String, SqlNode>();
    for (SqlNode proj : select_list) {
      if (!(proj instanceof SqlBasicCall)) {
        if (proj instanceof SqlCase) {
          new_select_list.add(expandCase((SqlCase) proj, typeFactory));
        } else {
          new_select_list.add(proj);
        }
      } else {
        assert proj instanceof SqlBasicCall;
        SqlBasicCall proj_call = (SqlBasicCall) proj;
        if (proj_call.getOperandList().size() > 0) {
          for (int i = 0; i < proj_call.getOperandList().size(); i++) {
            if (proj_call.operand(i) instanceof SqlCase) {
              SqlNode new_op = expandCase(proj_call.operand(i), typeFactory);
              proj_call.setOperand(i, new_op);
            }
          }
        }
        new_select_list.add(expand(proj_call, id_to_expr, typeFactory));
      }
    }
    select_node.setSelectList(new_select_list);
    SqlNodeList group_by_list = select_node.getGroup();
    if (group_by_list != null) {
      select_node.setGroupBy(expand(group_by_list, id_to_expr, typeFactory));
    }
    SqlNode having = select_node.getHaving();
    if (having != null) {
      expand(having, id_to_expr, typeFactory);
    }
    SqlOrderBy new_order_by_node = null;
    if (order_by_node != null && order_by_node.orderList != null
            && order_by_node.orderList.size() > 0) {
      SqlNodeList new_order_by_list =
              expand(order_by_node.orderList, id_to_expr, typeFactory);
      new_order_by_node = new SqlOrderBy(order_by_node.getParserPosition(),
              select_node,
              new_order_by_list,
              order_by_node.offset,
              order_by_node.fetch);
    }

    HEAVYDBLOGGER.debug("desugar:  after: " + select_node.toString());
    return new_order_by_node;
  }

  private void desugarExpression(SqlNode node, RelDataTypeFactory typeFactory) {
    if (node instanceof SqlSelect) {
      desugar((SqlSelect) node, typeFactory);
      return;
    }
    if (!(node instanceof SqlBasicCall)) {
      return;
    }
    SqlBasicCall basic_call = (SqlBasicCall) node;
    for (SqlNode operator : basic_call.getOperandList()) {
      if (operator instanceof SqlOrderBy) {
        desugarExpression(((SqlOrderBy) operator).query, typeFactory);
      } else {
        desugarExpression(operator, typeFactory);
      }
    }
  }

  private SqlNode expand(final SqlNode node,
          final java.util.Map<String, SqlNode> id_to_expr,
          RelDataTypeFactory typeFactory) {
    HEAVYDBLOGGER.debug("expand: " + node.toString());
    if (node instanceof SqlBasicCall) {
      SqlBasicCall node_call = (SqlBasicCall) node;
      List<SqlNode> operands = node_call.getOperandList();
      for (int i = 0; i < operands.size(); ++i) {
        node_call.setOperand(i, expand(operands.get(i), id_to_expr, typeFactory));
      }
      SqlNode expanded_variance = expandVariance(node_call, typeFactory);
      if (expanded_variance != null) {
        return expanded_variance;
      }
      SqlNode expanded_covariance = expandCovariance(node_call, typeFactory);
      if (expanded_covariance != null) {
        return expanded_covariance;
      }
      SqlNode expanded_correlation = expandCorrelation(node_call, typeFactory);
      if (expanded_correlation != null) {
        return expanded_correlation;
      }
    }
    if (node instanceof SqlSelect) {
      SqlSelect select_node = (SqlSelect) node;
      desugar(select_node, typeFactory);
    }
    return node;
  }

  private SqlNodeList expand(final SqlNodeList group_by_list,
          final java.util.Map<String, SqlNode> id_to_expr,
          RelDataTypeFactory typeFactory) {
    SqlNodeList new_group_by_list = new SqlNodeList(new SqlParserPos(-1, -1));
    for (SqlNode group_by : group_by_list) {
      if (!(group_by instanceof SqlIdentifier)) {
        new_group_by_list.add(expand(group_by, id_to_expr, typeFactory));
        continue;
      }
      SqlIdentifier group_by_id = ((SqlIdentifier) group_by);
      if (id_to_expr.containsKey(group_by_id.toString())) {
        new_group_by_list.add(id_to_expr.get(group_by_id.toString()));
      } else {
        new_group_by_list.add(group_by);
      }
    }
    return new_group_by_list;
  }

  private SqlNode expandVariance(
          final SqlBasicCall proj_call, RelDataTypeFactory typeFactory) {
    // Expand variance aggregates that are not supported natively
    if (proj_call.operandCount() != 1) {
      return null;
    }
    boolean biased;
    boolean sqrt;
    boolean flt;
    if (proj_call.getOperator().isName("STDDEV_POP", false)) {
      biased = true;
      sqrt = true;
      flt = false;
    } else if (proj_call.getOperator().getName().equalsIgnoreCase("STDDEV_POP_FLOAT")) {
      biased = true;
      sqrt = true;
      flt = true;
    } else if (proj_call.getOperator().isName("STDDEV_SAMP", false)
            || proj_call.getOperator().getName().equalsIgnoreCase("STDDEV")) {
      biased = false;
      sqrt = true;
      flt = false;
    } else if (proj_call.getOperator().getName().equalsIgnoreCase("STDDEV_SAMP_FLOAT")
            || proj_call.getOperator().getName().equalsIgnoreCase("STDDEV_FLOAT")) {
      biased = false;
      sqrt = true;
      flt = true;
    } else if (proj_call.getOperator().isName("VAR_POP", false)) {
      biased = true;
      sqrt = false;
      flt = false;
    } else if (proj_call.getOperator().getName().equalsIgnoreCase("VAR_POP_FLOAT")) {
      biased = true;
      sqrt = false;
      flt = true;
    } else if (proj_call.getOperator().isName("VAR_SAMP", false)
            || proj_call.getOperator().getName().equalsIgnoreCase("VARIANCE")) {
      biased = false;
      sqrt = false;
      flt = false;
    } else if (proj_call.getOperator().getName().equalsIgnoreCase("VAR_SAMP_FLOAT")
            || proj_call.getOperator().getName().equalsIgnoreCase("VARIANCE_FLOAT")) {
      biased = false;
      sqrt = false;
      flt = true;
    } else {
      return null;
    }
    final SqlNode operand = proj_call.operand(0);
    final SqlParserPos pos = proj_call.getParserPosition();
    SqlNode expanded_proj_call =
            expandVariance(pos, operand, biased, sqrt, flt, typeFactory);
    HEAVYDBLOGGER.debug("Expanded select_list SqlCall: " + proj_call.toString());
    HEAVYDBLOGGER.debug("to : " + expanded_proj_call.toString());
    return expanded_proj_call;
  }

  private SqlNode expandVariance(final SqlParserPos pos,
          final SqlNode operand,
          boolean biased,
          boolean sqrt,
          boolean flt,
          RelDataTypeFactory typeFactory) {
    // stddev_pop(x) ==>
    // power(
    // (sum(x * x) - sum(x) * sum(x) / (case count(x) when 0 then NULL else count(x)
    // end)) / (case count(x) when 0 then NULL else count(x) end), .5)
    //
    // stddev_samp(x) ==>
    // power(
    // (sum(x * x) - sum(x) * sum(x) / (case count(x) when 0 then NULL else count(x)
    // )) / ((case count(x) when 1 then NULL else count(x) - 1 end)), .5)
    //
    // var_pop(x) ==>
    // (sum(x * x) - sum(x) * sum(x) / ((case count(x) when 0 then NULL else
    // count(x)
    // end))) / ((case count(x) when 0 then NULL else count(x) end))
    //
    // var_samp(x) ==>
    // (sum(x * x) - sum(x) * sum(x) / ((case count(x) when 0 then NULL else
    // count(x)
    // end))) / ((case count(x) when 1 then NULL else count(x) - 1 end))
    //
    final SqlNode arg = SqlStdOperatorTable.CAST.createCall(pos,
            operand,
            SqlTypeUtil.convertTypeToSpec(typeFactory.createSqlType(
                    flt ? SqlTypeName.FLOAT : SqlTypeName.DOUBLE)));
    final SqlNode argSquared = SqlStdOperatorTable.MULTIPLY.createCall(pos, arg, arg);
    final SqlNode sumArgSquared = SqlStdOperatorTable.SUM.createCall(pos, argSquared);
    final SqlNode sum = SqlStdOperatorTable.SUM.createCall(pos, arg);
    final SqlNode sumSquared = SqlStdOperatorTable.MULTIPLY.createCall(pos, sum, sum);
    final SqlNode count = SqlStdOperatorTable.COUNT.createCall(pos, arg);
    final SqlLiteral nul = SqlLiteral.createNull(pos);
    final SqlNumericLiteral zero = SqlLiteral.createExactNumeric("0", pos);
    final SqlNode countEqZero = SqlStdOperatorTable.EQUALS.createCall(pos, count, zero);
    SqlNodeList whenList = new SqlNodeList(pos);
    SqlNodeList thenList = new SqlNodeList(pos);
    whenList.add(countEqZero);
    thenList.add(nul);
    final SqlNode int_denominator = SqlStdOperatorTable.CASE.createCall(
            null, pos, null, whenList, thenList, count);
    final SqlNode denominator = SqlStdOperatorTable.CAST.createCall(pos,
            int_denominator,
            SqlTypeUtil.convertTypeToSpec(typeFactory.createSqlType(
                    flt ? SqlTypeName.FLOAT : SqlTypeName.DOUBLE)));
    final SqlNode avgSumSquared =
            SqlStdOperatorTable.DIVIDE.createCall(pos, sumSquared, denominator);
    final SqlNode diff =
            SqlStdOperatorTable.MINUS.createCall(pos, sumArgSquared, avgSumSquared);
    final SqlNode denominator1;
    if (biased) {
      denominator1 = denominator;
    } else {
      final SqlNumericLiteral one = SqlLiteral.createExactNumeric("1", pos);
      final SqlNode countEqOne = SqlStdOperatorTable.EQUALS.createCall(pos, count, one);
      final SqlNode countMinusOne = SqlStdOperatorTable.MINUS.createCall(pos, count, one);
      SqlNodeList whenList1 = new SqlNodeList(pos);
      SqlNodeList thenList1 = new SqlNodeList(pos);
      whenList1.add(countEqOne);
      thenList1.add(nul);
      final SqlNode int_denominator1 = SqlStdOperatorTable.CASE.createCall(
              null, pos, null, whenList1, thenList1, countMinusOne);
      denominator1 = SqlStdOperatorTable.CAST.createCall(pos,
              int_denominator1,
              SqlTypeUtil.convertTypeToSpec(typeFactory.createSqlType(
                      flt ? SqlTypeName.FLOAT : SqlTypeName.DOUBLE)));
    }
    final SqlNode div = SqlStdOperatorTable.DIVIDE.createCall(pos, diff, denominator1);
    SqlNode result = div;
    if (sqrt) {
      final SqlNumericLiteral half = SqlLiteral.createExactNumeric("0.5", pos);
      result = SqlStdOperatorTable.POWER.createCall(pos, div, half);
    }
    return SqlStdOperatorTable.CAST.createCall(pos,
            result,
            SqlTypeUtil.convertTypeToSpec(typeFactory.createSqlType(
                    flt ? SqlTypeName.FLOAT : SqlTypeName.DOUBLE)));
  }

  private SqlNode expandCovariance(
          final SqlBasicCall proj_call, RelDataTypeFactory typeFactory) {
    // Expand covariance aggregates
    if (proj_call.operandCount() != 2) {
      return null;
    }
    boolean pop;
    boolean flt;
    if (proj_call.getOperator().isName("COVAR_POP", false)) {
      pop = true;
      flt = false;
    } else if (proj_call.getOperator().isName("COVAR_SAMP", false)) {
      pop = false;
      flt = false;
    } else if (proj_call.getOperator().getName().equalsIgnoreCase("COVAR_POP_FLOAT")) {
      pop = true;
      flt = true;
    } else if (proj_call.getOperator().getName().equalsIgnoreCase("COVAR_SAMP_FLOAT")) {
      pop = false;
      flt = true;
    } else {
      return null;
    }
    final SqlNode operand0 = proj_call.operand(0);
    final SqlNode operand1 = proj_call.operand(1);
    final SqlParserPos pos = proj_call.getParserPosition();
    SqlNode expanded_proj_call =
            expandCovariance(pos, operand0, operand1, pop, flt, typeFactory);
    HEAVYDBLOGGER.debug("Expanded select_list SqlCall: " + proj_call.toString());
    HEAVYDBLOGGER.debug("to : " + expanded_proj_call.toString());
    return expanded_proj_call;
  }

  private SqlNode expandCovariance(SqlParserPos pos,
          final SqlNode operand0,
          final SqlNode operand1,
          boolean pop,
          boolean flt,
          RelDataTypeFactory typeFactory) {
    // covar_pop(x, y) ==> avg(x * y) - avg(x) * avg(y)
    // covar_samp(x, y) ==> (sum(x * y) - sum(x) * avg(y))
    // ((case count(x) when 1 then NULL else count(x) - 1 end))
    final SqlNode arg0 = SqlStdOperatorTable.CAST.createCall(operand0.getParserPosition(),
            operand0,
            SqlTypeUtil.convertTypeToSpec(typeFactory.createSqlType(
                    flt ? SqlTypeName.FLOAT : SqlTypeName.DOUBLE)));
    final SqlNode arg1 = SqlStdOperatorTable.CAST.createCall(operand1.getParserPosition(),
            operand1,
            SqlTypeUtil.convertTypeToSpec(typeFactory.createSqlType(
                    flt ? SqlTypeName.FLOAT : SqlTypeName.DOUBLE)));
    final SqlNode mulArg = SqlStdOperatorTable.MULTIPLY.createCall(pos, arg0, arg1);
    final SqlNode avgArg1 = SqlStdOperatorTable.AVG.createCall(pos, arg1);
    if (pop) {
      final SqlNode avgMulArg = SqlStdOperatorTable.AVG.createCall(pos, mulArg);
      final SqlNode avgArg0 = SqlStdOperatorTable.AVG.createCall(pos, arg0);
      final SqlNode mulAvgAvg =
              SqlStdOperatorTable.MULTIPLY.createCall(pos, avgArg0, avgArg1);
      final SqlNode covarPop =
              SqlStdOperatorTable.MINUS.createCall(pos, avgMulArg, mulAvgAvg);
      return SqlStdOperatorTable.CAST.createCall(pos,
              covarPop,
              SqlTypeUtil.convertTypeToSpec(typeFactory.createSqlType(
                      flt ? SqlTypeName.FLOAT : SqlTypeName.DOUBLE)));
    }
    final SqlNode sumMulArg = SqlStdOperatorTable.SUM.createCall(pos, mulArg);
    final SqlNode sumArg0 = SqlStdOperatorTable.SUM.createCall(pos, arg0);
    final SqlNode mulSumAvg =
            SqlStdOperatorTable.MULTIPLY.createCall(pos, sumArg0, avgArg1);
    final SqlNode sub = SqlStdOperatorTable.MINUS.createCall(pos, sumMulArg, mulSumAvg);
    final SqlNode count = SqlStdOperatorTable.COUNT.createCall(pos, operand0);
    final SqlNumericLiteral one = SqlLiteral.createExactNumeric("1", pos);
    final SqlNode countEqOne = SqlStdOperatorTable.EQUALS.createCall(pos, count, one);
    final SqlNode countMinusOne = SqlStdOperatorTable.MINUS.createCall(pos, count, one);
    final SqlLiteral nul = SqlLiteral.createNull(pos);
    SqlNodeList whenList1 = new SqlNodeList(pos);
    SqlNodeList thenList1 = new SqlNodeList(pos);
    whenList1.add(countEqOne);
    thenList1.add(nul);
    final SqlNode int_denominator = SqlStdOperatorTable.CASE.createCall(
            null, pos, null, whenList1, thenList1, countMinusOne);
    final SqlNode denominator = SqlStdOperatorTable.CAST.createCall(pos,
            int_denominator,
            SqlTypeUtil.convertTypeToSpec(typeFactory.createSqlType(
                    flt ? SqlTypeName.FLOAT : SqlTypeName.DOUBLE)));
    final SqlNode covarSamp =
            SqlStdOperatorTable.DIVIDE.createCall(pos, sub, denominator);
    return SqlStdOperatorTable.CAST.createCall(pos,
            covarSamp,
            SqlTypeUtil.convertTypeToSpec(typeFactory.createSqlType(
                    flt ? SqlTypeName.FLOAT : SqlTypeName.DOUBLE)));
  }

  private SqlNode expandCorrelation(
          final SqlBasicCall proj_call, RelDataTypeFactory typeFactory) {
    // Expand correlation coefficient
    if (proj_call.operandCount() != 2) {
      return null;
    }
    boolean flt;
    if (proj_call.getOperator().isName("CORR", false)
            || proj_call.getOperator().getName().equalsIgnoreCase("CORRELATION")) {
      // expand correlation coefficient
      flt = false;
    } else if (proj_call.getOperator().getName().equalsIgnoreCase("CORR_FLOAT")
            || proj_call.getOperator().getName().equalsIgnoreCase("CORRELATION_FLOAT")) {
      // expand correlation coefficient
      flt = true;
    } else {
      return null;
    }
    // corr(x, y) ==> (avg(x * y) - avg(x) * avg(y)) / (stddev_pop(x) *
    // stddev_pop(y))
    // ==> covar_pop(x, y) / (stddev_pop(x) * stddev_pop(y))
    final SqlNode operand0 = proj_call.operand(0);
    final SqlNode operand1 = proj_call.operand(1);
    final SqlParserPos pos = proj_call.getParserPosition();
    SqlNode covariance =
            expandCovariance(pos, operand0, operand1, true, flt, typeFactory);
    SqlNode stddev0 = expandVariance(pos, operand0, true, true, flt, typeFactory);
    SqlNode stddev1 = expandVariance(pos, operand1, true, true, flt, typeFactory);
    final SqlNode mulStddev =
            SqlStdOperatorTable.MULTIPLY.createCall(pos, stddev0, stddev1);
    final SqlNumericLiteral zero = SqlLiteral.createExactNumeric("0.0", pos);
    final SqlNode mulStddevEqZero =
            SqlStdOperatorTable.EQUALS.createCall(pos, mulStddev, zero);
    final SqlLiteral nul = SqlLiteral.createNull(pos);
    SqlNodeList whenList1 = new SqlNodeList(pos);
    SqlNodeList thenList1 = new SqlNodeList(pos);
    whenList1.add(mulStddevEqZero);
    thenList1.add(nul);
    final SqlNode denominator = SqlStdOperatorTable.CASE.createCall(
            null, pos, null, whenList1, thenList1, mulStddev);
    final SqlNode expanded_proj_call =
            SqlStdOperatorTable.DIVIDE.createCall(pos, covariance, denominator);
    HEAVYDBLOGGER.debug("Expanded select_list SqlCall: " + proj_call.toString());
    HEAVYDBLOGGER.debug("to : " + expanded_proj_call.toString());
    return expanded_proj_call;
  }

  public SqlIdentifierCapturer captureIdentifiers(String sql, boolean legacy_syntax)
          throws SqlParseException {
    try {
      Planner planner = getPlanner();
      SqlNode node = parseSql(sql, legacy_syntax, planner);
      return captureIdentifiers(node);
    } catch (Exception | Error e) {
      HEAVYDBLOGGER.error("Error parsing sql: " + sql, e);
      return new SqlIdentifierCapturer();
    }
  }

  public SqlIdentifierCapturer captureIdentifiers(SqlNode node) throws SqlParseException {
    try {
      SqlIdentifierCapturer capturer = new SqlIdentifierCapturer();
      capturer.scan(node);
      capturer.selects = addDbContextIfMissing(capturer.selects);
      capturer.updates = addDbContextIfMissing(capturer.updates);
      capturer.deletes = addDbContextIfMissing(capturer.deletes);
      capturer.inserts = addDbContextIfMissing(capturer.inserts);
      return capturer;
    } catch (Exception | Error e) {
      HEAVYDBLOGGER.error("Error parsing sql: " + node, e);
      return new SqlIdentifierCapturer();
    }
  }

  private Set<ImmutableList<String>> addDbContextIfMissing(
          Set<ImmutableList<String>> names) {
    Set<ImmutableList<String>> result = new HashSet<>();
    for (ImmutableList<String> name : names) {
      if (name.size() == 1) {
        result.add(new ImmutableList.Builder<String>()
                           .addAll(name)
                           .add(dbUser.getDB())
                           .build());
      } else {
        result.add(name);
      }
    }
    return result;
  }

  public int getCallCount() {
    return callCount;
  }

  protected RelDataTypeSystem createTypeSystem() {
    final HeavyDBTypeSystem typeSystem = new HeavyDBTypeSystem();
    return typeSystem;
  }

  private static class ExpressionListedInSelectClauseChecker
          extends SqlBasicVisitor<Void> {
    @Override
    public Void visit(SqlCall call) {
      if (call instanceof SqlSelect) {
        SqlSelect selectNode = (SqlSelect) call;
        String targetString = targetExpression.toString();
        for (SqlNode listedNode : selectNode.getSelectList()) {
          if (listedNode.toString().contains(targetString)) {
            throw Util.FoundOne.NULL;
          }
        }
      }
      return super.visit(call);
    }

    boolean containsExpression(SqlNode node, SqlNode targetExpression) {
      try {
        this.targetExpression = targetExpression;
        node.accept(this);
        return false;
      } catch (Util.FoundOne e) {
        return true;
      }
    }

    SqlNode targetExpression;
  }

  private static class ExpressionListedAsChildOROperatorChecker
          extends SqlBasicVisitor<Void> {
    @Override
    public Void visit(SqlCall call) {
      if (call instanceof SqlBasicCall) {
        SqlBasicCall basicCall = (SqlBasicCall) call;
        if (basicCall.getKind() == SqlKind.OR) {
          String targetString = targetExpression.toString();
          for (SqlNode listedOperand : basicCall.getOperandList()) {
            if (listedOperand.toString().contains(targetString)) {
              throw Util.FoundOne.NULL;
            }
          }
        }
      }
      return super.visit(call);
    }

    boolean containsExpression(SqlNode node, SqlNode targetExpression) {
      try {
        this.targetExpression = targetExpression;
        node.accept(this);
        return false;
      } catch (Util.FoundOne e) {
        return true;
      }
    }

    SqlNode targetExpression;
  }

  private static class JoinOperatorChecker extends SqlBasicVisitor<Void> {
    Set<SqlBasicCall> targetCalls = new HashSet<>();

    public boolean isEqualityJoinOperator(SqlBasicCall basicCall) {
      if (null != basicCall) {
        if (basicCall.getOperandList().size() == 2
                && (basicCall.getKind() == SqlKind.EQUALS
                        || basicCall.getKind() == SqlKind.NOT_EQUALS)
                && basicCall.operand(0) instanceof SqlIdentifier
                && basicCall.operand(1) instanceof SqlIdentifier) {
          return true;
        }
      }
      return false;
    }

    @Override
    public Void visit(SqlCall call) {
      if (call instanceof SqlBasicCall) {
        targetCalls.add((SqlBasicCall) call);
      }
      for (SqlNode node : call.getOperandList()) {
        if (null != node && !targetCalls.contains(node)) {
          node.accept(this);
        }
      }
      return super.visit(call);
    }

    boolean containsExpression(SqlNode node) {
      try {
        if (null != node) {
          node.accept(this);
          for (SqlBasicCall basicCall : targetCalls) {
            if (isEqualityJoinOperator(basicCall)) {
              throw Util.FoundOne.NULL;
            }
          }
        }
        return false;
      } catch (Util.FoundOne e) {
        return true;
      }
    }
  }

  // this visitor checks whether a parse tree contains at least one
  // specific SQL operator we have an interest in
  // (do not count the accurate # operators we found)
  private static class FindSqlOperator extends SqlBasicVisitor<Void> {
    @Override
    public Void visit(SqlCall call) {
      if (call instanceof SqlBasicCall) {
        SqlBasicCall basicCall = (SqlBasicCall) call;
        if (basicCall.getKind().equals(targetKind)) {
          throw Util.FoundOne.NULL;
        }
      }
      return super.visit(call);
    }

    boolean containsSqlOperator(SqlNode node, SqlKind operatorKind) {
      try {
        targetKind = operatorKind;
        node.accept(this);
        return false;
      } catch (Util.FoundOne e) {
        return true;
      }
    }

    private SqlKind targetKind;
  }

  public void tableAliasFinder(SqlNode sqlNode, Map<String, String> tableAliasMap) {
    final SqlVisitor<Void> aliasCollector = new SqlBasicVisitor<Void>() {
      @Override
      public Void visit(SqlCall call) {
        if (call instanceof SqlBasicCall) {
          SqlBasicCall basicCall = (SqlBasicCall) call;
          if (basicCall.getKind() == SqlKind.AS) {
            if (basicCall.operand(0) instanceof SqlIdentifier) {
              // we need to check whether basicCall's the first operand is SqlIdentifier
              // since sometimes it represents non column identifier like SqlSelect
              SqlIdentifier colNameIdentifier = (SqlIdentifier) basicCall.operand(0);
              String tblName = colNameIdentifier.names.size() == 1
                      ? colNameIdentifier.names.get(0)
                      : colNameIdentifier.names.get(1);
              tableAliasMap.put(basicCall.operand(1).toString(), tblName);
            }
          }
        }
        return super.visit(call);
      }
    };
    sqlNode.accept(aliasCollector);
  }
}
