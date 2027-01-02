/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package com.mapd.calcite.parser;

import static com.mapd.parser.server.ExtensionFunction.*;

import static org.apache.calcite.util.Static.RESOURCE;

import com.google.common.base.Predicate;
import com.google.common.collect.ImmutableList;
import com.mapd.parser.extension.ddl.SqlFirstLastValueInFrame;
import com.mapd.parser.extension.ddl.SqlLeadLag;
import com.mapd.parser.extension.ddl.SqlNthValueInFrame;
import com.mapd.parser.server.ExtensionFunction;
import com.mapd.parser.server.ExtensionFunction.ExtArgumentType;

import org.apache.calcite.rel.metadata.RelColumnMapping;
import org.apache.calcite.rel.type.RelDataType;
import org.apache.calcite.rel.type.RelDataTypeFactory;
import org.apache.calcite.rel.type.RelDataTypeFactory.FieldInfoBuilder;
import org.apache.calcite.runtime.Resources;
import org.apache.calcite.runtime.Resources.BaseMessage;
import org.apache.calcite.runtime.Resources.ExInst;
import org.apache.calcite.schema.FunctionParameter;
import org.apache.calcite.sql.SqlAggFunction;
import org.apache.calcite.sql.SqlCall;
import org.apache.calcite.sql.SqlCallBinding;
import org.apache.calcite.sql.SqlDynamicParam;
import org.apache.calcite.sql.SqlFunction;
import org.apache.calcite.sql.HeavyDBDefaultArgInjector;
import org.apache.calcite.sql.SqlFunctionCategory;
import org.apache.calcite.sql.SqlIdentifier;
import org.apache.calcite.sql.SqlIntervalQualifier;
import org.apache.calcite.sql.SqlKind;
import org.apache.calcite.sql.SqlLiteral;
import org.apache.calcite.sql.SqlNode;
import org.apache.calcite.sql.SqlOperandCountRange;
import org.apache.calcite.sql.SqlOperator;
import org.apache.calcite.sql.SqlOperatorBinding;
import org.apache.calcite.sql.SqlOperatorTable;
import org.apache.calcite.sql.SqlSyntax;
import org.apache.calcite.sql.SqlTableFunction;
import org.apache.calcite.sql.SqlUtil;
import org.apache.calcite.sql.SqlWriter;
import org.apache.calcite.sql.fun.SqlArrayValueConstructor;
import org.apache.calcite.sql.fun.SqlStdOperatorTable;
import org.apache.calcite.sql.parser.SqlParserPos;
import org.apache.calcite.sql.type.InferTypes;
import org.apache.calcite.sql.type.OperandTypes;
import org.apache.calcite.sql.type.ReturnTypes;
import org.apache.calcite.sql.type.SameOperandTypeChecker;
import org.apache.calcite.sql.type.SqlOperandCountRanges;
import org.apache.calcite.sql.type.SqlReturnTypeInference;
import org.apache.calcite.sql.type.SqlTypeFamily;
import org.apache.calcite.sql.type.SqlTypeName;
import org.apache.calcite.sql.type.SqlTypeTransforms;
import org.apache.calcite.sql.type.SqlTypeUtil;
import org.apache.calcite.sql.util.ChainedSqlOperatorTable;
import org.apache.calcite.sql.util.ListSqlOperatorTable;
import org.apache.calcite.sql.validate.SqlNameMatcher;
import org.apache.calcite.sql.validate.SqlValidator;
import org.apache.calcite.sql.validate.SqlValidatorException;
import org.apache.calcite.sql.validate.SqlValidatorImpl;
import org.apache.calcite.sql.validate.SqlValidatorScope;
import org.apache.calcite.util.Optionality;
import org.checkerframework.checker.nullness.qual.Nullable;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.Arrays;
import java.util.EnumSet;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

class CaseInsensitiveListSqlOperatorTable extends ListSqlOperatorTable {
  @Override
  public void lookupOperatorOverloads(SqlIdentifier opName,
          SqlFunctionCategory category,
          SqlSyntax syntax,
          List<SqlOperator> operatorList,
          SqlNameMatcher nameMatcher) {
    for (SqlOperator operator : this.getOperatorList()) {
      if (operator.getSyntax() != syntax) {
        continue;
      }
      if (!opName.isSimple()
              || !nameMatcher.matches(operator.getName(), opName.getSimple())) {
        continue;
      }
      SqlFunctionCategory functionCategory;
      if (operator instanceof SqlFunction) {
        functionCategory = ((SqlFunction) operator).getFunctionType();
      } else {
        functionCategory = SqlFunctionCategory.SYSTEM;
      }
      if (category != functionCategory
              && category != SqlFunctionCategory.USER_DEFINED_FUNCTION) {
        continue;
      }
      operatorList.add(operator);
    }
  }
}

/**
 * HeavyDB's SQL operator table. Registers the standard SQL operator table plus
 * HeavyDB's own built-in and extension functions/operators.
 */
public class HeavyDBSqlOperatorTable extends ChainedSqlOperatorTable {
  public static final SqlArrayValueConstructorAllowingEmpty ARRAY_VALUE_CONSTRUCTOR =
          new SqlArrayValueConstructorAllowingEmpty();
  public static final SqlFunction TRY_CAST = new TryCast();

  static {
    try {

      SqlStdOperatorTable.instance().register(ARRAY_VALUE_CONSTRUCTOR);

    } catch (Exception e) {
      throw new RuntimeException(e);
    }

    // register our approx count distinct against std table
    // SqlStdOperatorTable.instance().register(new ApproxCountDistinct());
  }

  final static Logger HEAVYDBLOGGER =
          LoggerFactory.getLogger(HeavyDBSqlOperatorTable.class);

  // ~ Instance fields --------------------------------------------------------
  /** The list operator table this instance chains onto {@code parentTable}. */
  private final ListSqlOperatorTable listOpTab;

  // ~ Constructors -----------------------------------------------------------
  public HeavyDBSqlOperatorTable(SqlOperatorTable parentTable) {
    super(ImmutableList.of(parentTable, new CaseInsensitiveListSqlOperatorTable()));
    listOpTab = (ListSqlOperatorTable) tableList.get(1);
  }

  /**
   * Adds an operator to this table.
   *
   * @param op
   */
  public void addOperator(SqlOperator op) {
    listOpTab.add(op);
  }

  private static RelDataType geometryReturnType(SqlOperatorBinding opBinding) {
    final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
    boolean nullable = false;
    for (int i = 0; i < opBinding.getOperandCount(); i++) {
      nullable |= opBinding.getOperandType(i).isNullable();
    }
    return typeFactory.createTypeWithNullability(
            typeFactory.createSqlType(SqlTypeName.GEOMETRY), nullable);
  }

  public void addUDF(final Map<String, ExtensionFunction> extSigs) {
    // Don't use anonymous inner classes. They can't be instantiated
    // using reflection when we are deserializing from JSON.
    addOperator(new MyUDFFunction());
    addOperator(new PgUnnest());
    addOperator(new Any());
    addOperator(new All());
    addOperator(new DotProduct());
    addOperator(new Now());
    addOperator(new Datetime());
    addOperator(new PgExtract());
    addOperator(new Dateadd());
    addOperator(new Datediff());
    addOperator(new Datepart());
    addOperator(new PgDateTrunc());
    addOperator(new Length());
    addOperator(new CharLength());
    addOperator(new KeyForString());
    addOperator(new SampleRatio());
    addOperator(new WidthBucket());
    addOperator(new ArrayLength());
    addOperator(new PgILike());
    addOperator(new LTrim());
    addOperator(new RTrim());
    addOperator(new LPad());
    addOperator(new RPad());
    addOperator(new Replace());
    addOperator(new Reverse());
    addOperator(new Repeat());
    addOperator(new SplitPart());
    addOperator(new RegexpLike());
    addOperator(new RegexpReplace());
    addOperator(new RegexpSubstr());
    addOperator(new RegexpMatch());
    addOperator(new RegexpCount());
    addOperator(new Base64Encode());
    addOperator(new Base64Decode());
    addOperator(new UrlEncode());
    addOperator(new UrlDecode());
    addOperator(new Mid());
    addOperator(new SubStr());
    addOperator(new Contains());
    addOperator(new EndsWith());
    addOperator(new LCase());
    addOperator(new Left());
    addOperator(new Len());
    addOperator(new Least());
    addOperator(new Greatest());
    addOperator(new Right());
    addOperator(new Space());
    addOperator(new Split());
    addOperator(new StartsWith());
    addOperator(new UCase());
    addOperator(new JarowinklerSimilarity());
    addOperator(new LevenshteinDistance());
    addOperator(new Hash());
    addOperator(new Likely());
    addOperator(new Unlikely());
    addOperator(new Sign());
    addOperator(new Truncate());
    addOperator(new TryCast());
    addOperator(new ST_IsEmpty());
    addOperator(new ST_IsValid());
    addOperator(new ST_Contains());
    addOperator(new ST_Equals());
    addOperator(new ST_Relate());
    addOperator(new ST_Intersects());
    addOperator(new ST_IntersectsBox());
    addOperator(new ST_Approx_Overlaps());
    addOperator(new ST_Disjoint());
    addOperator(new ST_Within());
    addOperator(new GeoBinaryPredicateFunction("ST_Touches"));
    addOperator(new GeoBinaryPredicateFunction("ST_Crosses"));
    addOperator(new GeoBinaryPredicateFunction("ST_Overlaps"));
    addOperator(new GeoBinaryPredicateFunction("ST_Covers"));
    addOperator(new GeoBinaryPredicateFunction("ST_CoveredBy"));
    addOperator(new GeoUnaryPredicateFunction("ST_IsSimple"));
    addOperator(new GeoUnaryPredicateFunction("ST_IsRing"));
    addOperator(new ST_DWithin());
    addOperator(new ST_DFullyWithin());
    addOperator(new ST_Distance());
    addOperator(new ST_MaxDistance());
    addOperator(new ST_Azimuth());
    addOperator(new ST_LineLocatePoint());
    addOperator(new ST_GeogFromText());
    addOperator(new ST_GeomFromText());
    addOperator(new WKTGeoConstructorFunction("ST_GeometryFromText"));
    addOperator(new WKTGeoConstructorFunction("ST_GeographyFromText"));
    addOperator(new WKTGeoConstructorFunction("ST_PointFromText"));
    addOperator(new WKTGeoConstructorFunction("ST_LineFromText"));
    addOperator(new WKTGeoConstructorFunction("ST_LineStringFromText"));
    addOperator(new WKTGeoConstructorFunction("ST_PolygonFromText"));
    addOperator(new WKTGeoConstructorFunction("ST_MPointFromText"));
    addOperator(new WKTGeoConstructorFunction("ST_MLineFromText"));
    addOperator(new WKTGeoConstructorFunction("ST_MultiLineStringFromText"));
    addOperator(new WKTGeoConstructorFunction("ST_MPolyFromText"));
    addOperator(new WKTGeoConstructorFunction("ST_MultiPolygonFromText"));
    addOperator(new WKTGeoConstructorFunction("ST_GeomCollFromText"));
    addOperator(new WKTGeoConstructorFunction("ST_GeometryCollectionFromText"));
    addOperator(new WKTGeoConstructorFunction("ST_WKTToSQL"));
    addOperator(new ST_GeomFromWKB());
    addOperator(new ST_GeomFromGeoJSON());
    addOperator(new ST_Transform());
    addOperator(new ST_X());
    addOperator(new ST_Y());
    addOperator(new ST_XMin());
    addOperator(new ST_XMax());
    addOperator(new ST_YMin());
    addOperator(new ST_YMax());
    addOperator(new ST_PointN());
    addOperator(new ST_StartPoint());
    addOperator(new ST_EndPoint());
    addOperator(new ST_Length());
    addOperator(new ST_Perimeter());
    addOperator(new ST_Area());
    addOperator(new ST_NPoints());
    addOperator(new ST_NRings());
    addOperator(new ST_NumGeometries());
    addOperator(new ST_SRID());
    addOperator(new ST_SetSRID());
    addOperator(new ST_Point());
    addOperator(new ST_MakePoint());
    addOperator(new ST_MakeLine());
    addOperator(new ST_MakeEnvelope());
    addOperator(new ST_Centroid());
    addOperator(new ST_Buffer());
    addOperator(new ST_ConcaveHull());
    addOperator(new ST_ConvexHull());
    addOperator(new GeoUnaryConstructorFunction("ST_MakeValid"));
    addOperator(new GeoUnaryConstructorFunction("ST_UnaryUnion"));
    addOperator(new GeoUnaryConstructorFunction("ST_LineMerge"));
    addOperator(new GeoUnaryConstructorFunction("ST_Polygonize"));
    addOperator(new GeoUnaryConstructorFunction("ST_Reverse"));
    addOperator(new GeoUnaryConstructorFunction("ST_Force2D"));
    addOperator(new GeoUnaryConstructorFunction("ST_Multi"));
    addOperator(new GeoBinaryConstructorFunction("ST_LineInterpolatePoint",
            true));
    addOperator(new GeoBinaryConstructorFunction("ST_GeometryN", true));
    // ST_CollectionExtract overloads: 1-arg defaults to polygon extract,
    // 2-arg takes the explicit member-type scalar.
    addOperator(new GeoUnaryConstructorFunction("ST_CollectionExtract"));
    addOperator(new GeoBinaryConstructorFunction("ST_CollectionExtract",
            true));
    addOperator(new ST_Intersection());
    addOperator(new ST_Union());
    addOperator(new ST_Collect());
    addOperator(new ST_Extent());
    addOperator(new ST_Difference());
    addOperator(new ST_SymDifference());
    addOperator(new ST_Boundary());
    addOperator(new ST_PointOnSurface());
    addOperator(new ST_Envelope());
    addOperator(new ST_ExteriorRing());
    addOperator(new ST_InteriorRingN());
    addOperator(new ST_Simplify());
    addOperator(new ST_SimplifyPreserveTopology());
    addOperator(new ST_Rotate());
    addOperator(new ST_SnapToGrid());
    addOperator(new ST_Expand());
    addOperator(new ST_Translate());
    addOperator(new ST_Scale());
    addOperator(new ST_Affine());
    addOperator(new CastToGeography());
    addOperator(new EncodeText());
    addOperator(new OffsetInFragment());
    addOperator(new FragmentId());
    addOperator(new FragmentIdAndOffset());
    addOperator(new ApproxCountDistinct());
    addOperator(new ApproxMedian());
    addOperator(new ApproxPercentile());
    addOperator(new ApproxQuantile());
    addOperator(new MapDAvg());
    addOperator(new Mode());
    addOperator(new Sample());
    addOperator(new LastSample());
    addOperator(new ForwardFill());
    addOperator(new BackwardFill());

    // window functions on window frame
    addOperator(new NthValueInFrame());
    addOperator(new FirstValueInFrame());
    addOperator(new LastValueInFrame());
    addOperator(new LagInFrame());
    addOperator(new LeadInFrame());

    // conditional window aggregate functions
    addOperator(new CountIf());
    addOperator(new SumIf());
    addOperator(new ConditionalChangeEvent());

    addOperator(new HeavyDB_Geo_PolyBoundsPtr());
    addOperator(new convert_meters_to_pixel_width());
    addOperator(new convert_meters_to_pixel_height());
    addOperator(new is_point_in_view());
    addOperator(new is_point_size_in_view());
    addOperator(new usTimestamp());
    addOperator(new nsTimestamp());

    addOperator(new MLPredict());
    addOperator(new PCAProject());

    addOperator(new LLMTransform());

    // H3 functions
    addOperator(new H3_CellToBoundary_POLYGON());
    addOperator(new S2_CellToBoundary_POLYGON());
    addOperator(new A5_CellToBoundary_POLYGON());
    addOperator(new H3_CellToPoint());

    if (extSigs == null) {
      return;
    }
    HashSet<String> demangledNames = new HashSet<String>();
    for (Map.Entry<String, ExtensionFunction> extSig : extSigs.entrySet()) {
      final String demangledName = dropSuffix(extSig.getKey());
      final String demangledNameArity = extSig.getValue().isTableUdf()
              ? String.format("%s-%s-%s",
                      demangledName,
                      extSig.getValue().getArgs(),
                      extSig.getValue().getCursorFieldTypes())
              : String.format("%s-%d", demangledName, extSig.getValue().getArgs().size());
      if (demangledNames.contains(demangledNameArity)) {
        continue;
      }
      demangledNames.add(demangledNameArity);
      if (extSig.getValue().isRowUdf()) {
        addOperator(new ExtFunction(demangledName, extSig.getValue()));
      } else {
        addOperator(new ExtTableFunction(demangledName, extSig.getValue()));
      }
    }
  }

  private static String dropSuffix(final String str) {
    int suffix_idx = str.indexOf("__");
    if (suffix_idx == -1) {
      return str;
    }
    assert suffix_idx > 0;
    return str.substring(0, suffix_idx);
  }

  //@Deprecated // to be removed before 2.0
  // public static final SqlFunction LTRIM = SqlLibraryOperators.LTRIM;

  //@Deprecated // to be removed before 2.0
  // public static final SqlFunction RTRIM = SqlLibraryOperators.RTRIM;

  public static class SqlArrayValueConstructorAllowingEmpty
          extends SqlArrayValueConstructor {
    @Override
    protected RelDataType getComponentType(
            RelDataTypeFactory typeFactory, List<RelDataType> argTypes) {
      if (argTypes.isEmpty()) {
        return typeFactory.createSqlType(SqlTypeName.NULL);
      }
      return super.getComponentType(typeFactory, argTypes);
    }

    @Override
    public boolean checkOperandTypes(SqlCallBinding callBinding, boolean throwOnFailure) {
      if (callBinding.operands().isEmpty()) {
        return true;
      }
      return super.checkOperandTypes(callBinding, throwOnFailure);
    }
  }

  /**
   * "RAMP" user-defined function.
   */
  public static class RampFunction extends SqlFunction {
    public RampFunction() {
      super("RAMP",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.NUMERIC,
              SqlFunctionCategory.USER_DEFINED_FUNCTION);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.builder().add("I", SqlTypeName.INTEGER).build();
    }
  }

  /**
   * "DEDUP" user-defined function.
   */
  public static class DedupFunction extends SqlFunction {
    public DedupFunction() {
      super("DEDUP",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.VARIADIC,
              SqlFunctionCategory.USER_DEFINED_FUNCTION);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.builder().add("NAME", SqlTypeName.VARCHAR, 1024).build();
    }
  }

  /**
   * "MyUDFFunction" user-defined function test. our udf's will look like system
   * functions to calcite as it has no access to the code
   */
  public static class MyUDFFunction extends SqlFunction {
    public MyUDFFunction() {
      super("MyUDF",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.STRING_STRING,
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.BIGINT);
    }
  }

  /* Postgres-style UNNEST */
  public static class PgUnnest extends SqlFunction {
    public PgUnnest() {
      super("PG_UNNEST",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.ARRAY,
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      RelDataType elem_type = opBinding.getOperandType(0).getComponentType();
      assert elem_type != null;
      return elem_type;
    }
  }

  /* ANY qualifier */
  public static class Any extends SqlFunction {
    public Any() {
      super("PG_ANY",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.ARRAY,
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      RelDataType elem_type = opBinding.getOperandType(0).getComponentType();
      assert elem_type != null;
      return elem_type;
    }
  }

  /* ALL qualifier */
  public static class All extends SqlFunction {
    public All() {
      super("PG_ALL",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.ARRAY,
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      RelDataType elem_type = opBinding.getOperandType(0).getComponentType();
      assert elem_type != null;
      return elem_type;
    }
  }

  /* Array dot product */
  public static class DotProduct extends SqlFunction {
    public DotProduct() {
      super("DOT_PRODUCT",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.and(
                      OperandTypes.family(SqlTypeFamily.ARRAY, SqlTypeFamily.ARRAY),
                      new SameOperandTypeChecker(2) {
                        @Override
                        protected List<Integer> getOperandList(int operandCount) {
                          return ImmutableList.of(0, 1);
                        }
                      }),
              SqlFunctionCategory.SYSTEM);
    }

    // This must be kept in sync with QueryEngine/DotProductReturnTypes.h.
    // clang-format off
    public static final List<SqlTypeName> retTypes = Arrays.asList
      //            TINYINT              SMALLINT             INTEGER             BIGINT              FLOAT               DOUBLE              DECIMAL
      ( SqlTypeName.INTEGER, SqlTypeName.INTEGER, SqlTypeName.BIGINT, SqlTypeName.BIGINT, SqlTypeName.FLOAT,  SqlTypeName.DOUBLE, SqlTypeName.FLOAT  // TINYINT
      , SqlTypeName.INTEGER, SqlTypeName.INTEGER, SqlTypeName.BIGINT, SqlTypeName.BIGINT, SqlTypeName.FLOAT,  SqlTypeName.DOUBLE, SqlTypeName.FLOAT  // SMALLINT
      , SqlTypeName.BIGINT,  SqlTypeName.BIGINT,  SqlTypeName.BIGINT, SqlTypeName.BIGINT, SqlTypeName.DOUBLE, SqlTypeName.DOUBLE, SqlTypeName.DOUBLE // INTEGER
      , SqlTypeName.BIGINT,  SqlTypeName.BIGINT,  SqlTypeName.BIGINT, SqlTypeName.BIGINT, SqlTypeName.DOUBLE, SqlTypeName.DOUBLE, SqlTypeName.DOUBLE // BIGINT
      , SqlTypeName.FLOAT,   SqlTypeName.FLOAT,   SqlTypeName.DOUBLE, SqlTypeName.DOUBLE, SqlTypeName.FLOAT,  SqlTypeName.DOUBLE, SqlTypeName.FLOAT  // FLOAT
      , SqlTypeName.DOUBLE,  SqlTypeName.DOUBLE,  SqlTypeName.DOUBLE, SqlTypeName.DOUBLE, SqlTypeName.DOUBLE, SqlTypeName.DOUBLE, SqlTypeName.DOUBLE // DOUBLE
      , SqlTypeName.FLOAT,   SqlTypeName.FLOAT,   SqlTypeName.DOUBLE, SqlTypeName.DOUBLE, SqlTypeName.FLOAT,  SqlTypeName.DOUBLE, SqlTypeName.DOUBLE // DECIMAL
      );
    // clang-format on
    public static final List<SqlTypeName> types = Arrays.asList(SqlTypeName.TINYINT,
            SqlTypeName.SMALLINT,
            SqlTypeName.INTEGER,
            SqlTypeName.BIGINT,
            SqlTypeName.FLOAT,
            SqlTypeName.DOUBLE,
            SqlTypeName.DECIMAL);

    public static SqlTypeName lookupReturnType(SqlTypeName type1, SqlTypeName type2) {
      int idx1 = types.indexOf(type1);
      int idx2 = types.indexOf(type2);
      if (idx1 != -1 && idx2 != -1) {
        return retTypes.get(types.size() * idx1 + idx2);
      } else {
        // If the types are non-numerical like DATE this will be caught in the C++ code.
        return SqlTypeName.DOUBLE;
      }
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      RelDataType elem1_type = opBinding.getOperandType(0).getComponentType();
      RelDataType elem2_type = opBinding.getOperandType(1).getComponentType();
      SqlTypeName ret_type = elem1_type == null || elem2_type == null
              ? SqlTypeName.NULL
              : lookupReturnType(
                      elem1_type.getSqlTypeName(), elem2_type.getSqlTypeName());
      // We always make the output nullable as that is how we handle
      // arrays with different lengths, which is not a valid dot product
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(ret_type), true);
    }
  }

  /* NOW() */
  public static class Now extends SqlFunction {
    public Now() {
      super("NOW",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.NILADIC,
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 0;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.TIMESTAMP);
    }
  }

  /* DATETIME */
  public static class Datetime extends SqlFunction {
    public Datetime() {
      super("DATETIME",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.STRING,
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(
              SqlTypeName.TIMESTAMP, opBinding.getOperandType(0).getPrecision());
    }
  }

  /* Postgres-style EXTRACT */
  public static class PgExtract extends SqlFunction {
    public PgExtract() {
      super("PG_EXTRACT",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.STRING, SqlTypeFamily.DATETIME),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.BIGINT),
              opBinding.getOperandType(1).isNullable());
    }
  }

  public static class Datepart extends SqlFunction {
    public Datepart() {
      super("DATEPART",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.STRING, SqlTypeFamily.DATETIME),
              SqlFunctionCategory.TIMEDATE);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.BIGINT),
              opBinding.getOperandType(1).isNullable());
    }
  }

  public static class Dateadd extends SqlFunction {
    public Dateadd() {
      super("DATEADD",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.STRING,
                      SqlTypeFamily.INTEGER,
                      SqlTypeFamily.DATETIME),
              SqlFunctionCategory.TIMEDATE);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(
                      SqlTypeName.TIMESTAMP, opBinding.getOperandType(2).getPrecision()),
              opBinding.getOperandType(2).isNullable());
    }
  }

  public static class Datediff extends SqlFunction {
    public Datediff() {
      super("DATEDIFF",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.STRING,
                      SqlTypeFamily.DATETIME,
                      SqlTypeFamily.DATETIME),
              SqlFunctionCategory.TIMEDATE);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.BIGINT),
              opBinding.getOperandType(1).isNullable()
                      || opBinding.getOperandType(2).isNullable());
    }
  }

  /* Postgres-style DATE_TRUNC */
  public static class PgDateTrunc extends SqlFunction {
    public PgDateTrunc() {
      super("PG_DATE_TRUNC",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.STRING, SqlTypeFamily.DATETIME),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(
                      SqlTypeName.TIMESTAMP, opBinding.getOperandType(1).getPrecision()),
              opBinding.getOperandType(1).isNullable());
    }
  }

  public static class Length extends SqlFunction {
    public Length() {
      super("LENGTH",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.STRING,
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.INTEGER);
    }
  }

  public static class CharLength extends SqlFunction {
    public CharLength() {
      super("CHAR_LENGTH",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.STRING,
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.INTEGER);
    }
  }

  public static class KeyForString extends SqlFunction {
    public KeyForString() {
      super("KEY_FOR_STRING",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.STRING,
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.INTEGER),
              opBinding.getOperandType(0).isNullable());
    }
  }

  public static class SampleRatio extends SqlFunction {
    public SampleRatio() {
      super("SAMPLE_RATIO",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.BOOLEAN);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.NUMERIC);
      return families;
    }
  }

  public static class WidthBucket extends SqlFunction {
    public WidthBucket() {
      super("WIDTH_BUCKET",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.INTEGER), /*nullable=*/true);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.NUMERIC);
      families.add(SqlTypeFamily.NUMERIC);
      families.add(SqlTypeFamily.NUMERIC);
      families.add(SqlTypeFamily.INTEGER);
      return families;
    }
  }

  public static class MLPredict extends SqlFunction {
    public MLPredict() {
      super("ML_PREDICT",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              null,
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.DOUBLE), /*nullable=*/true);
    }

    @Override
    public SqlOperandCountRange getOperandCountRange() {
      return SqlOperandCountRanges.from(2);
    }

    @Override
    public boolean checkOperandTypes(SqlCallBinding callBinding, boolean throwOnFailure) {
      // A call to ML_PREDICT can take the following arguemnts
      // 1. A text literal with the model name - REQUIRED
      // 2. Any number of optional text column arguments
      // 3. Any number of numeric arguments
      final SqlValidator validator = callBinding.getValidator();

      final int num_operands = callBinding.getOperandCount();
      if (num_operands < 2) {
        throw new IllegalArgumentException(
                "At least 2 arguments are required, the model name and one or more predictors.");
      }
      for (int operand_idx = 0; operand_idx < num_operands; operand_idx++) {
        final SqlNode operand = callBinding.operand(operand_idx);
        final SqlTypeName operand_type =
                validator.getValidatedNodeType(operand).getSqlTypeName();
        final SqlTypeFamily operand_type_family = operand_type.getFamily();
        if (operand_idx == 0) {
          if (!operand.isA(EnumSet.of(SqlKind.LITERAL))
                  || operand_type_family != SqlTypeFamily.CHARACTER) {
            throw new IllegalArgumentException(
                    "First argument must be TEXT literal denoting the model name.");
          }
        } else {
          if (operand.isA(EnumSet.of(SqlKind.LITERAL))) {
            throw new IllegalArgumentException(
                    "Literals are not supported as predictors.");
          }
          if (!(operand_type_family == SqlTypeFamily.NUMERIC
                      || operand_type_family == SqlTypeFamily.CHARACTER)) {
            throw new IllegalArgumentException(
                    "Only TEXT and NUMERIC predictors are supported.");
          }
        }
      }
      return true;
    }
  }

  public static class PCAProject extends SqlFunction {
    public PCAProject() {
      super("PCA_PROJECT",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              null,
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.DOUBLE), /*nullable=*/true);
    }

    @Override
    public SqlOperandCountRange getOperandCountRange() {
      return SqlOperandCountRanges.from(3);
    }

    @Override
    public boolean checkOperandTypes(SqlCallBinding callBinding, boolean throwOnFailure) {
      // A call to PCA_PROJECT can take the following arguemnts
      // 1. A text literal with the model name - REQUIRED
      // 2. Any number of optional text column arguments
      // 3. Any number of numeric arguments
      // 4. A numeric literal with the nth principal component to project to
      final SqlValidator validator = callBinding.getValidator();

      final int num_operands = callBinding.getOperandCount();
      if (num_operands < 3) {
        throw new IllegalArgumentException(
                "At least 3 arguments are required, the model name, one or more features, and the nth principal component to project to.");
      }
      for (int operand_idx = 0; operand_idx < num_operands; operand_idx++) {
        final SqlNode operand = callBinding.operand(operand_idx);
        final SqlTypeName operand_type =
                validator.getValidatedNodeType(operand).getSqlTypeName();
        final SqlTypeFamily operand_type_family = operand_type.getFamily();
        if (operand_idx == 0) {
          if (!operand.isA(EnumSet.of(SqlKind.LITERAL))
                  || operand_type_family != SqlTypeFamily.CHARACTER) {
            throw new IllegalArgumentException(
                    "First argument must be TEXT literal denoting the model name.");
          }
        } else if (operand_idx < num_operands - 1) {
          if (operand.isA(EnumSet.of(SqlKind.LITERAL))) {
            throw new IllegalArgumentException("Literals are not supported as features.");
          }
          if (!(operand_type_family == SqlTypeFamily.NUMERIC
                      || operand_type_family == SqlTypeFamily.CHARACTER)) {
            throw new IllegalArgumentException(
                    "Only TEXT and NUMERIC features are supported.");
          }
        } else if (!operand.isA(EnumSet.of(SqlKind.LITERAL))
                || !(operand_type_family == SqlTypeFamily.NUMERIC)
                || !(operand_type.equals(SqlTypeName.INTEGER))) {
          throw new IllegalArgumentException(
                  "Last argument to PCA_PROJECT expects integer literal dimension index.");
        }
      }
      return true;
    }
  }

  public static class LeadInFrame extends SqlLeadLag {
    public LeadInFrame() {
      super("LEAD_IN_FRAME", SqlKind.LEAD);
    }
  }

  public static class LagInFrame extends SqlLeadLag {
    public LagInFrame() {
      super("LAG_IN_FRAME", SqlKind.LAG);
    }
  }

  public static class NthValueInFrame extends SqlNthValueInFrame {
    public NthValueInFrame() {
      super("NTH_VALUE_IN_FRAME");
    }
  }

  public static class FirstValueInFrame extends SqlFirstLastValueInFrame {
    public FirstValueInFrame() {
      super("FIRST_VALUE_IN_FRAME", SqlKind.FIRST_VALUE);
    }
  }

  public static class LastValueInFrame extends SqlFirstLastValueInFrame {
    public LastValueInFrame() {
      super("LAST_VALUE_IN_FRAME", SqlKind.LAST_VALUE);
    }
  }

  public static class ArrayLength extends SqlFunction {
    public ArrayLength() {
      super("ARRAY_LENGTH",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.ARRAY,
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.INTEGER);
    }

    @Override
    public void validateCall(SqlCall call,
            SqlValidator validator,
            SqlValidatorScope scope,
            SqlValidatorScope operandScope) {
      for (int i = 0; i < call.operandCount(); ++i) {
        SqlNode operand = call.operand(i);
        if (operand instanceof SqlCall) {
          SqlCall operand_call = (SqlCall) operand;
          SqlOperator call_oper = operand_call.getOperator();
          if (call_oper instanceof SqlFunction) {
            SqlFunction call_func = (SqlFunction) call_oper;
            if (call_func.getFunctionType()
                    == SqlFunctionCategory.USER_DEFINED_FUNCTION) {
              // Cannot call ARRAY_LENGTH(UDF_func) as its llvm return type
              // is different than the one expected by ARRAY_LENGTH
              // - UDF(...) -> {T*, i64, i8}*
              // - ARRAY_LENGTH(chunk_iter*) -> i32
              throw validator.newValidationError(
                      call, _ERRORS.illegalArrayLengthCall(call.toString()));
            }
          }
        }
      }
      super.validateCall(call, validator, scope, operandScope);
    }

    public interface ArrayLengthErrors {
      @BaseMessage("Illegal argument to 'ARRAY_LENGTH': ''{0}''")
      ExInst<SqlValidatorException> illegalArrayLengthCall(String query);
    }

    public static final ArrayLengthErrors _ERRORS =
            Resources.create(ArrayLengthErrors.class);
  }

  public static class PgILike extends SqlFunction {
    public PgILike() {
      super("PG_ILIKE",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies(), new EscapeOptional()),
              SqlFunctionCategory.SYSTEM);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    private static class EscapeOptional
            implements java.util.function.Predicate<Integer>, Predicate<Integer> {
      @Override
      public boolean test(Integer t) {
        return apply(t);
      }

      @Override
      public boolean apply(Integer t) {
        return t == 2;
      }
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.BOOLEAN);
    }
  }

  public static class RegexpLike extends SqlFunction {
    public RegexpLike() {
      super("REGEXP_LIKE",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies(), new EscapeOptional()),
              SqlFunctionCategory.SYSTEM);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    private static class EscapeOptional
            implements java.util.function.Predicate<Integer>, Predicate<Integer> {
      @Override
      public boolean test(Integer t) {
        return apply(t);
      }

      public boolean apply(Integer t) {
        return t == 2;
      }
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.BOOLEAN);
    }
  }

  public static class LeftRightTrim extends SqlFunction implements HeavyDBDefaultArgInjector {
    public LeftRightTrim(final String name, final SqlKind kind) {
      super(name,
              kind,
              ReturnTypes.ARG0.andThen(SqlTypeTransforms.TO_NULLABLE)
                      .andThen(SqlTypeTransforms.TO_VARYING),
              null,
              OperandTypes.and(
                      OperandTypes.family(SqlTypeFamily.STRING, SqlTypeFamily.STRING),
                      new SameOperandTypeChecker(2) {
                        @Override
                        protected List<Integer> getOperandList(int operandCount) {
                          return ImmutableList.of(0, 1);
                        }
                      }),
              SqlFunctionCategory.STRING);
    }

    @Override
    public SqlCall createCall(@Nullable SqlLiteral functionQualifier,
            SqlParserPos pos,
            @Nullable SqlNode... operands) {
      assert functionQualifier == null;
      switch (operands.length) {
        case 1:
          operands = new SqlNode[] {operands[0], SqlLiteral.createCharString(" ", pos)};
          break;
        case 2:
          if (operands[1] == null) {
            operands[1] = SqlLiteral.createCharString(" ", pos);
          }
          operands = new SqlNode[] {operands[0], operands[1]};
          break;
        default:
          throw new IllegalArgumentException(
                  "Invalid operand count " + Arrays.toString(operands));
      }
      return super.createCall(functionQualifier, pos, operands);
    }

    @Override  //Interface HeavyAIUDOperator
    public boolean requiresSpecialCreate(List<SqlNode> operands) {
      // if there is only 1 Operand, the code will be creating 'defaults'
      return (operands.size() == 1);
    }
  }

  public static class LTrim extends LeftRightTrim {
    public LTrim() {
      super("LTRIM", SqlKind.LTRIM);
    }
  }
  public static class RTrim extends LeftRightTrim {
    public RTrim() {
      super("RTRIM", SqlKind.RTRIM);
    }
  }
  public static class LeftRightPad extends SqlFunction implements HeavyDBDefaultArgInjector {
    public LeftRightPad(final String name) {
      super(name,
              SqlKind.OTHER_FUNCTION,
              ReturnTypes.ARG0.andThen(SqlTypeTransforms.TO_NULLABLE)
                      .andThen(SqlTypeTransforms.TO_VARYING),
              null,
              OperandTypes.and(OperandTypes.family(SqlTypeFamily.STRING,
                                       SqlTypeFamily.INTEGER,
                                       SqlTypeFamily.STRING),
                      new SameOperandTypeChecker(3) {
                        @Override
                        protected List<Integer> getOperandList(int operandCount) {
                          return ImmutableList.of(0, 2);
                        }
                      }),
              SqlFunctionCategory.STRING);
    }

    @Override
    public SqlCall createCall(@Nullable SqlLiteral functionQualifier,
            SqlParserPos pos,
            @Nullable SqlNode... operands) {
      assert functionQualifier == null;
      switch (operands.length) {
        case 2:
          operands = new SqlNode[] {
                  operands[0], operands[1], SqlLiteral.createCharString(" ", pos)};
          break;
        case 3:
          if (operands[2] == null) {
            operands[2] = SqlLiteral.createCharString(" ", pos);
          }
          operands = new SqlNode[] {operands[0], operands[1], operands[2]};
          break;
        default:
          throw new IllegalArgumentException(
                  "Invalid operand count " + Arrays.toString(operands));
      }
      return super.createCall(functionQualifier, pos, operands);
    }

    @Override
    public boolean checkOperandTypes(SqlCallBinding callBinding, boolean throwOnFailure) {
      if (!super.checkOperandTypes(callBinding, throwOnFailure)) {
        return false;
      }
      switch (kind) {
        case TRIM:
          return SqlTypeUtil.isCharTypeComparable(callBinding,
                  ImmutableList.of(callBinding.operand(0), callBinding.operand(2)),
                  throwOnFailure);
        default:
          return true;
      }
    }

    @Override  //Interface HeavyAIUDOperator
    public boolean requiresSpecialCreate(List<SqlNode> operands) {
      // if there are only 2 Operands, the code will be creating 'defaults'
      return (operands.size() == 2);
    }
  }

  public static class LPad extends LeftRightPad {
    public LPad() {
      super("LPAD");
    }
  }
  public static class RPad extends LeftRightPad {
    public RPad() {
      super("RPAD");
    }
  }

  public static class SplitPart extends SqlFunction {
    public SplitPart() {
      super("SPLIT_PART",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.INTEGER);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getTypeFactory().createTypeWithNullability(
              opBinding.getOperandType(0), true);
    }
  }

  public static class Replace extends SqlFunction implements HeavyDBDefaultArgInjector {
    public Replace() {
      super("REPLACE",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }

    @Override
    public SqlCall createCall(@Nullable SqlLiteral functionQualifier,
            SqlParserPos pos,
            @Nullable SqlNode... operands) {
      assert functionQualifier == null;
      switch (operands.length) {
        case 2:
          operands = new SqlNode[] {
                  operands[0], operands[1], SqlLiteral.createCharString("", pos)};
          break;
        case 3:
          break;
        default:
          throw new IllegalArgumentException(
                  "Invalid operand count " + Arrays.toString(operands));
      }
      return super.createCall(functionQualifier, pos, operands);
    }

    @Override  //Interface HeavyAIUDOperator
    public boolean requiresSpecialCreate(List<SqlNode> operands) {
      // if there are only 2 Operands, the code will be creating 'defaults'
      return (operands.size() == 2);
    }
  }
  public static class Reverse extends SqlFunction {
    public Reverse() {
      super("REVERSE",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }
  public static class Repeat extends SqlFunction {
    public Repeat() {
      super("REPEAT",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.INTEGER);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }

  public static class RegexpReplace extends SqlFunction {
    public RegexpReplace() {
      super("REGEXP_REPLACE",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.INTEGER);
      families.add(SqlTypeFamily.INTEGER);
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    @Override
    public SqlCall createCall(@Nullable SqlLiteral functionQualifier,
            SqlParserPos pos,
            @Nullable SqlNode... operands) {
      assert functionQualifier == null;
      final int num_operands = operands.length;
      if (num_operands < 2 || num_operands > 6) {
        throw new IllegalArgumentException(
                "Invalid operand count " + Arrays.toString(operands));
      }
      SqlNode[] new_operands = new SqlNode[6];
      // operand string
      new_operands[0] = operands[0];
      // pattern
      new_operands[1] = operands[1];
      // replacement
      if (num_operands < 3 || operands[2] == null) {
        new_operands[2] = SqlLiteral.createCharString("", pos);
      } else {
        new_operands[2] = operands[2];
      }
      // position
      if (num_operands < 4 || operands[3] == null) {
        new_operands[3] = SqlLiteral.createExactNumeric("1", pos);
      } else {
        new_operands[3] = operands[3];
      }
      // occurrence
      if (num_operands < 5 || operands[4] == null) {
        new_operands[4] = SqlLiteral.createExactNumeric("0", pos);
      } else {
        new_operands[4] = operands[4];
      }
      // parameters
      if (num_operands < 6 || operands[5] == null) {
        new_operands[5] = SqlLiteral.createCharString("c", pos);
      } else {
        new_operands[5] = operands[5];
      }
      return super.createCall(functionQualifier, pos, new_operands);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }

  public static class RegexpSubstr extends SqlFunction {
    public RegexpSubstr() {
      super("REGEXP_SUBSTR",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    public RegexpSubstr(final String alias) {
      super(alias,
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.SYSTEM);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.INTEGER);
      families.add(SqlTypeFamily.INTEGER);
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.INTEGER);
      return families;
    }

    @Override
    public SqlCall createCall(@Nullable SqlLiteral functionQualifier,
            SqlParserPos pos,
            @Nullable SqlNode... operands) {
      assert functionQualifier == null;
      final int num_operands = operands.length;
      if (num_operands < 2 || num_operands > 6) {
        throw new IllegalArgumentException(
                "Invalid operand count " + Arrays.toString(operands));
      }
      SqlNode[] new_operands = new SqlNode[6];

      // operand string (required)
      new_operands[0] = operands[0];
      // pattern (required)
      new_operands[1] = operands[1];
      // start position
      if (num_operands < 3 || operands[2] == null) {
        new_operands[2] = SqlLiteral.createExactNumeric("1", pos);
      } else {
        new_operands[2] = operands[2];
      }
      // match occurrence
      if (num_operands < 4 || operands[3] == null) {
        new_operands[3] = SqlLiteral.createExactNumeric("1", pos);
      } else {
        new_operands[3] = operands[3];
      }
      // regex params (default 'c' = case sensitive)
      if (num_operands < 5 || operands[4] == null) {
        new_operands[4] = SqlLiteral.createCharString("c", pos);
      } else {
        new_operands[4] = operands[4];
      }
      // Sub-match occurrence, valid with regex param 'e'
      if (num_operands < 6 || operands[5] == null) {
        new_operands[5] = SqlLiteral.createExactNumeric("1", pos);
      } else {
        new_operands[5] = operands[5];
      }
      return super.createCall(functionQualifier, pos, new_operands);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getTypeFactory().createTypeWithNullability(
              opBinding.getOperandType(0), true);
    }
  }

  public static class RegexpMatch extends RegexpSubstr {
    public RegexpMatch() {
      super("REGEXP_MATCH");
    }
  }

  public static class RegexpCount extends SqlFunction {
    public RegexpCount() {
      super("REGEXP_COUNT",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.INTEGER);
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    @Override
    public SqlCall createCall(@Nullable SqlLiteral functionQualifier,
            SqlParserPos pos,
            @Nullable SqlNode... operands) {
      assert functionQualifier == null;
      final int num_operands = operands.length;
      if (num_operands < 2 || num_operands > 4) {
        throw new IllegalArgumentException(
                "Invalid operand count " + Arrays.toString(operands));
      }
      SqlNode[] new_operands = new SqlNode[4];
      // operand string
      new_operands[0] = operands[0];
      // pattern
      new_operands[1] = operands[1];
      // position
      if (num_operands < 3 || operands[2] == null) {
        new_operands[2] = SqlLiteral.createExactNumeric("1", pos);
      } else {
        new_operands[2] = operands[2];
      }
      // parameters
      if (num_operands < 4 || operands[3] == null) {
        new_operands[3] = SqlLiteral.createCharString("c", pos);
      } else {
        new_operands[3] = operands[3];
      }
      return super.createCall(functionQualifier, pos, new_operands);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      RelDataType dataType = typeFactory.createSqlType(SqlTypeName.BIGINT);
      return typeFactory.createTypeWithNullability(dataType, true);
    }
  }

  public static class Base64Encode extends SqlFunction {
    public Base64Encode() {
      super("BASE64_ENCODE",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }

  public static class Base64Decode extends SqlFunction {
    public Base64Decode() {
      super("BASE64_DECODE",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }

  public static class UrlEncode extends SqlFunction {
    public UrlEncode() {
      super("URL_ENCODE",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }

  public static class UrlDecode extends SqlFunction {
    public UrlDecode() {
      super("URL_DECODE",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }

  public static class SubStr extends SqlFunction {
    public SubStr() {
      this("SUBSTR");
    }

    public SubStr(final String alias) {
      super(alias,
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies(),
                      (i) -> {
                        // The length parameter is optional
                        return i == 2;
                      }),
              SqlFunctionCategory.STRING);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.INTEGER);
      families.add(SqlTypeFamily.INTEGER);
      return families;
    }
  }

  public static class Mid extends SubStr {
    public Mid() {
      super("MID");
    }
  }

  public static class Contains extends SqlFunction {
    public Contains() {
      super("CONTAINS",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      RelDataType dataType = typeFactory.createSqlType(SqlTypeName.BOOLEAN);
      return typeFactory.createTypeWithNullability(dataType, true);
    }
  }

  public static class EndsWith extends SqlFunction {
    public EndsWith() {
      super("ENDSWITH",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      RelDataType dataType = typeFactory.createSqlType(SqlTypeName.BOOLEAN);
      return typeFactory.createTypeWithNullability(dataType, true);
    }
  }

  public static class LCase extends SqlFunction {
    public LCase() {
      super("LCASE",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }

  public static class Left extends SqlFunction {
    public Left() {
      super("LEFT",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.INTEGER);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }

  public static class Len extends SqlFunction {
    public Len() {
      super("LEN",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      RelDataType dataType = typeFactory.createSqlType(SqlTypeName.INTEGER);
      return typeFactory.createTypeWithNullability(dataType, true);
    }
  }

  public static class Least extends SqlFunction {
    public Least() {
      super("LEAST",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.and(OperandTypes.family(getSignatureFamilies()),
                      new SameOperandTypeChecker(2)),
              SqlFunctionCategory.SYSTEM);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.ANY);
      families.add(SqlTypeFamily.ANY);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }

  public static class Greatest extends SqlFunction {
    public Greatest() {
      super("GREATEST",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.and(OperandTypes.family(getSignatureFamilies()),
                      new SameOperandTypeChecker(2)),
              SqlFunctionCategory.SYSTEM);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.ANY);
      families.add(SqlTypeFamily.ANY);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }

  public static class Right extends SqlFunction {
    public Right() {
      super("RIGHT",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.INTEGER);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }

  public static class Space extends SqlFunction {
    public Space() {
      super("SPACE",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.INTEGER);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      RelDataType dataType = typeFactory.createSqlType(SqlTypeName.VARCHAR);
      return typeFactory.createTypeWithNullability(dataType, true);
    }
  }

  public static class Split extends SqlFunction {
    public Split() {
      super("SPLIT",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      RelDataType dataType = typeFactory.createSqlType(SqlTypeName.ARRAY);
      return typeFactory.createTypeWithNullability(dataType, true);
    }
  }

  public static class StartsWith extends SqlFunction {
    public StartsWith() {
      super("STARTSWITH",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      RelDataType dataType = typeFactory.createSqlType(SqlTypeName.BOOLEAN);
      return typeFactory.createTypeWithNullability(dataType, true);
    }
  }

  public static class UCase extends SqlFunction {
    public UCase() {
      super("UCASE",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }

  public static class JarowinklerSimilarity extends SqlFunction {
    public JarowinklerSimilarity() {
      super("JAROWINKLER_SIMILARITY",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      RelDataType dataType = typeFactory.createSqlType(SqlTypeName.BIGINT);
      return typeFactory.createTypeWithNullability(dataType, true);
    }
  }

  public static class LevenshteinDistance extends SqlFunction {
    public LevenshteinDistance() {
      super("LEVENSHTEIN_DISTANCE",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      RelDataType dataType = typeFactory.createSqlType(SqlTypeName.BIGINT);
      return typeFactory.createTypeWithNullability(dataType, true);
    }
  }

  public static class LLMTransform extends SqlFunction {
    public LLMTransform() {
      super("LLM_TRANSFORM",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies()),
              SqlFunctionCategory.STRING);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.STRING);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }

    @Override
    public boolean checkOperandTypes(SqlCallBinding callBinding, boolean throwOnFailure) {
      final SqlValidator validator = callBinding.getValidator();

      final int num_operands = callBinding.getOperandCount();
      if (num_operands < 1) {
        throw new IllegalArgumentException(
                "At least 1 arguments are required: an input prompt.");
      }
      final int input_operand_idx = 0;
      final int prompt_operand_idx = 1;
      final int constraint_operand_idx = 2;

      final SqlNode input_operand = callBinding.operand(input_operand_idx);
      final SqlTypeName input_operand_type =
              validator.getValidatedNodeType(input_operand).getSqlTypeName();
      final SqlTypeFamily input_operand_type_family = input_operand_type.getFamily();
      if (input_operand_type_family != SqlTypeFamily.STRING
              && input_operand_type_family != SqlTypeFamily.CHARACTER) {
        throw new IllegalArgumentException(
                "The input operand of LLM_TRANSFORM must be a STRING expression");
      }
      final SqlNode prompt_operand = callBinding.operand(prompt_operand_idx);
      final SqlTypeName prompt_type =
              validator.getValidatedNodeType(prompt_operand).getSqlTypeName();
      final SqlTypeFamily prompt_type_family = prompt_type.getFamily();
      if (!prompt_operand.isA(EnumSet.of(SqlKind.LITERAL))
              || prompt_type_family != SqlTypeFamily.CHARACTER) {
        throw new IllegalArgumentException(
                "The prompt operand of LLM_TRANSFORM must be a STRING literal");
      }
      final SqlNode constraint_operand = callBinding.operand(constraint_operand_idx);
      final SqlTypeName constraint_type =
              validator.getValidatedNodeType(constraint_operand).getSqlTypeName();
      final SqlTypeFamily constraint_type_family = constraint_type.getFamily();
      if (!constraint_operand.isA(EnumSet.of(SqlKind.LITERAL))
              || constraint_type_family != SqlTypeFamily.CHARACTER) {
        throw new IllegalArgumentException(
                "The constraint operand of LLM_TRANSFORM must be a STRING literal");
      }
      return true;
    }

    public SqlCall createCall(@Nullable SqlLiteral functionQualifier,
            SqlParserPos pos,
            @Nullable SqlNode... operands) {
      assert functionQualifier == null;
      final int num_operands = operands.length;
      if (num_operands < 2) {
        throw new IllegalArgumentException(
                "LLM_TRANSFORM expects at least 2 arguments, a string operand and a prompt string literal. Provided args: "
                + Arrays.toString(operands));
      }
      if (num_operands > 3) {
        throw new IllegalArgumentException(
                "LLM_TRANSFORM a maximum of 3 arguments, a string operand, a prompt string literal, and an optional string output constraint literal. Provided args: "
                + Arrays.toString(operands));
      }
      SqlNode[] new_operands = new SqlNode[3];
      // operand string (required)
      new_operands[0] = operands[0];
      // prompt (required)
      new_operands[1] = operands[1];
      // output constraints (optional)
      if (num_operands < 3) {
        new_operands[2] = SqlLiteral.createCharString("", pos);
      } else {
        new_operands[2] = operands[2];
      }
      return super.createCall(functionQualifier, pos, new_operands);
    }
  }

  public static class TryCast extends SqlFunction {
    //~ Instance fields --------------------------------------------------------

    public TryCast() {
      super("TRY_CAST",
              SqlKind.OTHER_FUNCTION,
              null,
              InferTypes.FIRST_KNOWN,
              null,
              SqlFunctionCategory.SYSTEM);
    }

    //~ Methods ----------------------------------------------------------------

    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      RelDataType ret = opBinding.getOperandType(1);
      RelDataType firstType = opBinding.getOperandType(0);
      ret = opBinding.getTypeFactory().createTypeWithNullability(
              ret, firstType.isNullable());
      if (opBinding instanceof SqlCallBinding) {
        SqlCallBinding callBinding = (SqlCallBinding) opBinding;
        SqlNode operand0 = callBinding.operand(0);

        // dynamic parameters and null constants need their types assigned
        // to them using the type they are casted to.
        if (((operand0 instanceof SqlLiteral)
                    && (((SqlLiteral) operand0).getValue() == null))
                || (operand0 instanceof SqlDynamicParam)) {
          final SqlValidatorImpl validator =
                  (SqlValidatorImpl) callBinding.getValidator();
          validator.setValidatedNodeType(operand0, ret);
        }
      }
      return ret;
    }

    public String getSignatureTemplate(final int operandsCount) {
      assert operandsCount == 2;
      return "{0}({1} AS {2})";
    }

    public SqlOperandCountRange getOperandCountRange() {
      return SqlOperandCountRanges.of(2);
    }

    /**
     * Makes sure that the number and types of arguments are allowable.
     * Operators (such as "ROW" and "AS") which do not check their arguments can
     * override this method.
     */
    public boolean checkOperandTypes(SqlCallBinding callBinding, boolean throwOnFailure) {
      final SqlNode left = callBinding.operand(0);
      final SqlNode right = callBinding.operand(1);
      if (SqlUtil.isNullLiteral(left, false) || left instanceof SqlDynamicParam) {
        return true;
      }
      RelDataType validatedNodeType =
              callBinding.getValidator().getValidatedNodeType(left);
      RelDataType returnType =
              callBinding.getValidator().deriveType(callBinding.getScope(), right);
      if (!SqlTypeUtil.canCastFrom(returnType, validatedNodeType, true)) {
        if (throwOnFailure) {
          throw callBinding.newError(RESOURCE.cannotCastValue(
                  validatedNodeType.toString(), returnType.toString()));
        }
        return false;
      }
      if (SqlTypeUtil.areCharacterSetsMismatched(validatedNodeType, returnType)) {
        if (throwOnFailure) {
          // Include full type string to indicate character
          // set mismatch.
          throw callBinding.newError(RESOURCE.cannotCastValue(
                  validatedNodeType.getFullTypeString(), returnType.getFullTypeString()));
        }
        return false;
      }
      return true;
    }

    public SqlSyntax getSyntax() {
      return SqlSyntax.FUNCTION;
    }

    public void unparse(SqlWriter writer, SqlCall call, int leftPrec, int rightPrec) {
      assert call.operandCount() == 2;
      final SqlWriter.Frame frame = writer.startFunCall(getName());
      call.operand(0).unparse(writer, 0, 0);
      writer.sep("AS");
      if (call.operand(1) instanceof SqlIntervalQualifier) {
        writer.sep("INTERVAL");
      }
      call.operand(1).unparse(writer, 0, 0);
      writer.endFunCall(frame);
    }
  }

  public static class Hash extends SqlFunction {
    public Hash() {
      super("HASH",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(getSignatureFamilies(),
                      (i) -> {
                        // The seed parameter is optional
                        return i == 1;
                      }),
              SqlFunctionCategory.SYSTEM);
    }

    private static java.util.List<SqlTypeFamily> getSignatureFamilies() {
      java.util.ArrayList<SqlTypeFamily> families =
              new java.util.ArrayList<SqlTypeFamily>();
      // Todo(todd): Support any input type for HASH function
      // families.add(SqlTypeFamily.ANY);
      families.add(SqlTypeFamily.STRING);
      families.add(SqlTypeFamily.INTEGER);
      return families;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.BIGINT),
              opBinding.getOperandType(0).isNullable());
    }
  }

  public static class Likely extends SqlFunction {
    public Likely() {
      super("LIKELY",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.BOOLEAN,
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }

  public static class Unlikely extends SqlFunction {
    public Unlikely() {
      super("UNLIKELY",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.BOOLEAN,
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }

  public static class Sign extends SqlFunction {
    public Sign() {
      super("SIGN",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.NUMERIC,
              SqlFunctionCategory.NUMERIC);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }

  static class Truncate extends SqlFunction {
    Truncate() {
      super("TRUNCATE",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.NUMERIC);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      return opBinding.getOperandType(0);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> truncate_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      truncate_sig.add(SqlTypeFamily.NUMERIC);
      truncate_sig.add(SqlTypeFamily.INTEGER);
      return truncate_sig;
    }
  }

  static class ST_IsEmpty extends SqlFunction {
    ST_IsEmpty() {
      super("ST_IsEmpty",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.BOOLEAN);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_isempty_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_isempty_sig.add(SqlTypeFamily.ANY);
      return st_isempty_sig;
    }
  }

  static class ST_IsValid extends SqlFunction {
    ST_IsValid() {
      super("ST_IsValid",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.BOOLEAN);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_isvalid_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_isvalid_sig.add(SqlTypeFamily.ANY);
      return st_isvalid_sig;
    }
  }

  static class ST_Contains extends SqlFunction {
    ST_Contains() {
      super("ST_Contains",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.BOOLEAN),
              opBinding.getOperandType(0).isNullable()
                      || opBinding.getOperandType(1).isNullable());
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_contains_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_contains_sig.add(SqlTypeFamily.ANY);
      st_contains_sig.add(SqlTypeFamily.ANY);
      return st_contains_sig;
    }
  }

  static class ST_Equals extends SqlFunction {
    ST_Equals() {
      super("ST_Equals",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.BOOLEAN);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_equals_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_equals_sig.add(SqlTypeFamily.ANY);
      st_equals_sig.add(SqlTypeFamily.ANY);
      return st_equals_sig;
    }
  }

  static class ST_Intersects extends SqlFunction {
    ST_Intersects() {
      super("ST_Intersects",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.BOOLEAN),
              opBinding.getOperandType(0).isNullable()
                      || opBinding.getOperandType(1).isNullable());
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_intersects_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_intersects_sig.add(SqlTypeFamily.ANY);
      st_intersects_sig.add(SqlTypeFamily.ANY);
      return st_intersects_sig;
    }
  }

  static class ST_IntersectsBox extends SqlFunction {
    ST_IntersectsBox() {
      super("ST_IntersectsBox",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.BOOLEAN);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_intersect_box_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_intersect_box_sig.add(SqlTypeFamily.ANY);
      st_intersect_box_sig.add(SqlTypeFamily.ANY);
      return st_intersect_box_sig;
    }
  }

  static class ST_Approx_Overlaps extends SqlFunction {
    ST_Approx_Overlaps() {
      super("ST_Approx_Overlaps",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.BOOLEAN);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_intersect_box_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_intersect_box_sig.add(SqlTypeFamily.ANY);
      st_intersect_box_sig.add(SqlTypeFamily.ANY);
      return st_intersect_box_sig;
    }
  }

  static class ST_Disjoint extends SqlFunction {
    ST_Disjoint() {
      super("ST_Disjoint",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.BOOLEAN),
              opBinding.getOperandType(0).isNullable()
                      || opBinding.getOperandType(1).isNullable());
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_disjoint_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_disjoint_sig.add(SqlTypeFamily.ANY);
      st_disjoint_sig.add(SqlTypeFamily.ANY);
      return st_disjoint_sig;
    }
  }

  static class ST_Within extends SqlFunction {
    ST_Within() {
      super("ST_Within",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.BOOLEAN),
              opBinding.getOperandType(0).isNullable()
                      || opBinding.getOperandType(1).isNullable());
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_within_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_within_sig.add(SqlTypeFamily.ANY);
      st_within_sig.add(SqlTypeFamily.ANY);
      return st_within_sig;
    }
  }

  static class ST_DWithin extends SqlFunction {
    ST_DWithin() {
      super("ST_DWithin",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 3;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.BOOLEAN),
              opBinding.getOperandType(0).isNullable()
                      || opBinding.getOperandType(1).isNullable()
                      || opBinding.getOperandType(2).isNullable());
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_dwithin_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_dwithin_sig.add(SqlTypeFamily.ANY);
      st_dwithin_sig.add(SqlTypeFamily.ANY);
      st_dwithin_sig.add(SqlTypeFamily.NUMERIC);
      return st_dwithin_sig;
    }
  }

  static class ST_DFullyWithin extends SqlFunction {
    ST_DFullyWithin() {
      super("ST_DFullyWithin",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 3;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.BOOLEAN),
              opBinding.getOperandType(0).isNullable()
                      || opBinding.getOperandType(1).isNullable()
                      || opBinding.getOperandType(2).isNullable());
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_dwithin_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_dwithin_sig.add(SqlTypeFamily.ANY);
      st_dwithin_sig.add(SqlTypeFamily.ANY);
      st_dwithin_sig.add(SqlTypeFamily.NUMERIC);
      return st_dwithin_sig;
    }
  }

  static class ST_Distance extends SqlFunction {
    ST_Distance() {
      super("ST_Distance",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.DOUBLE),
              opBinding.getOperandType(0).isNullable()
                      || opBinding.getOperandType(1).isNullable());
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_distance_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_distance_sig.add(SqlTypeFamily.ANY);
      st_distance_sig.add(SqlTypeFamily.ANY);
      return st_distance_sig;
    }
  }

  static class ST_Azimuth extends SqlFunction {
    ST_Azimuth() {
      super("ST_Azimuth",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      // Coincident points yield NULL even when both inputs are NOT NULL.
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.DOUBLE), true);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_azimuth_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_azimuth_sig.add(SqlTypeFamily.ANY);
      st_azimuth_sig.add(SqlTypeFamily.ANY);
      return st_azimuth_sig;
    }
  }

  static class ST_LineLocatePoint extends SqlFunction {
    ST_LineLocatePoint() {
      super("ST_LineLocatePoint",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.DOUBLE),
              opBinding.getOperandType(0).isNullable()
                      || opBinding.getOperandType(1).isNullable());
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_llp_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_llp_sig.add(SqlTypeFamily.ANY);
      st_llp_sig.add(SqlTypeFamily.ANY);
      return st_llp_sig;
    }
  }

  static class ST_MaxDistance extends SqlFunction {
    ST_MaxDistance() {
      super("ST_MaxDistance",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.DOUBLE),
              opBinding.getOperandType(0).isNullable()
                      || opBinding.getOperandType(1).isNullable());
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_maxdistance_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_maxdistance_sig.add(SqlTypeFamily.ANY);
      st_maxdistance_sig.add(SqlTypeFamily.ANY);
      return st_maxdistance_sig;
    }
  }

  static class ST_GeogFromText extends SqlFunction {
    ST_GeogFromText() {
      super("ST_GeogFromText",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.or(OperandTypes.family(SqlTypeFamily.ANY),
                      OperandTypes.family(SqlTypeFamily.ANY, SqlTypeFamily.INTEGER)),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() >= 1 && opBinding.getOperandCount() <= 2;
      return geometryReturnType(opBinding);
    }
  }

  static class ST_GeomFromText extends SqlFunction {
    ST_GeomFromText() {
      super("ST_GeomFromText",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.or(OperandTypes.family(SqlTypeFamily.ANY),
                      OperandTypes.family(SqlTypeFamily.ANY, SqlTypeFamily.INTEGER)),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() >= 1 && opBinding.getOperandCount() <= 2;
      return geometryReturnType(opBinding);
    }
  }

  // PostGIS WKT-constructor aliases: ST_GeometryFromText, the MySQL-style
  // per-type ctors (ST_PointFromText et al.), and ST_WKTToSQL all share the
  // ST_GeomFromText signature (wkt [, srid]) and geometry return type. The
  // geog spelling (ST_GeographyFromText) takes the same registration; its
  // GEOGRAPHY subtype is set downstream by name in the translator.
  static class WKTGeoConstructorFunction extends SqlFunction {
    WKTGeoConstructorFunction(String name) {
      super(name,
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.or(OperandTypes.family(SqlTypeFamily.ANY),
                      OperandTypes.family(SqlTypeFamily.ANY, SqlTypeFamily.INTEGER)),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() >= 1 && opBinding.getOperandCount() <= 2;
      return geometryReturnType(opBinding);
    }
  }

  static class ST_GeomFromWKB extends SqlFunction {
    ST_GeomFromWKB() {
      super("ST_GeomFromWKB",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.or(OperandTypes.family(SqlTypeFamily.ANY),
                      OperandTypes.family(SqlTypeFamily.ANY, SqlTypeFamily.INTEGER)),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() >= 1 && opBinding.getOperandCount() <= 2;
      return geometryReturnType(opBinding);
    }
  }

  static class ST_GeomFromGeoJSON extends SqlFunction {
    ST_GeomFromGeoJSON() {
      super("ST_GeomFromGeoJSON",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.or(OperandTypes.family(SqlTypeFamily.ANY),
                      OperandTypes.family(SqlTypeFamily.ANY, SqlTypeFamily.INTEGER)),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() >= 1 && opBinding.getOperandCount() <= 2;
      return geometryReturnType(opBinding);
    }
  }

  static class ST_Transform extends SqlFunction {
    ST_Transform() {
      super("ST_Transform",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY, SqlTypeFamily.INTEGER),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.GEOMETRY),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_X extends SqlFunction {
    ST_X() {
      super("ST_X",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.DOUBLE),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_Y extends SqlFunction {
    ST_Y() {
      super("ST_Y",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.DOUBLE),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_XMin extends SqlFunction {
    ST_XMin() {
      super("ST_XMin",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.DOUBLE),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_XMax extends SqlFunction {
    ST_XMax() {
      super("ST_XMax",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.DOUBLE),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_YMin extends SqlFunction {
    ST_YMin() {
      super("ST_YMin",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.DOUBLE),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_YMax extends SqlFunction {
    ST_YMax() {
      super("ST_YMax",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.DOUBLE),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_PointN extends SqlFunction {
    ST_PointN() {
      super("ST_PointN",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY, SqlTypeFamily.INTEGER),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.GEOMETRY),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_EndPoint extends SqlFunction {
    ST_EndPoint() {
      super("ST_EndPoint",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.GEOMETRY),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_StartPoint extends SqlFunction {
    ST_StartPoint() {
      super("ST_StartPoint",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.GEOMETRY),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_Length extends SqlFunction {
    ST_Length() {
      super("ST_Length",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.DOUBLE),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_Perimeter extends SqlFunction {
    ST_Perimeter() {
      super("ST_Perimeter",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.DOUBLE),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_Area extends SqlFunction {
    ST_Area() {
      super("ST_Area",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.DOUBLE),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_NPoints extends SqlFunction {
    ST_NPoints() {
      super("ST_NPoints",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.INTEGER),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_NRings extends SqlFunction {
    ST_NRings() {
      super("ST_NRings",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.INTEGER),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_NumGeometries extends SqlFunction {
    ST_NumGeometries() {
      super("ST_NumGeometries",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.INTEGER),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_SRID extends SqlFunction {
    ST_SRID() {
      super("ST_SRID",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.INTEGER),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_SetSRID extends SqlFunction {
    ST_SetSRID() {
      super("ST_SetSRID",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY, SqlTypeFamily.INTEGER),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.GEOMETRY),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_Point extends SqlFunction {
    ST_Point() {
      super("ST_Point",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.NUMERIC, SqlTypeFamily.NUMERIC),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }
  }

  static class ST_MakePoint extends SqlFunction {
    ST_MakePoint() {
      super("ST_MakePoint",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.NUMERIC, SqlTypeFamily.NUMERIC),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }
  }

  static class ST_MakeLine extends SqlFunction {
    ST_MakeLine() {
      super("ST_MakeLine",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY, SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }
  }

  static class ST_MakeEnvelope extends SqlFunction {
    ST_MakeEnvelope() {
      super("ST_MakeEnvelope",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.or(
                  OperandTypes.family(SqlTypeFamily.NUMERIC,
                                      SqlTypeFamily.NUMERIC,
                                      SqlTypeFamily.NUMERIC,
                                      SqlTypeFamily.NUMERIC),
                  OperandTypes.family(SqlTypeFamily.NUMERIC,
                                      SqlTypeFamily.NUMERIC,
                                      SqlTypeFamily.NUMERIC,
                                      SqlTypeFamily.NUMERIC,
                                      SqlTypeFamily.INTEGER)),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 4 || opBinding.getOperandCount() == 5;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      // Nullable: a NULL bound (e.g. from an all-null aggregate group) yields
      // a NULL envelope.
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.GEOMETRY), true);
    }
  }

  static class ST_Centroid extends SqlFunction {
    ST_Centroid() {
      super("ST_Centroid",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_centroid_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_centroid_sig.add(SqlTypeFamily.ANY);
      return st_centroid_sig;
    }
  }

  static class ST_Buffer extends SqlFunction {
    ST_Buffer() {
      super("ST_Buffer",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_buffer_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_buffer_sig.add(SqlTypeFamily.ANY);
      st_buffer_sig.add(SqlTypeFamily.NUMERIC);
      return st_buffer_sig;
    }
  }

  static class ST_ConcaveHull extends SqlFunction {
    ST_ConcaveHull() {
      super("ST_ConcaveHull",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_concavehull_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_concavehull_sig.add(SqlTypeFamily.ANY);
      st_concavehull_sig.add(SqlTypeFamily.NUMERIC);
      return st_concavehull_sig;
    }
  }

  // Generic unary geo->geo constructor delegated to the Geos_Wkb runtime
  // path (ST_MakeValid, ST_UnaryUnion, ST_LineMerge, ST_Polygonize).
  static class GeoUnaryConstructorFunction extends SqlFunction {
    GeoUnaryConstructorFunction(String name) {
      super(name,
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> sig = new java.util.ArrayList<SqlTypeFamily>();
      sig.add(SqlTypeFamily.ANY);
      return sig;
    }
  }

  // Generic binary geo->geo constructor: (geo, geo) when numericTrailingArg
  // is false (ST_Snap), (geo, numeric) when true (ST_LineInterpolatePoint).
  static class GeoBinaryConstructorFunction extends SqlFunction {
    GeoBinaryConstructorFunction(String name, boolean numericTrailingArg) {
      super(name,
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(numericTrailingArg ? sigGeoNum() : sigGeoGeo()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }

    private static java.util.List<SqlTypeFamily> sigGeoGeo() {
      java.util.List<SqlTypeFamily> sig = new java.util.ArrayList<SqlTypeFamily>();
      sig.add(SqlTypeFamily.ANY);
      sig.add(SqlTypeFamily.ANY);
      return sig;
    }

    private static java.util.List<SqlTypeFamily> sigGeoNum() {
      java.util.List<SqlTypeFamily> sig = new java.util.ArrayList<SqlTypeFamily>();
      sig.add(SqlTypeFamily.ANY);
      sig.add(SqlTypeFamily.NUMERIC);
      return sig;
    }
  }

  static class ST_ConvexHull extends SqlFunction {
    ST_ConvexHull() {
      super("ST_ConvexHull",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_convexhull_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_convexhull_sig.add(SqlTypeFamily.ANY);
      return st_convexhull_sig;
    }
  }

  static class ST_Intersection extends SqlFunction {
    ST_Intersection() {
      super("ST_Intersection",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_intersection_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_intersection_sig.add(SqlTypeFamily.ANY);
      st_intersection_sig.add(SqlTypeFamily.ANY);
      return st_intersection_sig;
    }
  }

  static class ST_Union extends SqlFunction {
    ST_Union() {
      super("ST_Union",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_union_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_union_sig.add(SqlTypeFamily.ANY);
      st_union_sig.add(SqlTypeFamily.ANY);
      return st_union_sig;
    }
  }

  // Pairwise ST_Collect(a, b): same-family geometries -> flat MULTI*.
  // (The aggregate form cannot ride the grouped-aggregate machinery —
  // variable-length state; tf_geo_collect is the aggregate analogue.)
  static class ST_Collect extends SqlFunction {
    ST_Collect() {
      super("ST_Collect",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_collect_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_collect_sig.add(SqlTypeFamily.ANY);
      st_collect_sig.add(SqlTypeFamily.ANY);
      return st_collect_sig;
    }
  }

  static class ST_Difference extends SqlFunction {
    ST_Difference() {
      super("ST_Difference",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_difference_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_difference_sig.add(SqlTypeFamily.ANY);
      st_difference_sig.add(SqlTypeFamily.ANY);
      return st_difference_sig;
    }
  }

  static class CastToGeography extends SqlFunction {
    CastToGeography() {
      super("CastToGeography",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }
  }

  static class ST_Relate extends SqlFunction {
    ST_Relate() {
      super("ST_Relate",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 3;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.BOOLEAN);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> sig =
              new java.util.ArrayList<SqlTypeFamily>();
      sig.add(SqlTypeFamily.ANY);
      sig.add(SqlTypeFamily.ANY);
      sig.add(SqlTypeFamily.CHARACTER);
      return sig;
    }
  }

  // Generic GEOS-backed binary DE-9IM predicate over two geometry
  // arguments (ST_Touches, ST_Crosses, ST_Overlaps, ST_Covers,
  // ST_CoveredBy). Evaluated through the Geos_Wkb_Wkb_Predicate
  // runtime entry point.

  static class GeoBinaryPredicateFunction extends SqlFunction {
    GeoBinaryPredicateFunction(String name) {
      super(name,
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.BOOLEAN),
              opBinding.getOperandType(0).isNullable()
                      || opBinding.getOperandType(1).isNullable());
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> sig = new java.util.ArrayList<SqlTypeFamily>();
      sig.add(SqlTypeFamily.ANY);
      sig.add(SqlTypeFamily.ANY);
      return sig;
    }
  }

  // Generic GEOS-backed unary predicate over a geometry argument
  // (ST_IsSimple, ST_IsRing). Evaluated through the Geos_Wkb runtime
  // entry point.

  static class GeoUnaryPredicateFunction extends SqlFunction {
    GeoUnaryPredicateFunction(String name) {
      super(name,
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.BOOLEAN),
              opBinding.getOperandType(0).isNullable());
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> sig = new java.util.ArrayList<SqlTypeFamily>();
      sig.add(SqlTypeFamily.ANY);
      return sig;
    }
  }

  static class ST_SymDifference extends SqlFunction {
    ST_SymDifference() {
      super("ST_SymDifference",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_symdifference_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_symdifference_sig.add(SqlTypeFamily.ANY);
      st_symdifference_sig.add(SqlTypeFamily.ANY);
      return st_symdifference_sig;
    }
  }

  static class ST_Boundary extends SqlFunction {
    ST_Boundary() {
      super("ST_Boundary",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.GEOMETRY),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_PointOnSurface extends SqlFunction {
    ST_PointOnSurface() {
      super("ST_PointOnSurface",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.GEOMETRY),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_Envelope extends SqlFunction {
    ST_Envelope() {
      super("ST_Envelope",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.GEOMETRY),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_ExteriorRing extends SqlFunction {
    ST_ExteriorRing() {
      super("ST_ExteriorRing",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.GEOMETRY),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_InteriorRingN extends SqlFunction {
    ST_InteriorRingN() {
      super("ST_InteriorRingN",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY, SqlTypeFamily.INTEGER),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.GEOMETRY),
              opBinding.getOperandType(0).isNullable());
    }
  }

  static class ST_Simplify extends SqlFunction {
    ST_Simplify() {
      super("ST_Simplify",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_simplify_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_simplify_sig.add(SqlTypeFamily.ANY);
      st_simplify_sig.add(SqlTypeFamily.NUMERIC);
      return st_simplify_sig;
    }
  }

  static class ST_SimplifyPreserveTopology extends SqlFunction {
    ST_SimplifyPreserveTopology() {
      super("ST_SimplifyPreserveTopology",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> st_simplifypt_sig =
              new java.util.ArrayList<SqlTypeFamily>();
      st_simplifypt_sig.add(SqlTypeFamily.ANY);
      st_simplifypt_sig.add(SqlTypeFamily.NUMERIC);
      return st_simplifypt_sig;
    }
  }

  static class ST_Rotate extends SqlFunction {
    ST_Rotate() {
      super("ST_Rotate",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> sig =
              new java.util.ArrayList<SqlTypeFamily>();
      sig.add(SqlTypeFamily.ANY);
      sig.add(SqlTypeFamily.NUMERIC);
      return sig;
    }
  }

  static class ST_SnapToGrid extends SqlFunction {
    ST_SnapToGrid() {
      super("ST_SnapToGrid",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> sig =
              new java.util.ArrayList<SqlTypeFamily>();
      sig.add(SqlTypeFamily.ANY);
      sig.add(SqlTypeFamily.NUMERIC);
      return sig;
    }
  }

  static class ST_Expand extends SqlFunction {
    ST_Expand() {
      super("ST_Expand",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 2;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> sig =
              new java.util.ArrayList<SqlTypeFamily>();
      sig.add(SqlTypeFamily.ANY);
      sig.add(SqlTypeFamily.NUMERIC);
      return sig;
    }
  }

  static class ST_Translate extends SqlFunction {
    ST_Translate() {
      super("ST_Translate",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 3;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> sig =
              new java.util.ArrayList<SqlTypeFamily>();
      sig.add(SqlTypeFamily.ANY);
      sig.add(SqlTypeFamily.NUMERIC);
      sig.add(SqlTypeFamily.NUMERIC);
      return sig;
    }
  }

  static class ST_Scale extends SqlFunction {
    ST_Scale() {
      super("ST_Scale",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 3;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> sig =
              new java.util.ArrayList<SqlTypeFamily>();
      sig.add(SqlTypeFamily.ANY);
      sig.add(SqlTypeFamily.NUMERIC);
      sig.add(SqlTypeFamily.NUMERIC);
      return sig;
    }
  }

  static class ST_Affine extends SqlFunction {
    ST_Affine() {
      super("ST_Affine",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(signature()),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 7;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }

    private static java.util.List<SqlTypeFamily> signature() {
      java.util.List<SqlTypeFamily> sig =
              new java.util.ArrayList<SqlTypeFamily>();
      sig.add(SqlTypeFamily.ANY);
      sig.add(SqlTypeFamily.NUMERIC);
      sig.add(SqlTypeFamily.NUMERIC);
      sig.add(SqlTypeFamily.NUMERIC);
      sig.add(SqlTypeFamily.NUMERIC);
      sig.add(SqlTypeFamily.NUMERIC);
      sig.add(SqlTypeFamily.NUMERIC);
      return sig;
    }
  }

  static class EncodeText extends SqlFunction {
    EncodeText() {
      super("ENCODE_TEXT",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.STRING),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      return opBinding.getOperandType(0);
    }
  }

  /* OFFSET_IN_FRAGMENT() */
  public static class OffsetInFragment extends SqlFunction {
    public OffsetInFragment() {
      super("OFFSET_IN_FRAGMENT",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.BIGINT);
    }
  }

  /* FRAGMENT_ID() */
  public static class FragmentId extends SqlFunction {
    public FragmentId() {
      super("FRAGMENT_ID",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.BIGINT);
    }
  }

  /* FRAGMENT_ID_AND_OFFSET() */
  public static class FragmentIdAndOffset extends SqlFunction {
    public FragmentIdAndOffset() {
      super("FRAGMENT_ID_AND_OFFSET",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.BIGINT);
    }
  }

  static class ApproxCountDistinct extends SqlAggFunction {
    ApproxCountDistinct() {
      super("APPROX_COUNT_DISTINCT",
              null,
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.or(OperandTypes.family(SqlTypeFamily.ANY),
                      OperandTypes.family(SqlTypeFamily.ANY, SqlTypeFamily.INTEGER)),
              SqlFunctionCategory.SYSTEM,
              false,
              false,
              Optionality.FORBIDDEN);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.BIGINT);
    }
  }

  static class ApproxMedian extends SqlAggFunction {
    ApproxMedian() {
      super("APPROX_MEDIAN",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.NUMERIC),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.DOUBLE);
    }
  }

  static class ApproxPercentile extends SqlAggFunction {
    ApproxPercentile() {
      super("APPROX_PERCENTILE",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.NUMERIC, SqlTypeFamily.NUMERIC),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.DOUBLE);
    }
  }

  static class ApproxQuantile extends SqlAggFunction {
    ApproxQuantile() {
      super("APPROX_QUANTILE",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.NUMERIC, SqlTypeFamily.NUMERIC),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.DOUBLE);
    }
  }

  static class MapDAvg extends SqlAggFunction {
    MapDAvg() {
      super("AVG",
              null,
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.or(OperandTypes.family(SqlTypeFamily.NUMERIC),
                      OperandTypes.family(SqlTypeFamily.GEO)),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      // AVG is NULL for an empty input and for a group containing only NULL values,
      // regardless of the argument's nullability.
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.DOUBLE), /*nullable=*/true);
    }
  }

  static class Mode extends SqlAggFunction {
    Mode() {
      super("MODE",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.ANY,
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }

  // ST_Extent parses as an aggregate (PostGIS contract); STExtentRule
  // rewrites it into MIN/MAX of row bounds + ST_MakeEnvelope before
  // translation — the grouped-aggregate buffer cannot carry geo results.
  public static class ST_Extent extends SqlAggFunction {
    public ST_Extent() {
      super("ST_Extent",
              null,
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM,
              false,
              false,
              Optionality.FORBIDDEN);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.GEOMETRY), true);
    }
  }

  public static class Sample extends SqlAggFunction {
    public Sample() {
      super("SAMPLE",
              null,
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.ANY,
              SqlFunctionCategory.SYSTEM,
              false,
              false,
              Optionality.FORBIDDEN);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }

  // for backwards compatibility
  public static class LastSample extends SqlAggFunction {
    public LastSample() {
      super("LAST_SAMPLE",
              null,
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.ANY,
              SqlFunctionCategory.SYSTEM,
              false,
              false,
              Optionality.FORBIDDEN);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }

  static class CountIf extends SqlAggFunction {
    CountIf() {
      super("COUNT_IF",
              null,
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.ANY,
              SqlFunctionCategory.SYSTEM,
              false,
              false,
              Optionality.FORBIDDEN);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createTypeWithNullability(
              typeFactory.createSqlType(SqlTypeName.BIGINT), false);
    }
  }

  static class SumIf extends SqlAggFunction {
    SumIf() {
      super("SUM_IF",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.NUMERIC, SqlTypeFamily.BOOLEAN),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      return opBinding.getOperandType(0);
    }
  }

  public static class ConditionalChangeEvent extends SqlAggFunction {
    public ConditionalChangeEvent() {
      super("CONDITIONAL_CHANGE_EVENT",
              null,
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM,
              false,
              true,
              Optionality.FORBIDDEN);
    }

    @Override
    public boolean allowsFraming() {
      return true;
    }

    @Override
    public boolean allowsNullTreatment() {
      return true;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.BIGINT);
    }
  }

  static class ExtFunction extends SqlFunction {
    ExtFunction(final String name, final ExtensionFunction sig) {
      super(name,
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(sig.toSqlSignature()),
              SqlFunctionCategory.USER_DEFINED_FUNCTION);
      this.sig = sig;
      arg_names = sig.getArgNames();
    }

    @Override
    public List<String> getParamNames() {
      return arg_names;
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      if (ExtensionFunction.isArrayType(sig.getRet())) {
        SqlTypeName valueType =
                toSqlTypeName(ExtensionFunction.getValueType(sig.getRet()));
        RelDataType subType = typeFactory.createSqlType(valueType, -1);
        RelDataType arr = typeFactory.createArrayType(subType, -1);
        // should the return type nullable property be true?
        return arr;
      } else {
        SqlTypeName ret = sig.getSqlRet();
        return typeFactory.createTypeWithNullability(
                typeFactory.createSqlType(ret), true);
      }
    }

    private final ExtensionFunction sig;
    private final List<String> arg_names;
  }

  public class ExtTableFunction extends SqlFunction implements SqlTableFunction {
    ExtTableFunction(final String name, final ExtensionFunction sig) {
      super(name,
              SqlKind.OTHER_FUNCTION,
              ReturnTypes.CURSOR,
              null,
              new ExtTableFunctionTypeChecker(HeavyDBSqlOperatorTable.this),
              SqlFunctionCategory.USER_DEFINED_TABLE_FUNCTION);
      // Give the per-operator type checker a back-reference to this function so
      // it can answer SqlOperandMetadata.paramNames()/paramTypes() (required by
      // Calcite 1.41 routine resolution). Set post-super since 'this' is
      // unavailable inside the super() call above.
      ((ExtTableFunctionTypeChecker) getOperandTypeChecker()).setTableFunction(this);
      arg_types = sig.getArgs();
      outs = sig.getOuts();
      out_names = sig.getOutNames();
      arg_names = sig.getArgNames();
      // pretty_arg_names will be same as arg_names, except with
      // arg names for cursors stripped of array elements, i.e
      // my_cursor_input[x, y, z] => my_cursor_input
      pretty_arg_names = sig.getPrettyArgNames();
      options = sig.getOptions();
      cursor_field_types = sig.getCursorFieldTypes();
      default_values = sig.getDefaultValues();
    }

    // The following method allows for parameter annotation
    // i.e. my_param => 3.
    // Note this method is deprecated, and it appears that
    // getParameters() is the correct method to use, but
    // need to troubleshoot why it's not being called
    @Override
    public List<String> getParamNames() {
      return pretty_arg_names;
    }

    // Per the above, this appears to be the non-deprecated way
    // to allow for parameter annotation, and it also allows
    // for specifying optionality.
    // However it currently is not being picked up/called,
    // so need to troubleshot. Leaving in for now as scaffolding
    // for the correct approach forward.

    // Note that OperandTypeInference seems another route
    // to implementing optionality.

    public List<FunctionParameter> getParameters() {
      final Boolean has_names = this.pretty_arg_names != null
              && this.pretty_arg_names.size() == this.arg_types.size();
      final List<FunctionParameter> parameters = new java.util.ArrayList<>();
      for (int i = 0; i < this.arg_types.size(); i++) {
        final int arg_idx = i;
        parameters.add(new FunctionParameter() {
          public int getOrdinal() {
            return arg_idx;
          }

          public String getName() {
            if (has_names) {
              return pretty_arg_names.get(arg_idx);
            }
            return "arg" + arg_idx;
          }

          public RelDataType getType(RelDataTypeFactory typeFactory) {
            SqlTypeFamily type = toSqlTypeName(arg_types.get(arg_idx)).getFamily();
            return type.getDefaultConcreteType(typeFactory);
          }

          public boolean isOptional() {
            return false;
          }
        });
      }
      return parameters;
    }

    @Override
    public SqlReturnTypeInference getRowTypeInference() {
      return opBinding -> {
        RelDataTypeFactory fact = opBinding.getTypeFactory();
        FieldInfoBuilder ret = fact.builder();
        for (int out_idx = 0; out_idx < outs.size(); ++out_idx) {
          RelDataType type;
          if (toSqlTypeName(outs.get(out_idx)) == SqlTypeName.ARRAY) {
            ExtArgumentType extSubType = getValueType(outs.get(out_idx));
            if (ExtensionFunction.isColumnArrayType(outs.get(out_idx))) {
              extSubType = getValueType(extSubType);
            }
            RelDataType subtype = fact.createSqlType(toSqlTypeName(extSubType));
            type = fact.createArrayType(subtype, -1);
          } else {
            type = fact.createSqlType(toSqlTypeName(outs.get(out_idx)));
          }
          ret = ret.add(out_names.get(out_idx), type);
          ret = ret.nullable(true);
        }
        return ret.build();
      };
    }

    private void debugPrint(String msg, Boolean debugMode) {
      if (debugMode) {
        System.out.println(msg);
      }
    }

    public Set<RelColumnMapping> getColumnMappings() {
      final Boolean debugMode = false;
      Set<RelColumnMapping> s = new HashSet<RelColumnMapping>();
      debugPrint("getNameAsId() -> " + getNameAsId() + ", arg_names=" + arg_names
                      + ", out_names=" + out_names,
              debugMode);
      if (Integer.valueOf(options.getOrDefault("filter_table_function_transpose", "0"))
              == 1) {
        debugPrint("getNameAsId() -> " + getNameAsId(), debugMode);
        int rel_idx = -1;
        for (int arg_idx = 0; arg_idx < arg_names.size(); ++arg_idx) {
          String arg_name = arg_names.get(arg_idx);
          String[] fields;
          int start = arg_name.indexOf("[");
          if (start != -1) {
            rel_idx += 1;
            int end = arg_name.lastIndexOf("]");
            fields = arg_name.substring(start + 1, end)
                             .replaceAll("\\s+", "")
                             .split(",", 0);
          } else {
            fields = new String[] {arg_name};
          }
          debugPrint("fields=" + Arrays.toString(fields), debugMode);
          for (int field_idx = 0; field_idx < fields.length; ++field_idx) {
            int out_idx = out_names.indexOf(fields[field_idx]);
            if (out_idx >= 0) {
              s.add(new RelColumnMapping(out_idx, rel_idx, field_idx, false));
              debugPrint("out_idx, arg_idx/rel_idx, field_idx=" + out_idx + ", " + arg_idx
                              + "/" + rel_idx + ", " + field_idx,
                      debugMode);
            }
          }
        }
      }
      return s;
    }

    // Returns the table function's signature, with extended operand
    // type information, including CURSOR field types and operand
    // names.

    // E.g. for the following UDTF:
    // my_udtf(Column<int64_t> input_col) -> Column<int64_t>
    // it'll build the signature:
    // 'my_udtf(input_col => <CURSOR>[BIGINT])'

    public String getExtendedSignature() {
      StringBuilder ret = new StringBuilder();
      ret.append("'");
      ret.append(this.getName());
      ret.append("(");

      for (int i = 0; i < this.arg_types.size(); i++) {
        if (i > 0) {
          ret.append(", ");
        }

        ExtArgumentType type = arg_types.get(i);
        String paramName = arg_names.get(i);
        ret.append(paramName).append(" => ");

        final String t = type.toString().toUpperCase(Locale.ROOT);
        ret.append("<").append(t);
        if (type == ExtArgumentType.Cursor) {
          List<ExtensionFunction.ExtArgumentType> field_types =
                  cursor_field_types.get(paramName);
          ret.append("[");
          for (int j = 0; j < field_types.size(); j++) {
            if (j > 0) {
              ret.append(",");
            }
            ExtArgumentType field_type = field_types.get(j);
            ret.append(toSqlTypeName(field_type));
            if (isColumnListType(field_type)) {
              ExtArgumentType subtype = getValueType(field_type);
              ret.append("[");
              ret.append(toSqlTypeName(subtype));
              ret.append("]");
            } else if (isColumnArrayType(field_type) || isArrayType(field_type)) {
              ExtArgumentType subtype = getValueType(getValueType(field_type));
              ret.append("[");
              ret.append(toSqlTypeName(subtype));
              ret.append("]");
            }
          }
          ret.append("]");
        }
        ret.append(">");
      }
      ret.append(")'");

      return ret.toString();
    }

    // This returns the original arg names, with CURSOR field names included.
    // Is used to map arguments to their input annotations.
    public List<String> getExtendedParamNames() {
      return this.arg_names;
    }

    // Required to store ExtTableFunctions in Collections
    @Override
    public int hashCode() {
      return this.getExtendedSignature().hashCode();
    }

    // Required to store ExtTableFunctions in Collections
    // We disambiguate ExtTableFunctions by their names and input arg
    // types, including CURSOR field types.
    @Override
    public boolean equals(final Object obj) {
      if (obj == null) {
        return false;
      }

      if (getClass() != obj.getClass()) {
        return false;
      }

      if (this == obj) {
        return true;
      }

      final ExtTableFunction other = (ExtTableFunction) obj;
      if (!this.getName().equals(other.getName())) {
        return false;
      }
      if (arg_types.size() != other.arg_types.size()) {
        return false;
      }

      for (int i = 0; i < arg_types.size(); i++) {
        if (arg_types.get(i) != other.arg_types.get(i)) {
          return false;
        }
        if (arg_types.get(i) == ExtArgumentType.Cursor) {
          String paramName = this.arg_names.get(i);
          String otherParamName = other.getExtendedParamNames().get(i);
          if (!paramName.equals(otherParamName)) {
            return false;
          }

          List<ExtArgumentType> field_types = this.getCursorFieldTypes().get(paramName);
          List<ExtArgumentType> other_field_types =
                  other.getCursorFieldTypes().get(paramName);
          if (field_types.size() != other_field_types.size()) {
            return false;
          }
          for (int j = 0; j < field_types.size(); j++) {
            if (field_types.get(j) != other_field_types.get(j)) {
              return false;
            }
          }
        }
      }
      return true;
    }

    @Override
    public String toString() {
      return getExtendedSignature();
    }

    public Map<String, List<ExtArgumentType>> getCursorFieldTypes() {
      return cursor_field_types;
    }

    public List<ExtArgumentType> getArgTypes() {
      return arg_types;
    }

    Map<String, Comparable<?>> getDefaultValues() {
      return default_values;
    }

    public boolean supportsDefaultArguments() {
      return (default_values.size() > 0);
    }

    /* Returns whether the i-th argument is optional. That is, whether it has an
     * associated default value.
     */
    public boolean isArgumentOptional(int i) {
      String paramName = getParamNames().get(i);
      return getDefaultValues().get(paramName) != null;
    }

    public int getNumOptionalArguments() {
      return getDefaultValues().size();
    }

    /* Permutes a table-function call into formal-parameter order, inserting a
     * DEFAULT marker (SqlKind.DEFAULT) for every named-argument call's omitted
     * parameter. Returns a new call that reuses the original operand SqlNode
     * instances (so in-place coercion of e.g. a shared cursor SqlSelect still
     * persists, matching Calcite's own SqlCallBinding.permutedCall() semantics).
     *
     * A purely positional call is returned UNCHANGED -- positional callers must
     * supply every argument or use explicit DEFAULT markers; omitting a trailing
     * argument positionally leaves the call short so it fails to bind, as it must.
     * Only named-argument syntax may omit optional arguments.
     *
     * As of Calcite 1.41, SqlCallBinding.permutedCall() only pads omitted
     * arguments with DEFAULT markers when the operand metadata reports
     * isFixedParameters()==true. Our ExtTableFunctionTypeChecker reports false
     * (so Calcite's SQL:2003 routine resolution does not run canCastFrom() on
     * CURSOR-typed params), so it neither pads nor correctly positions a middle
     * omission (e.g. supplying init_type but not num_iterations). The whole
     * validation/coercion path (HeavyDBTypeCoercion) and sql-to-rel conversion
     * expect a DEFAULT-padded, correctly-positioned permutation, so we build it
     * here, indexing by getParamNames() (the cursor-field-stripped names, which
     * match both the named-argument syntax and the keys of getDefaultValues()).
     */
    public SqlCall permuteOperandsWithDefaultMarkers(SqlCall call) {
      final List<SqlNode> operands = call.getOperandList();
      final boolean named = operands.stream().anyMatch(
              op -> op != null && op.getKind() == SqlKind.ARGUMENT_ASSIGNMENT);
      if (!named) {
        return call;
      }

      final List<String> paramNames = getParamNames();
      final int numArgs = getArgTypes().size();
      final SqlNode[] permuted = new SqlNode[numArgs];
      // ARGUMENT_ASSIGNMENT operand: operand(0) is the value, operand(1) the id.
      for (SqlNode op : operands) {
        final SqlCall assignment = (SqlCall) op;
        final SqlIdentifier id = assignment.operand(1);
        final String argName = id.getSimple();
        for (int i = 0; i < numArgs; i++) {
          if (paramNames.get(i).equalsIgnoreCase(argName)) {
            permuted[i] = assignment.operand(0);
            break;
          }
        }
      }
      for (int i = 0; i < numArgs; i++) {
        if (permuted[i] == null) {
          permuted[i] = SqlStdOperatorTable.DEFAULT.createCall(call.getParserPosition());
        }
      }
      return createCall(call.getParserPosition(), permuted);
    }

    /* Permutes the call (see permuteOperandsWithDefaultMarkers) and then replaces
     * every DEFAULT marker with the corresponding signature default-value literal,
     * yielding the fully-positional call used for sql-to-rel conversion.
     *
     * signature: my_udtf(Column<int> col, int scalar | default=10)
     *   'table(my_udtf(inp0 => cursor(select int_col from table)))'  ->
     *   'table(my_udtf(cursor(select int_col from table), 10))'
     *   'table(my_udtf(cursor(select int_col from table), DEFAULT))' ->
     *   'table(my_udtf(cursor(select int_col from table), 10))'
     */
    public SqlCall rewriteCallWithDefaultArguments(SqlCall call) {
      final SqlCall permutedCall = permuteOperandsWithDefaultMarkers(call);
      final List<String> paramNames = getParamNames();
      final List<SqlNode> operands = permutedCall.getOperandList();
      final List<SqlNode> result = new java.util.ArrayList<SqlNode>();
      for (int i = 0; i < operands.size(); i++) {
        final SqlNode op = operands.get(i);
        if (op != null && op.getKind() == SqlKind.DEFAULT) {
          final Comparable<?> defaultVal = getDefaultValues().get(paramNames.get(i));
          result.add(createLiteralForDefaultValue(defaultVal, call.getParserPosition()));
        } else {
          result.add(op);
        }
      }
      return createCall(call.getParserPosition(), result.toArray(new SqlNode[0]));
    }

    SqlLiteral createLiteralForDefaultValue(Comparable<?> value, SqlParserPos pos) {
      if (value instanceof Integer || value instanceof Long || value instanceof Float
              || value instanceof Double) {
        return SqlLiteral.createExactNumeric(value.toString(), pos);
      } else if (value instanceof Boolean) {
        Boolean asBool = (Boolean) value;
        return SqlLiteral.createBoolean(asBool.booleanValue(), pos);
      } else if (value instanceof String) {
        return SqlLiteral.createCharString(value.toString(), pos);
      } else {
        return null;
      }
    }

    @Override
    public boolean checkOperandTypes(SqlCallBinding callBinding, boolean throwOnFailure) {
      // We need to override this because the default Calcite implementation adds logic to
      // handle default values before deferring typechecking to the operator's own
      // SqlOperandTypeChecker. Since we want to handle default values differently for
      // UDTFs, this method bypasses that logic and simply calls the type checker
      // directly.
      return getOperandTypeChecker().checkOperandTypes(callBinding, throwOnFailure);
    }

    private final List<ExtArgumentType> arg_types;
    private final List<ExtArgumentType> outs;
    private final List<String> arg_names;
    private final List<String> pretty_arg_names;
    private final List<String> out_names;
    private final Map<String, String> options;
    private final Map<String, List<ExtArgumentType>> cursor_field_types;
    private final Map<String, Comparable<?>> default_values;
  }

  //
  // Temporary internal accessors for passing poly data into UDTFs
  //

  static class HeavyDB_Geo_PolyBoundsPtr extends SqlFunction {
    HeavyDB_Geo_PolyBoundsPtr() {
      super("HeavyDB_Geo_PolyBoundsPtr",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.BIGINT);
    }
  }

  static class convert_meters_to_pixel_width extends SqlFunction {
    convert_meters_to_pixel_width() {
      super("convert_meters_to_pixel_width",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.NUMERIC,
                      SqlTypeFamily.ANY,
                      SqlTypeFamily.NUMERIC,
                      SqlTypeFamily.NUMERIC,
                      SqlTypeFamily.NUMERIC,
                      SqlTypeFamily.NUMERIC),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 6;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.DOUBLE);
    }
  }

  static class convert_meters_to_pixel_height extends SqlFunction {
    convert_meters_to_pixel_height() {
      super("convert_meters_to_pixel_height",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.NUMERIC,
                      SqlTypeFamily.ANY,
                      SqlTypeFamily.NUMERIC,
                      SqlTypeFamily.NUMERIC,
                      SqlTypeFamily.NUMERIC,
                      SqlTypeFamily.NUMERIC),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 6;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.DOUBLE);
    }
  }

  static class is_point_in_view extends SqlFunction {
    is_point_in_view() {
      super("is_point_in_view",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY,
                      SqlTypeFamily.NUMERIC,
                      SqlTypeFamily.NUMERIC,
                      SqlTypeFamily.NUMERIC,
                      SqlTypeFamily.NUMERIC),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 5;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.BOOLEAN);
    }
  }

  static class is_point_size_in_view extends SqlFunction {
    is_point_size_in_view() {
      super("is_point_size_in_view",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.ANY,
                      SqlTypeFamily.NUMERIC,
                      SqlTypeFamily.NUMERIC,
                      SqlTypeFamily.NUMERIC,
                      SqlTypeFamily.NUMERIC,
                      SqlTypeFamily.NUMERIC),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 6;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.BOOLEAN);
    }
  }

  public static class usTimestamp extends SqlFunction {
    public usTimestamp() {
      super("usTIMESTAMP",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.STRING,
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.TIMESTAMP, 6);
    }
  }

  public static class nsTimestamp extends SqlFunction {
    public nsTimestamp() {
      super("nsTIMESTAMP",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.STRING,
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.TIMESTAMP, 9);
    }
  }

  public class ForwardFill extends SqlAggFunction {
    public ForwardFill() {
      super("FORWARD_FILL",
              null,
              SqlKind.WINDOW,
              ReturnTypes.ARG0,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM,
              false,
              true,
              Optionality.FORBIDDEN);
    }

    @Override
    public boolean allowsFraming() {
      return false;
    }
  }

  public class BackwardFill extends SqlAggFunction {
    public BackwardFill() {
      super("BACKWARD_FILL",
              null,
              SqlKind.WINDOW,
              ReturnTypes.ARG0,
              null,
              OperandTypes.family(SqlTypeFamily.ANY),
              SqlFunctionCategory.SYSTEM,
              false,
              true,
              Optionality.FORBIDDEN);
    }

    @Override
    public boolean allowsFraming() {
      return false;
    }
  }

  //
  // H3 functions
  //

  static class H3_CellToBoundary_POLYGON extends SqlFunction {
    H3_CellToBoundary_POLYGON() {
      super("H3_CellToBoundary_POLYGON",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.INTEGER),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }
  }

  static class S2_CellToBoundary_POLYGON extends SqlFunction {
    S2_CellToBoundary_POLYGON() {
      super("S2_CellToBoundary_POLYGON",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.INTEGER),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }
  }

  static class A5_CellToBoundary_POLYGON extends SqlFunction {
    A5_CellToBoundary_POLYGON() {
      super("A5_CellToBoundary_POLYGON",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.INTEGER),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.GEOMETRY);
    }
  }

  static class H3_CellToPoint extends SqlFunction {
    H3_CellToPoint() {
      super("H3_CellToPoint",
              SqlKind.OTHER_FUNCTION,
              null,
              null,
              OperandTypes.family(SqlTypeFamily.INTEGER),
              SqlFunctionCategory.SYSTEM);
    }

    @Override
    public RelDataType inferReturnType(SqlOperatorBinding opBinding) {
      assert opBinding.getOperandCount() == 1;
      final RelDataTypeFactory typeFactory = opBinding.getTypeFactory();
      return typeFactory.createSqlType(SqlTypeName.INTEGER);
    }
  }
}

// End HeavyDBSqlOperatorTable.java
