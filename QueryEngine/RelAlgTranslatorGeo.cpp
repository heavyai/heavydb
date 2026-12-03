/*
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <vector>

#include "Geospatial/Compression.h"
#include "Geospatial/H3Shim.h"
#include "Geospatial/Types.h"
#include "QueryEngine/ExpressionRewrite.h"
#include "QueryEngine/GeoOperators/Transform.h"
#include "QueryEngine/RelAlgTranslator.h"

extern bool g_enable_geo_ops_on_uncompressed_coords;
extern bool g_enable_geo_row_prefilter;

std::vector<std::shared_ptr<Analyzer::Expr>> RelAlgTranslator::translateGeoColumn(
    const RexInput* rex_input,
    SQLTypeInfo& ti,
    const bool with_bounds,
    const bool expand_geo_col) const {
  std::vector<std::shared_ptr<Analyzer::Expr>> args;
  const auto source = rex_input->getSourceNode();
  const auto it_rte_idx = input_to_nest_level_.find(source);
  CHECK(it_rte_idx != input_to_nest_level_.end());
  const int rte_idx = it_rte_idx->second;
  const auto& in_metainfo = source->getOutputMetainfo();

  int32_t db_id{0};
  int32_t table_id{0};
  int column_id{-1};
  const Catalog_Namespace::Catalog* catalog{nullptr};
  const auto scan_source = dynamic_cast<const RelScan*>(source);
  if (scan_source) {
    // We're at leaf (scan) level and not supposed to have input metadata,
    // the name and type information come directly from the catalog.
    CHECK(in_metainfo.empty());

    const auto td = scan_source->getTableDescriptor();
    table_id = td->tableId;

    catalog = &scan_source->getCatalog();
    db_id = catalog->getDatabaseId();
    const auto gcd =
        catalog->getMetadataForColumnBySpi(table_id, rex_input->getIndex() + 1);
    CHECK(gcd);
    ti = gcd->columnType;
    column_id = gcd->columnId;

  } else {
    // Likely backed by a temp table. Read the table ID from the source node and negate it
    // (see RelAlgTranslator::translateInput)
    table_id = -source->getId();

    if (with_bounds) {
      throw QueryNotSupported(
          "Geospatial columns not yet supported in intermediate results.");
    }

    CHECK(!in_metainfo.empty());
    CHECK_GE(rte_idx, 0);
    column_id = rex_input->getIndex();
    CHECK_LT(static_cast<size_t>(column_id), in_metainfo.size());
    ti = in_metainfo[column_id].get_type_info();
    if (expand_geo_col && ti.is_geometry()) {
      throw QueryNotSupported(
          "Geospatial columns not yet supported in this temporary table context.");
    }
  }

  if (!IS_GEO(ti.get_type())) {
    throw QueryNotSupported(
        "Geospatial expression and operator require geospatial column as their input "
        "argument(s)");
  }

  // Return geo column reference. The geo column may be expanded if required for extension
  // function arguments. Otherwise, the geo column reference will be translated into
  // physical columns as required. Bounds column will be added if present and requested.
  if (expand_geo_col) {
    for (auto i = 0; i < ti.get_physical_coord_cols(); i++) {
      CHECK(catalog);
      const auto pcd = catalog->getMetadataForColumnBySpi(
          table_id, SPIMAP_GEO_PHYSICAL_INPUT(rex_input->getIndex(), i + 1));
      auto pcol_ti = pcd->columnType;
      args.push_back(std::make_shared<Analyzer::ColumnVar>(
          pcol_ti, shared::ColumnKey{db_id, table_id, pcd->columnId}, rte_idx));
    }
  } else {
    args.push_back(std::make_shared<Analyzer::ColumnVar>(
        ti, shared::ColumnKey{db_id, table_id, column_id}, rte_idx));
  }
  if (with_bounds && ti.has_bounds()) {
    CHECK(catalog);
    const auto bounds_cd = catalog->getMetadataForColumnBySpi(
        table_id,
        SPIMAP_GEO_PHYSICAL_INPUT(rex_input->getIndex(),
                                  ti.get_physical_coord_cols() + 1));
    auto bounds_ti = bounds_cd->columnType;
    args.push_back(std::make_shared<Analyzer::ColumnVar>(
        bounds_ti, shared::ColumnKey{db_id, table_id, bounds_cd->columnId}, rte_idx));
  }
  return args;
}

std::vector<std::shared_ptr<Analyzer::Expr>> RelAlgTranslator::translateGeoLiteral(
    const RexLiteral* rex_literal,
    SQLTypeInfo& ti,
    bool with_bounds) const {
  CHECK(rex_literal);
  if (rex_literal->getType() != kTEXT) {
    throw std::runtime_error("Geo literals must be strings");
  }

  // TODO: use geo conversion here
  const auto e = translateLiteral(rex_literal);
  auto wkt = std::dynamic_pointer_cast<Analyzer::Constant>(e);
  CHECK(wkt);
  std::vector<double> coords;
  std::vector<double> bounds;
  std::vector<int> ring_sizes;
  std::vector<int> poly_rings;
  int32_t srid = ti.get_output_srid();
  const bool validate_with_geos_if_available = false;
  if (!Geospatial::GeoTypesFactory::getGeoColumns(*wkt->get_constval().stringval,
                                                  ti,
                                                  coords,
                                                  bounds,
                                                  ring_sizes,
                                                  poly_rings,
                                                  validate_with_geos_if_available)) {
    throw QueryNotSupported("Could not read geometry from text");
  }
  ti.set_subtype(kGEOMETRY);
  ti.set_input_srid(srid);
  ti.set_output_srid(srid);
  // Compress geo literals by default
  if (srid == 4326) {
    ti.set_compression(kENCODING_GEOINT);
    ti.set_comp_param(32);
  }

  std::vector<std::shared_ptr<Analyzer::Expr>> args;

  std::vector<uint8_t> compressed_coords = Geospatial::compress_coords(coords, ti);
  std::list<std::shared_ptr<Analyzer::Expr>> compressed_coords_exprs;
  for (auto cc : compressed_coords) {
    Datum d;
    d.tinyintval = cc;
    auto e = makeExpr<Analyzer::Constant>(kTINYINT, false, d);
    compressed_coords_exprs.push_back(e);
  }
  SQLTypeInfo arr_ti = SQLTypeInfo(kARRAY, true);
  arr_ti.set_subtype(kTINYINT);
  arr_ti.set_size(compressed_coords.size() * sizeof(int8_t));
  arr_ti.set_compression(ti.get_compression());
  arr_ti.set_comp_param((ti.get_compression() == kENCODING_GEOINT) ? 32 : 64);
  args.push_back(makeExpr<Analyzer::Constant>(arr_ti, false, compressed_coords_exprs));

  auto lit_type = ti.get_type();
  if (lit_type == kMULTILINESTRING || lit_type == kPOLYGON || lit_type == kMULTIPOLYGON) {
    // [linest]ring sizes
    std::list<std::shared_ptr<Analyzer::Expr>> ring_size_exprs;
    for (auto c : ring_sizes) {
      Datum d;
      d.intval = c;
      auto e = makeExpr<Analyzer::Constant>(kINT, false, d);
      ring_size_exprs.push_back(e);
    }
    SQLTypeInfo arr_ti = SQLTypeInfo(kARRAY, true);
    arr_ti.set_subtype(kINT);
    arr_ti.set_size(ring_sizes.size() * sizeof(int32_t));
    args.push_back(makeExpr<Analyzer::Constant>(arr_ti, false, ring_size_exprs));

    // poly rings
    if (lit_type == kMULTIPOLYGON) {
      std::list<std::shared_ptr<Analyzer::Expr>> poly_rings_exprs;
      for (auto c : poly_rings) {
        Datum d;
        d.intval = c;
        auto e = makeExpr<Analyzer::Constant>(kINT, false, d);
        poly_rings_exprs.push_back(e);
      }
      SQLTypeInfo arr_ti = SQLTypeInfo(kARRAY, true);
      arr_ti.set_subtype(kINT);
      arr_ti.set_size(poly_rings.size() * sizeof(int32_t));
      args.push_back(makeExpr<Analyzer::Constant>(arr_ti, false, poly_rings_exprs));
    }
  }

  if (with_bounds && ti.has_bounds()) {
    // bounds
    std::list<std::shared_ptr<Analyzer::Expr>> bounds_exprs;
    for (auto b : bounds) {
      Datum d;
      d.doubleval = b;
      auto e = makeExpr<Analyzer::Constant>(kDOUBLE, false, d);
      bounds_exprs.push_back(e);
    }
    SQLTypeInfo arr_ti = SQLTypeInfo(kARRAY, true);
    arr_ti.set_subtype(kDOUBLE);
    arr_ti.set_size(bounds.size() * sizeof(double));
    args.push_back(makeExpr<Analyzer::Constant>(arr_ti, false, bounds_exprs));
  }

  return args;
}

namespace {

std::string suffix(SQLTypes type) {
  if (type == kPOINT) {
    return std::string("_Point");
  }
  if (type == kMULTIPOINT) {
    return std::string("_MultiPoint");
  }
  if (type == kLINESTRING) {
    return std::string("_LineString");
  }
  if (type == kMULTILINESTRING) {
    return std::string("_MultiLineString");
  }
  if (type == kPOLYGON) {
    return std::string("_Polygon");
  }
  if (type == kMULTIPOLYGON) {
    return std::string("_MultiPolygon");
  }
  throw QueryNotSupported("Unsupported argument type");
}

SQLTypes get_ti_from_geo(const Geospatial::GeoBase* geo) {
  CHECK(geo);
  switch (geo->getType()) {
    case Geospatial::GeoBase::GeoType::kPOINT: {
      return kPOINT;
    }
    case Geospatial::GeoBase::GeoType::kMULTIPOINT: {
      return kMULTIPOINT;
    }
    case Geospatial::GeoBase::GeoType::kLINESTRING: {
      return kLINESTRING;
    }
    case Geospatial::GeoBase::GeoType::kMULTILINESTRING: {
      return kMULTILINESTRING;
    }
    case Geospatial::GeoBase::GeoType::kPOLYGON: {
      return kPOLYGON;
    }
    case Geospatial::GeoBase::GeoType::kMULTIPOLYGON: {
      return kMULTIPOLYGON;
    }
    default:
      UNREACHABLE();
      return kNULLT;
  }
}

}  // namespace

std::vector<std::shared_ptr<Analyzer::Expr>> RelAlgTranslator::translateGeoFunctionArg(
    const RexScalar* rex_scalar,
    SQLTypeInfo& arg_ti,
    const bool with_bounds,
    const bool expand_geo_col,
    const bool is_projection,
    const bool use_geo_expressions,
    const bool try_to_compress,
    const bool allow_gdal_transforms) const {
  std::vector<std::shared_ptr<Analyzer::Expr>> geoargs;

  const auto rex_input = dynamic_cast<const RexInput*>(rex_scalar);
  if (rex_input) {
    const auto input = translateInput(rex_input);
    const auto column = dynamic_cast<const Analyzer::ColumnVar*>(input.get());
    if (!column || !column->get_type_info().is_geometry()) {
      throw QueryNotSupported("Geo function is expecting a geo column argument");
    }
    if (use_geo_expressions) {
      arg_ti = column->get_type_info();
      return {makeExpr<Analyzer::GeoColumnVar>(column, with_bounds)};
    }
    return translateGeoColumn(rex_input, arg_ti, with_bounds, expand_geo_col);
  }
  const auto rex_function = dynamic_cast<const RexFunctionOperator*>(rex_scalar);
  if (rex_function) {
    if (rex_function->getName() == "ST_Transform"sv) {
      CHECK_EQ(size_t(2), rex_function->size());
      const auto rex_scalar0 =
          dynamic_cast<const RexScalar*>(rex_function->getOperand(0));
      if (!rex_scalar0) {
        throw QueryNotSupported(rex_function->getName() + ": unexpected first argument");
      }

      const auto rex_literal =
          dynamic_cast<const RexLiteral*>(rex_function->getOperand(1));
      if (!rex_literal) {
        throw QueryNotSupported(rex_function->getName() +
                                ": second argument is expected to be a literal");
      }
      const auto e = translateLiteral(rex_literal);
      auto ce = std::dynamic_pointer_cast<Analyzer::Constant>(e);
      if (!ce || !e->get_type_info().is_integer()) {
        throw QueryNotSupported(rex_function->getName() + ": expecting integer SRID");
      }
      int32_t srid = 0;
      if (e->get_type_info().get_type() == kSMALLINT) {
        srid = static_cast<int32_t>(ce->get_constval().smallintval);
      } else if (e->get_type_info().get_type() == kTINYINT) {
        srid = static_cast<int32_t>(ce->get_constval().tinyintval);
      } else if (e->get_type_info().get_type() == kINT) {
        srid = static_cast<int32_t>(ce->get_constval().intval);
      } else {
        throw QueryNotSupported(rex_function->getName() + ": expecting integer SRID");
      }
      bool allow_result_gdal_transform = false;
      const auto rex_function0 = dynamic_cast<const RexFunctionOperator*>(rex_scalar0);
      if (rex_function0 && func_resolve(rex_function0->getName(),
                                        "ST_Intersection"sv,
                                        "ST_Difference"sv,
                                        "ST_Union"sv,
                                        "ST_Buffer"sv,
                                        "ST_ConcaveHull"sv,
                                        "ST_ConvexHull"sv)) {
        // TODO: the design of geo operators currently doesn't allow input srid overrides.
        // For example, in case of ST_Area(ST_Transform(ST_Buffer(geo_column,0), 900913))
        // we can ask geos runtime to transform ST_Buffer's output from 4326 to 900913,
        // however, ST_Area geo operator would still rely on the first arg's typeinfo
        // to codegen srid arg values in the ST_Area_ extension function call. And it will
        // still pick up that transform so the coords will be transformed to 900913 twice.

        // Sink result transform into geos runtime
        // allow_result_gdal_transform = true;
      }
      if (!allow_gdal_transforms && !allow_result_gdal_transform) {
        if (srid != 900913 && ((use_geo_expressions || is_projection) && srid != 4326 &&
                               !spatial_type::Transform::isUtm(srid))) {
          throw QueryNotSupported(rex_function->getName() + ": unsupported output SRID " +
                                  std::to_string(srid));
        }
      }
      arg_ti.set_output_srid(srid);  // Forward output srid down to argument translation
      bool arg0_use_geo_expressions = is_projection ? true : use_geo_expressions;
      if (allow_gdal_transforms) {
        arg0_use_geo_expressions = false;
      }
      auto arg0 = translateGeoFunctionArg(rex_scalar0,
                                          arg_ti,
                                          with_bounds,
                                          expand_geo_col,
                                          is_projection,
                                          arg0_use_geo_expressions);

      if (use_geo_expressions) {
        CHECK_EQ(arg0.size(), size_t(1));
        auto arg0_ti = arg0.front()->get_type_info();  // make a copy so we can override
        arg0_ti.set_output_srid(srid);
        if (arg0_ti.get_type() == kPOINT) {
          // the output type is going to be fully transformed, so set the input srid to
          // the output srid
          const auto input_srid = arg0_ti.get_input_srid();
          arg0_ti.set_input_srid(srid);
          // geo transforms projections leave the result decompressed in a register
          arg0_ti.set_compression(kENCODING_NONE);
          arg0_ti.set_comp_param(0);
          // reset recursive arg_ti, as the output type of transform will be properly
          // transformed to the desired SRID
          arg_ti.set_output_srid(srid);
          arg_ti.set_input_srid(srid);
          return {makeExpr<Analyzer::GeoTransformOperator>(
              arg0_ti, rex_function->getName(), arg0, input_srid, srid)};
        } else {
          if (auto geo_constant =
                  std::dynamic_pointer_cast<Analyzer::GeoConstant>(arg0.front())) {
            // fold transform
            auto cast_geo_constant = geo_constant->add_cast(arg0_ti);
            // update return type info
            arg_ti = cast_geo_constant->get_type_info();
            return {cast_geo_constant};
          } else if (auto col_var =
                         std::dynamic_pointer_cast<Analyzer::ColumnVar>(arg0.front())) {
            const auto& col_ti = col_var->get_type_info();
            CHECK(col_ti.is_geometry());
            if (col_ti.get_type() != kPOINT) {
              arg_ti.set_input_srid(col_ti.get_input_srid());
              // fall through to transform code below
            }
          } else {
            if (!allow_gdal_transforms && !allow_result_gdal_transform) {
              throw std::runtime_error(
                  "Transform on non-POINT geospatial types not yet supported in this "
                  "context.");
            }
          }
        }
      }

      if (arg_ti.get_input_srid() > 0) {
        if (!allow_gdal_transforms && !allow_result_gdal_transform) {
          if (arg_ti.get_input_srid() != 4326) {
            throw QueryNotSupported(rex_function->getName() +
                                    ": unsupported input SRID " +
                                    std::to_string(arg_ti.get_input_srid()));
          }
        }
        // Established that the input SRID is valid
        if (allow_result_gdal_transform) {
          // If gdal transform has been allowed, then it has been sunk into geos runtime.
          // The returning geometry has already been transformed, de-register transform.
          if (arg_ti.get_input_srid() != srid) {
            arg_ti.set_input_srid(srid);
          }
        }
        arg_ti.set_output_srid(srid);
      } else {
        throw QueryNotSupported(rex_function->getName() +
                                ": unexpected input SRID, unable to transform");
      }
      return arg0;
    } else if (func_resolve(
                   rex_function->getName(), "ST_GeomFromText"sv, "ST_GeogFromText"sv)) {
      CHECK(rex_function->size() == size_t(1) || rex_function->size() == size_t(2));
      if (use_geo_expressions) {
        int32_t srid = 0;
        if (rex_function->size() == 2) {
          // user supplied srid
          const auto rex_literal =
              dynamic_cast<const RexLiteral*>(rex_function->getOperand(1));
          if (!rex_literal) {
            throw QueryNotSupported(rex_function->getName() +
                                    ": second argument is expected to be a literal");
          }
          const auto e = translateLiteral(rex_literal);
          auto ce = std::dynamic_pointer_cast<Analyzer::Constant>(e);
          if (!ce || !e->get_type_info().is_integer()) {
            throw QueryNotSupported(rex_function->getName() + ": expecting integer SRID");
          }
          if (e->get_type_info().get_type() == kSMALLINT) {
            srid = static_cast<int32_t>(ce->get_constval().smallintval);
          } else if (e->get_type_info().get_type() == kTINYINT) {
            srid = static_cast<int32_t>(ce->get_constval().tinyintval);
          } else if (e->get_type_info().get_type() == kINT) {
            srid = static_cast<int32_t>(ce->get_constval().intval);
          } else {
            throw QueryNotSupported(rex_function->getName() + " expecting integer SRID");
          }
          if (srid != 0 && srid != 4326 && srid != 900913) {
            throw QueryNotSupported(rex_function->getName() + ": unsupported SRID " +
                                    std::to_string(srid));
          }
        }
        arg_ti.set_input_srid(srid);  // Input SRID
        // leave the output srid unset in case a transform was above us

        if (rex_function->getName() == "ST_GeogFromText"sv) {
          arg_ti.set_subtype(kGEOGRAPHY);
        } else {
          arg_ti.set_subtype(kGEOMETRY);
        }

        auto func_args = translateGeoFunctionArg(rex_function->getOperand(0),
                                                 arg_ti,
                                                 with_bounds,
                                                 expand_geo_col,
                                                 is_projection,
                                                 use_geo_expressions);
        CHECK_GE(func_args.size(), size_t(1));
        return func_args;
      }

      // First - register srid, then send it to geo literal translation
      int32_t srid = 0;
      if (rex_function->size() == 2) {
        const auto rex_literal =
            dynamic_cast<const RexLiteral*>(rex_function->getOperand(1));
        if (!rex_literal) {
          throw QueryNotSupported(rex_function->getName() +
                                  ": second argument is expected to be a literal");
        }
        const auto e = translateLiteral(rex_literal);
        auto ce = std::dynamic_pointer_cast<Analyzer::Constant>(e);
        if (!ce || !e->get_type_info().is_integer()) {
          throw QueryNotSupported(rex_function->getName() + ": expecting integer SRID");
        }
        if (e->get_type_info().get_type() == kSMALLINT) {
          srid = static_cast<int32_t>(ce->get_constval().smallintval);
        } else if (e->get_type_info().get_type() == kTINYINT) {
          srid = static_cast<int32_t>(ce->get_constval().tinyintval);
        } else if (e->get_type_info().get_type() == kINT) {
          srid = static_cast<int32_t>(ce->get_constval().intval);
        } else {
          throw QueryNotSupported(rex_function->getName() + " expecting integer SRID");
        }
        if (srid != 0 && srid != 4326 && srid != 900913) {
          throw QueryNotSupported(rex_function->getName() + ": unsupported SRID " +
                                  std::to_string(srid));
        }
      }
      arg_ti.set_input_srid(srid);   // Input SRID
      arg_ti.set_output_srid(srid);  // Output SRID is the same - no transform

      const auto rex_literal =
          dynamic_cast<const RexLiteral*>(rex_function->getOperand(0));
      if (!rex_literal) {
        throw QueryNotSupported(rex_function->getName() +
                                " expects a string literal as first argument");
      }
      auto arg0 = translateGeoLiteral(rex_literal, arg_ti, with_bounds);
      arg_ti.set_subtype((rex_function->getName() == "ST_GeogFromText"sv) ? kGEOGRAPHY
                                                                          : kGEOMETRY);
      return arg0;
    } else if (rex_function->getName() == "ST_PointN"sv) {
      // uses geo expressions
      const auto rex_scalar0 =
          dynamic_cast<const RexScalar*>(rex_function->getOperand(0));
      if (!rex_scalar0) {
        throw QueryNotSupported(rex_function->getName() +
                                ": expects scalar as first argument");
      }
      auto arg0 = translateGeoFunctionArg(rex_scalar0,
                                          arg_ti,
                                          with_bounds,
                                          expand_geo_col,
                                          /*is_projection=*/false,
                                          /*use_geo_expressions=*/true);
      CHECK_EQ(arg0.size(), size_t(1));
      CHECK(arg0.front());
      if (arg0.front()->get_type_info().get_type() != kLINESTRING) {
        throw QueryNotSupported(rex_function->getName() +
                                " expects LINESTRING as first argument");
      }
      const auto rex_literal =
          dynamic_cast<const RexLiteral*>(rex_function->getOperand(1));
      if (!rex_literal) {
        throw QueryNotSupported(rex_function->getName() +
                                ": second argument is expected to be a literal");
      }
      const auto e = translateLiteral(rex_literal);
      if (!e ||
          !shared::is_any<kSMALLINT, kTINYINT, kINT>(e->get_type_info().get_type())) {
        throw QueryNotSupported(rex_function->getName() +
                                " expecting integer index as second argument");
      }
      arg0.push_back(e);
      auto oper_ti =
          arg0.front()->get_type_info();  // make a copy so we can reset nullness and type
      oper_ti.set_type(kPOINT);
      oper_ti.set_notnull(false);

      arg_ti = oper_ti;  // TODO: remove

      return {makeExpr<Analyzer::GeoOperator>(oper_ti, rex_function->getName(), arg0)};

    } else if (rex_function->getName() == "ST_StartPoint"sv ||
               rex_function->getName() == "ST_EndPoint"sv) {
      std::vector<std::shared_ptr<Analyzer::Expr>> args;
      CHECK_EQ(size_t(1), rex_function->size());
      const auto arg_exprs = translateGeoFunctionArg(rex_function->getOperand(0),
                                                     arg_ti,
                                                     with_bounds,
                                                     expand_geo_col,
                                                     is_projection,
                                                     /*use_geo_expressions=*/true);
      CHECK_EQ(arg_exprs.size(), size_t(1));
      CHECK(arg_exprs.front());
      const auto arg_expr_ti = arg_exprs.front()->get_type_info();
      if (arg_expr_ti.get_type() != kLINESTRING) {
        throw QueryNotSupported(rex_function->getName() +
                                " expected LINESTRING argument. Received " +
                                arg_expr_ti.toString());
      }
      args.push_back(arg_exprs.front());

      auto oper_ti = args.back()->get_type_info();  // make a copy so we can override type
      oper_ti.set_type(kPOINT);

      arg_ti = oper_ti;  // TODO: remove

      return {makeExpr<Analyzer::GeoOperator>(oper_ti, rex_function->getName(), args)};
    } else if (rex_function->getName() == "ST_SRID"sv) {
      CHECK_EQ(size_t(1), rex_function->size());
      const auto rex_scalar0 =
          dynamic_cast<const RexScalar*>(rex_function->getOperand(0));
      if (!rex_scalar0) {
        throw QueryNotSupported(rex_function->getName() +
                                ": expects scalar as first argument");
      }
      auto arg0 =
          translateGeoFunctionArg(rex_scalar0, arg_ti, with_bounds, expand_geo_col);
      if (!IS_GEO(arg_ti.get_type())) {
        throw QueryNotSupported(rex_function->getName() + " expects geometry argument");
      }
      return arg0;
    } else if (rex_function->getName() == "ST_SetSRID"sv) {
      CHECK_EQ(size_t(2), rex_function->size());
      const auto rex_literal =
          dynamic_cast<const RexLiteral*>(rex_function->getOperand(1));
      if (!rex_literal) {
        throw QueryNotSupported(rex_function->getName() +
                                ": second argument is expected to be a literal");
      }
      const auto e = translateLiteral(rex_literal);
      auto ce = std::dynamic_pointer_cast<Analyzer::Constant>(e);
      if (!ce || !e->get_type_info().is_integer()) {
        throw QueryNotSupported(rex_function->getName() + ": expecting integer SRID");
      }
      int32_t srid = 0;
      if (e->get_type_info().get_type() == kSMALLINT) {
        srid = static_cast<int32_t>(ce->get_constval().smallintval);
      } else if (e->get_type_info().get_type() == kTINYINT) {
        srid = static_cast<int32_t>(ce->get_constval().tinyintval);
      } else if (e->get_type_info().get_type() == kINT) {
        srid = static_cast<int32_t>(ce->get_constval().intval);
      } else {
        throw QueryNotSupported(rex_function->getName() + ": expecting integer SRID");
      }

      const auto rex_scalar0 =
          dynamic_cast<const RexScalar*>(rex_function->getOperand(0));
      if (!rex_scalar0) {
        throw QueryNotSupported(rex_function->getName() +
                                ": expects scalar as first argument");
      }

      // Only convey the request to compress if dealing with 4326 geo
      auto arg0 = translateGeoFunctionArg(rex_scalar0,
                                          arg_ti,
                                          with_bounds,
                                          expand_geo_col,
                                          is_projection,
                                          use_geo_expressions,
                                          (try_to_compress && (srid == 4326)));

      CHECK(!arg0.empty() && arg0.front());
      if (!IS_GEO(arg_ti.get_type()) && !use_geo_expressions) {
        throw QueryNotSupported(rex_function->getName() + " expects geometry argument");
      }
      arg_ti.set_input_srid(srid);   // Input SRID
      arg_ti.set_output_srid(srid);  // Output SRID is the same - no transform
      if (auto geo_expr = std::dynamic_pointer_cast<Analyzer::GeoExpr>(arg0.front())) {
        CHECK_EQ(arg0.size(), size_t(1));
        auto ti = geo_expr->get_type_info();
        ti.set_input_srid(srid);
        ti.set_output_srid(srid);
        return {geo_expr->add_cast(ti)};
      }
      return arg0;
    } else if (rex_function->getName() == "CastToGeography"sv) {
      CHECK_EQ(size_t(1), rex_function->size());
      const auto rex_scalar0 =
          dynamic_cast<const RexScalar*>(rex_function->getOperand(0));
      if (!rex_scalar0) {
        throw QueryNotSupported(rex_function->getName() +
                                ": expects scalar as first argument");
      }
      auto arg0 = translateGeoFunctionArg(rex_scalar0,
                                          arg_ti,
                                          with_bounds,
                                          expand_geo_col,
                                          /*is_projection=*/false,
                                          use_geo_expressions);
      CHECK(!arg0.empty());
      if (auto geo_expr = std::dynamic_pointer_cast<Analyzer::GeoExpr>(arg0.front())) {
        auto arg_ti = geo_expr->get_type_info();  // make a copy
        arg_ti.set_subtype(kGEOGRAPHY);
        return {geo_expr->add_cast(arg_ti)};
      }
      if (use_geo_expressions) {
        arg_ti = arg0.front()->get_type_info();
        arg_ti.set_subtype(kGEOGRAPHY);
        arg0.front()->set_type_info(arg_ti);
      }
      if (!IS_GEO(arg_ti.get_type())) {
        throw QueryNotSupported(rex_function->getName() + " expects geometry argument");
      }
      if (arg_ti.get_output_srid() != 4326) {
        throw QueryNotSupported(rex_function->getName() +
                                " expects geometry with SRID=4326");
      }
      arg_ti.set_subtype(kGEOGRAPHY);
      return arg0;
    } else if (rex_function->getName() == "ST_Point"sv) {
      CHECK_EQ(size_t(2), rex_function->size());
      arg_ti.set_type(kPOINT);
      arg_ti.set_subtype(kGEOMETRY);
      arg_ti.set_input_srid(0);
      arg_ti.set_output_srid(0);
      arg_ti.set_compression(kENCODING_NONE);

      auto coord1 = translateScalarRex(rex_function->getOperand(0));
      auto coord2 = translateScalarRex(rex_function->getOperand(1));
      auto d_ti = SQLTypeInfo(kDOUBLE, false);
      auto cast_coord1 = coord1->add_cast(d_ti);
      auto cast_coord2 = coord2->add_cast(d_ti);
      // First try to fold to geo literal
      auto folded_coord1 = fold_expr(cast_coord1.get());
      auto folded_coord2 = fold_expr(cast_coord2.get());
      auto const_coord1 = std::dynamic_pointer_cast<Analyzer::Constant>(folded_coord1);
      auto const_coord2 = std::dynamic_pointer_cast<Analyzer::Constant>(folded_coord2);
      if (const_coord1 && const_coord2 && !use_geo_expressions) {
        CHECK(const_coord1->get_type_info().get_type() == kDOUBLE);
        CHECK(const_coord2->get_type_info().get_type() == kDOUBLE);
        std::ostringstream ss;
        ss << std::setprecision(std::numeric_limits<double>::digits10 + 1) << std::fixed;
        ss << "POINT(" << const_coord1->get_constval().doubleval << " "
           << const_coord2->get_constval().doubleval << ")";
        RexLiteral rex_literal{ss.str(), kTEXT, kNULLT, 0, 0, 0, 0};
        auto args = translateGeoLiteral(&rex_literal, arg_ti, false);
        CHECK(arg_ti.get_type() == kPOINT);
        return args;
      }
      const auto is_local_alloca = !is_projection;
      if (!is_local_alloca || use_geo_expressions) {
        if (try_to_compress) {
          arg_ti.set_input_srid(4326);
          arg_ti.set_output_srid(4326);
        }
        return {makeExpr<Analyzer::GeoOperator>(
            arg_ti,
            rex_function->getName(),
            std::vector<std::shared_ptr<Analyzer::Expr>>{folded_coord1, folded_coord2})};
      }
      // Couldn't fold to geo literal, construct [and compress] on the fly
      auto da_ti = SQLTypeInfo(kARRAY, true);
      da_ti.set_subtype(kDOUBLE);
      da_ti.set_size(16);
      if (try_to_compress) {
        // Switch to compressed coord array
        da_ti.set_subtype(kINT);
        da_ti.set_size(8);
        da_ti.set_input_srid(4326);
        da_ti.set_output_srid(4326);
        da_ti.set_compression(kENCODING_GEOINT);
        da_ti.set_comp_param(32);
        // Register point compression
        arg_ti.set_input_srid(4326);
        arg_ti.set_output_srid(4326);
        arg_ti.set_compression(kENCODING_GEOINT);
        arg_ti.set_comp_param(32);
      }
      auto cast_coords = {folded_coord1, folded_coord2};
      auto ae = makeExpr<Analyzer::ArrayExpr>(da_ti, cast_coords, false, is_local_alloca);
      SQLTypeInfo tia_ti = da_ti;
      tia_ti.set_subtype(kTINYINT);
      return {makeExpr<Analyzer::UOper>(tia_ti, false, kCAST, ae)};
    } else if (func_resolve(rex_function->getName(),
                            "H3_CellToBoundary_POLYGON"sv,
                            "H3_CellToPoint"sv)) {
      return {translateGeoH3Function(rex_function, arg_ti)};
    } else if (rex_function->getName() == "ST_Centroid"sv) {
      CHECK_EQ(size_t(1), rex_function->size());
      arg_ti.set_type(kPOINT);
      arg_ti.set_subtype(kGEOMETRY);
      arg_ti.set_input_srid(0);
      arg_ti.set_output_srid(0);
      arg_ti.set_compression(kENCODING_NONE);

      SQLTypeInfo geo_ti;
      int legacy_transform_srid = 0;  // discard
      auto geoargs = translateGeoFunctionArg(rex_function->getOperand(0),
                                             geo_ti,
                                             /*with_bounds=*/false,
                                             /*expand_geo_col=*/true,
                                             /*is_projection=*/false,
                                             /*use_geo_expressions=*/true);
      CHECK_EQ(geoargs.size(), size_t(1));
      if (geo_ti.get_output_srid() > 0) {
        // Pick up the arg's srid
        arg_ti.set_input_srid(geo_ti.get_output_srid());
        arg_ti.set_output_srid(geo_ti.get_output_srid());
      }
      if (try_to_compress) {
        // Point compression is requested by a higher level [4326] operation
        if (geo_ti.get_output_srid() == 0) {
          // srid-less geo is considered and is forced to be 4326
          arg_ti.set_input_srid(4326);
          arg_ti.set_output_srid(4326);
        } else {
          CHECK_EQ(arg_ti.get_output_srid(), 4326);
        }
        arg_ti.set_compression(kENCODING_GEOINT);
        arg_ti.set_comp_param(32);
      }
      if (geo_ti.get_input_srid() != geo_ti.get_output_srid() &&
          geo_ti.get_output_srid() > 0 &&
          std::dynamic_pointer_cast<Analyzer::ColumnVar>(geoargs.front())) {
        // Centroid argument is transformed before use,
        // pass the transform to the geo operator
        legacy_transform_srid = geo_ti.get_output_srid();
      }
      return {makeExpr<Analyzer::GeoOperator>(
          arg_ti,
          rex_function->getName(),
          std::vector<std::shared_ptr<Analyzer::Expr>>{geoargs.front()},
          legacy_transform_srid > 0 ? std::make_optional<int>(legacy_transform_srid)
                                    : std::nullopt)};
    } else if (func_resolve(rex_function->getName(), "ST_ConvexHull"sv)) {
      CHECK_EQ(size_t(1), rex_function->size());
      // What geo type will the constructor return? Could be anything.
      return {translateUnaryGeoConstructor(rex_function, arg_ti, with_bounds)};
    } else if (func_resolve(rex_function->getName(),
                            "ST_Intersection"sv,
                            "ST_Difference"sv,
                            "ST_Union"sv,
                            "ST_Buffer"sv,
                            "ST_ConcaveHull"sv)) {
      CHECK_EQ(size_t(2), rex_function->size());
      // What geo type will the constructor return? Could be anything.
      return {translateBinaryGeoConstructor(rex_function, arg_ti, with_bounds)};
    } else if (func_resolve(rex_function->getName(), "ST_IsEmpty"sv, "ST_IsValid"sv)) {
      CHECK_EQ(size_t(1), rex_function->size());
      return {translateUnaryGeoPredicate(rex_function, arg_ti, with_bounds)};
    } else if (func_resolve(rex_function->getName(), "ST_Equals"sv)) {
      CHECK_EQ(size_t(2), rex_function->size());
      return {translateBinaryGeoPredicate(rex_function, arg_ti, with_bounds)};
    } else {
      throw QueryNotSupported("Unsupported argument: " + rex_function->getName());
    }
  }
  const auto rex_literal = dynamic_cast<const RexLiteral*>(rex_scalar);
  if (rex_literal) {
    if (use_geo_expressions) {
      const auto translated_literal = translateLiteral(rex_literal);
      auto const translated_literal_type = translated_literal->get_type_info().get_type();
      if (!IS_STRING(translated_literal_type) && !IS_GEO(translated_literal_type)) {
        // This stops crashes in the createGeoType call below due to datum.stringval
        // being uninitialized when the datum isn't even a string, let alone a geo string
        // There needs to be specific handling for ST_NumGeometries in the code above
        // but I don't know what category it would fall over (it's not GEOS, and it
        // returns an INT, not a BOOL or other geo)
        // simon.eves 8/15/22
        throw QueryNotSupported("Geospatial function requires geo literal.");
      }
      const auto constant_expr =
          dynamic_cast<const Analyzer::Constant*>(translated_literal.get());
      CHECK(constant_expr);
      if (constant_expr->get_is_null()) {
        // TODO: we could lift this limitation by assuming a minimum type per function
        throw QueryNotSupported("Geospatial functions require typed nulls.");
      }
      const auto& datum = constant_expr->get_constval();
      CHECK(datum.stringval);
      const bool validate_with_geos_if_available = false;
      auto geospatial_base = Geospatial::GeoTypesFactory::createGeoType(
          *datum.stringval, validate_with_geos_if_available);
      CHECK(geospatial_base);
      SQLTypeInfo ti;
      ti.set_type(get_ti_from_geo(geospatial_base.get()));
      if (arg_ti.get_subtype() == kGEOGRAPHY) {
        ti.set_subtype(kGEOGRAPHY);
      } else {
        ti.set_subtype(kGEOMETRY);
      }
      ti.set_input_srid(arg_ti.get_input_srid());
      ti.set_output_srid(arg_ti.get_output_srid() == 0 ? arg_ti.get_input_srid()
                                                       : arg_ti.get_output_srid());
      // TODO: remove dependence on arg_ti
      if (ti.get_output_srid() == 4326 || arg_ti.get_compression() == kENCODING_GEOINT) {
        ti.set_compression(kENCODING_GEOINT);
        ti.set_comp_param(32);
      }
      ti.set_notnull(true);
      // Before removing dependence on arg_ti need to note that ST_Transform uses it
      // as a vehicle to pass transform output SRID to its args.
      // arg_ti is also expected to be filled with relevant data, which wasn't done here.
      // Not filling arg_ti with the geo constant data (which went to ti instead)
      // resulted in GeoConstant::add_cast adopting a corrupt type info,
      // which later killed codegen. Need to complete arg_ti composition:
      arg_ti = ti;
      return {makeExpr<Analyzer::GeoConstant>(std::move(geospatial_base), ti)};
    }
    return translateGeoLiteral(rex_literal, arg_ti, with_bounds);
  }
  throw QueryNotSupported("Geo function argument not supported");
}

std::shared_ptr<Analyzer::Expr> RelAlgTranslator::translateGeoProjection(
    const RexFunctionOperator* rex_function,
    SQLTypeInfo& ti,
    const bool with_bounds) const {
  // note that this is a bit of a misnomer, as ST_SetSRID embedded in a transform will
  // eventually use geo expressions -- just not here
  const bool use_geo_projections = !(rex_function->getName() == "ST_GeomFromText" ||
                                     rex_function->getName() == "ST_GeogFromText" ||
                                     rex_function->getName() == "ST_SetSRID");
  auto geoargs = translateGeoFunctionArg(rex_function,
                                         ti,
                                         /*with_bounds=*/false,
                                         /*expand_geo_col=*/true,
                                         /*is_projection=*/true,
                                         /*use_geo_expressions=*/use_geo_projections);
  CHECK(!geoargs.empty());
  if (std::dynamic_pointer_cast<const Analyzer::GeoExpr>(geoargs.front()) &&
      !geoargs.front()->get_type_info().is_array()) {
    if (rex_function->getName() == "ST_Transform" &&
        std::dynamic_pointer_cast<const Analyzer::GeoConstant>(geoargs.front())) {
      return makeExpr<Analyzer::GeoUOper>(
          Geospatial::GeoBase::GeoOp::kPROJECTION, ti, ti, geoargs);
    }
    // GeoExpression
    return geoargs.front();
  }
  bool allow_gdal_transform = false;
  if (rex_function->getName() == "ST_Transform") {
    const auto rex_scalar0 = dynamic_cast<const RexScalar*>(rex_function->getOperand(0));
    const auto rex_function0 = dynamic_cast<const RexFunctionOperator*>(rex_scalar0);
    if (rex_function0 && func_resolve(rex_function0->getName(),
                                      "ST_Intersection"sv,
                                      "ST_Difference"sv,
                                      "ST_Union"sv,
                                      "ST_Buffer"sv,
                                      "ST_ConcaveHull"sv,
                                      "ST_ConvexHull"sv)) {
      // Allow projection of gdal-transformed geos outputs
      allow_gdal_transform = true;
    }
  }
  if (use_geo_projections && !allow_gdal_transform) {
    throw std::runtime_error("Geospatial projection for function " +
                             rex_function->toString(RelRexToStringConfig::defaults()) +
                             " not yet supported in this context");
  }
  return makeExpr<Analyzer::GeoUOper>(
      Geospatial::GeoBase::GeoOp::kPROJECTION, ti, ti, geoargs);
}

std::shared_ptr<Analyzer::Expr> RelAlgTranslator::translateGeoH3Function(
    const RexFunctionOperator* rex_function,
    SQLTypeInfo& ti) const {
  // populate the type info
  // we preset the SRIDs to 4326 rather than zero like other ops
  // this may mean we need more code to support ST_Transform but we'll cross that bridge
  // when we get to it
  if (rex_function->getName() == "H3_CellToPoint") {
    ti.set_type(kPOINT);
  } else if (rex_function->getName() == "H3_CellToBoundary_POLYGON") {
    ti.set_type(kPOLYGON);
  } else {
    CHECK(false) << "Unexpected function name '" << rex_function->getName() << "'";
  }
  ti.set_subtype(kGEOMETRY);
  ti.set_input_srid(4326);
  ti.set_output_srid(4326);
  ti.set_comp_param(0);
  ti.set_compression(kENCODING_NONE);

  // the input parameter should be a single BIGINT which could either be a constant
  // literal or the output from another H3 function, so we fold it regardless
  // @TODO optimize constant literal case, but that's really not that likely
  CHECK_EQ(size_t(1), rex_function->size());
  auto cell = translateScalarRex(rex_function->getOperand(0));
  auto cast_cell = cell->add_cast(SQLTypeInfo(kBIGINT, false));
  auto folded_cell = fold_expr(cast_cell.get());
  auto folded_cell_args = {folded_cell};

  // create the GeoH3Oper
  return makeExpr<Analyzer::GeoH3Oper>(rex_function->getName(), ti, folded_cell_args);
}

std::shared_ptr<Analyzer::Expr> RelAlgTranslator::translateBinaryGeoConstructor(
    const RexFunctionOperator* rex_function,
    SQLTypeInfo& ti,
    const bool with_bounds) const {
#ifndef ENABLE_GEOS
  throw QueryNotSupported(rex_function->getName() +
                          " geo constructor requires enabled GEOS support");
#endif
  Geospatial::GeoBase::GeoOp op = Geospatial::GeoBase::GeoOp::kINTERSECTION;
  if (rex_function->getName() == "ST_Difference"sv) {
    op = Geospatial::GeoBase::GeoOp::kDIFFERENCE;
  } else if (rex_function->getName() == "ST_Union"sv) {
    op = Geospatial::GeoBase::GeoOp::kUNION;
  } else if (rex_function->getName() == "ST_Buffer"sv) {
    op = Geospatial::GeoBase::GeoOp::kBUFFER;
  } else if (rex_function->getName() == "ST_ConcaveHull"sv) {
    op = Geospatial::GeoBase::GeoOp::kCONCAVEHULL;
  }

  Analyzer::ExpressionPtrVector geoargs0{};
  Analyzer::ExpressionPtrVector geoargs1{};
  SQLTypeInfo arg0_ti;
  SQLTypeInfo arg1_ti;
  if (func_resolve(rex_function->getName(),
                   "ST_Intersection"sv,
                   "ST_Difference"sv,
                   "ST_Union"sv,
                   "ST_Buffer"sv,
                   "ST_ConcaveHull"sv)) {
    // First arg: geometry
    geoargs0 = translateGeoFunctionArg(rex_function->getOperand(0),
                                       arg0_ti,
                                       false,
                                       true,
                                       true,
                                       false,
                                       false,
                                       /* allow_gdal_transforms = */ true);
  }
  if (func_resolve(rex_function->getName(),
                   "ST_Intersection"sv,
                   "ST_Difference"sv,
                   "ST_Union"sv)) {
    // Second arg: geometry
    geoargs1 = translateGeoFunctionArg(rex_function->getOperand(1),
                                       arg1_ti,
                                       false,
                                       true,
                                       true,
                                       false,
                                       false,
                                       /* allow_gdal_transforms = */ true);
    if (arg0_ti.get_output_srid() != arg1_ti.get_output_srid()) {
      throw QueryNotSupported(rex_function->getName() +
                              " geo constructor requires arguments with matching srids");
    }
  } else if (func_resolve(rex_function->getName(), "ST_Buffer"sv, "ST_ConcaveHull"sv)) {
    // Second arg: double scalar
    auto param_expr = translateScalarRex(rex_function->getOperand(1));
    arg1_ti = SQLTypeInfo(kDOUBLE, false);
    if (param_expr->get_type_info().get_type() != kDOUBLE) {
      param_expr = param_expr->add_cast(arg1_ti);
    }
    geoargs1 = {param_expr};
  }

  // Record the optional transform request that can be sent by an ecompassing TRANSFORM
  auto srid = ti.get_output_srid();
  // Build the typeinfo of the constructed geometry
  SQLTypeInfo arg_ti = arg0_ti;
  arg_ti.set_type(kMULTIPOLYGON);
  arg_ti.set_subtype(kGEOMETRY);
  arg_ti.set_compression(kENCODING_NONE);  // Constructed geometries are not compressed
  arg_ti.set_comp_param(0);
  arg_ti.set_input_srid(arg0_ti.get_output_srid());
  if (srid > 0) {
    if (arg_ti.get_input_srid() > 0) {
      // Constructed geometry to be transformed to srid given by encompassing transform
      arg_ti.set_output_srid(srid);
    } else {
      throw QueryNotSupported("Transform of geo constructor " + rex_function->getName() +
                              " requires its argument(s) to have a valid srid");
    }
  } else {
    arg_ti.set_output_srid(arg_ti.get_input_srid());  // No encompassing transform
  }
  // If there was an output transform, it's now embedded into arg_ti and the geo operator.
  // Now de-register the transform from the return typeinfo:
  ti = arg_ti;
  ti.set_input_srid(ti.get_output_srid());
  return makeExpr<Analyzer::GeoBinOper>(op, arg_ti, arg0_ti, arg1_ti, geoargs0, geoargs1);
}

std::shared_ptr<Analyzer::Expr> RelAlgTranslator::translateUnaryGeoPredicate(
    const RexFunctionOperator* rex_function,
    SQLTypeInfo& ti,
    const bool with_bounds) const {
#ifndef ENABLE_GEOS
  throw QueryNotSupported(rex_function->getName() +
                          " geo predicate requires enabled GEOS support");
#endif
  SQLTypeInfo arg_ti;
  auto geoargs =
      translateGeoFunctionArg(rex_function->getOperand(0), arg_ti, false, true, true);
  ti = SQLTypeInfo(kBOOLEAN, false);
  auto op = (rex_function->getName() == "ST_IsEmpty"sv)
                ? Geospatial::GeoBase::GeoOp::kISEMPTY
                : Geospatial::GeoBase::GeoOp::kISVALID;
  return makeExpr<Analyzer::GeoUOper>(op, ti, arg_ti, geoargs);
}

std::shared_ptr<Analyzer::Expr> RelAlgTranslator::translateBinaryGeoPredicate(
    const RexFunctionOperator* rex_function,
    SQLTypeInfo& ti,
    const bool with_bounds) const {
  if (rex_function->getName() != "ST_Equals"sv) {
    throw QueryNotSupported(rex_function->getName() + " geo predicate is not supported");
  }
#ifndef ENABLE_GEOS
  throw QueryNotSupported(rex_function->getName() +
                          " geo predicate requires enabled GEOS support");
#endif
  SQLTypeInfo arg0_ti;
  auto geoargs0 =
      translateGeoFunctionArg(rex_function->getOperand(0), arg0_ti, false, true, true);
  SQLTypeInfo arg1_ti;
  auto geoargs1 =
      translateGeoFunctionArg(rex_function->getOperand(1), arg1_ti, false, true, true);
  ti = SQLTypeInfo(kBOOLEAN, false);
  auto op = Geospatial::GeoBase::GeoOp::kEQUALS;
  return makeExpr<Analyzer::GeoBinOper>(op, ti, arg0_ti, arg1_ti, geoargs0, geoargs1);
}

std::shared_ptr<Analyzer::Expr> RelAlgTranslator::translateUnaryGeoConstructor(
    const RexFunctionOperator* rex_function,
    SQLTypeInfo& ti,
    const bool with_bounds) const {
#ifndef ENABLE_GEOS
  throw QueryNotSupported(rex_function->getName() +
                          " geo constructor requires enabled GEOS support");
#endif
  Geospatial::GeoBase::GeoOp op = Geospatial::GeoBase::GeoOp::kCONVEXHULL;

  Analyzer::ExpressionPtrVector geoargs0{};
  SQLTypeInfo arg0_ti;
  if (func_resolve(rex_function->getName(), "ST_ConvexHull"sv)) {
    // First arg: geometry
    geoargs0 = translateGeoFunctionArg(rex_function->getOperand(0),
                                       arg0_ti,
                                       false,
                                       true,
                                       true,
                                       false,
                                       false,
                                       /* allow_gdal_transforms = */ true);
  }

  // Record the optional transform request that can be sent by an ecompassing TRANSFORM
  auto srid = ti.get_output_srid();
  // Build the typeinfo of the constructed geometry
  SQLTypeInfo arg_ti = arg0_ti;
  arg_ti.set_type(kMULTIPOLYGON);
  arg_ti.set_subtype(kGEOMETRY);
  arg_ti.set_compression(kENCODING_NONE);  // Constructed geometries are not compressed
  arg_ti.set_comp_param(0);
  arg_ti.set_input_srid(arg0_ti.get_output_srid());
  if (srid > 0) {
    if (arg_ti.get_input_srid() > 0) {
      // Constructed geometry to be transformed to srid given by encompassing transform
      arg_ti.set_output_srid(srid);
    } else {
      throw QueryNotSupported("Transform of geo constructor " + rex_function->getName() +
                              " requires its argument(s) to have a valid srid");
    }
  } else {
    arg_ti.set_output_srid(arg_ti.get_input_srid());  // No encompassing transform
  }
  // If there was an output transform, it's now embedded into arg_ti and the geo operator.
  // Now de-register the transform from the return typeinfo:
  ti = arg_ti;
  ti.set_input_srid(ti.get_output_srid());
  return makeExpr<Analyzer::GeoUOper>(op, arg_ti, arg0_ti, geoargs0);
}

std::shared_ptr<Analyzer::Expr> RelAlgTranslator::translateUnaryGeoFunction(
    const RexFunctionOperator* rex_function) const {
  CHECK_EQ(size_t(1), rex_function->size());

  std::string specialized_geofunc{rex_function->getName()};

  // Geo function calls which do not need the coords col but do need cols associated
  // with physical coords (e.g. ring_sizes / poly_rings)
  if (rex_function->getName() == "ST_NRings"sv) {
    SQLTypeInfo arg_ti;
    auto geoargs = translateGeoFunctionArg(rex_function->getOperand(0),
                                           arg_ti,
                                           /*with_bounds=*/false,
                                           /*expand_geo_col=*/true,
                                           /*is_projection=*/false,
                                           /*use_geo_expressions=*/true);
    if (!IS_GEO_POLY(arg_ti.get_type())) {
      throw QueryNotSupported(rex_function->getName() +
                              " expects a POLYGON or MULTIPOLYGON");
    }
    CHECK_EQ(geoargs.size(), size_t(1));
    arg_ti = rex_function->getType();  // TODO: remove
    return makeExpr<Analyzer::GeoOperator>(
        rex_function->getType(),
        rex_function->getName(),
        std::vector<std::shared_ptr<Analyzer::Expr>>{geoargs.front()});
  } else if (rex_function->getName() == "ST_NumGeometries"sv) {
    SQLTypeInfo arg_ti;
    auto geoargs = translateGeoFunctionArg(rex_function->getOperand(0),
                                           arg_ti,
                                           /*with_bounds=*/false,
                                           /*expand_geo_col=*/true,
                                           /*is_projection=*/false,
                                           /*use_geo_expressions=*/true);
    if (!IS_GEO(arg_ti.get_type())) {
      throw QueryNotSupported(rex_function->getName() + " expects a geo parameter");
    }
    CHECK_EQ(geoargs.size(), size_t(1));
    arg_ti = rex_function->getType();  // TODO: remove
    return makeExpr<Analyzer::GeoOperator>(
        rex_function->getType(),
        rex_function->getName(),
        std::vector<std::shared_ptr<Analyzer::Expr>>{geoargs.front()});
  } else if (rex_function->getName() == "ST_NPoints"sv) {
    SQLTypeInfo arg_ti;
    auto geoargs = translateGeoFunctionArg(rex_function->getOperand(0),
                                           arg_ti,
                                           /*with_bounds=*/false,
                                           /*expand_geo_col=*/true,
                                           /*is_projection=*/false,
                                           /*use_geo_expressions=*/true);
    CHECK_EQ(geoargs.size(), size_t(1));
    auto expr_ti = rex_function->getType();
    expr_ti.set_notnull(arg_ti.get_notnull());
    return makeExpr<Analyzer::GeoOperator>(
        expr_ti,
        rex_function->getName(),
        std::vector<std::shared_ptr<Analyzer::Expr>>{geoargs.front()});
  } else if (func_resolve(rex_function->getName(), "ST_Perimeter"sv, "ST_Area"sv)) {
    SQLTypeInfo arg_ti;
    int legacy_transform_srid = 0;  // discard
    auto geoargs = translateGeoFunctionArg(rex_function->getOperand(0),
                                           arg_ti,
                                           /*with_bounds=*/false,
                                           /*expand_geo_col=*/true,
                                           /*is_projection=*/false,
                                           /*use_geo_expressions=*/true);
    CHECK_EQ(geoargs.size(), size_t(1));
    if (arg_ti.get_input_srid() != arg_ti.get_output_srid() &&
        arg_ti.get_output_srid() > 0 &&
        std::dynamic_pointer_cast<Analyzer::ColumnVar>(geoargs.front())) {
      // legacy transform
      legacy_transform_srid = arg_ti.get_output_srid();
      // Reset the transform, transform will be given to the operator as an override
      arg_ti = geoargs.front()->get_type_info();
    }
    if (!IS_GEO_POLY(arg_ti.get_type())) {
      throw QueryNotSupported(rex_function->getName() +
                              " expects a POLYGON or MULTIPOLYGON");
    }
    return makeExpr<Analyzer::GeoOperator>(
        rex_function->getType(),
        rex_function->getName(),
        std::vector<std::shared_ptr<Analyzer::Expr>>{geoargs.front()},
        legacy_transform_srid > 0 ? std::make_optional<int>(legacy_transform_srid)
                                  : std::nullopt);
  }

  // Accessor for poly bounds for in-situ poly render queries
  if (func_resolve(rex_function->getName(), "HeavyDB_Geo_PolyBoundsPtr"sv)) {
    SQLTypeInfo arg_ti;
    // get geo column plus bounds only (not expanded)
    auto geoargs =
        translateGeoFunctionArg(rex_function->getOperand(0), arg_ti, true, false, false);
    // this function only works on polys
    if (!IS_GEO_POLY(arg_ti.get_type())) {
      throw QueryNotSupported(rex_function->getName() +
                              " expects a POLYGON or MULTIPOLYGON");
    }
    // only need the bounds argument (last), discard the rest
    geoargs.erase(geoargs.begin(), geoargs.end() - 1);
    // done
    return makeExpr<Analyzer::FunctionOper>(
        rex_function->getType(), specialized_geofunc, geoargs);
  }

  // start to move geo expressions above the generic translation call, as geo expression
  // error handling can differ
  if (func_resolve(rex_function->getName(), "ST_X"sv, "ST_Y"sv)) {
    SQLTypeInfo arg_ti;
    auto new_geoargs = translateGeoFunctionArg(rex_function->getOperand(0),
                                               arg_ti,
                                               /*with_bounds=*/false,
                                               /*expand_geo_col=*/true,
                                               /*is_projection=*/true,
                                               /*use_geo_expressions=*/true);
    CHECK_EQ(new_geoargs.size(), size_t(1));
    CHECK(new_geoargs.front());
    const auto& arg_expr_ti = new_geoargs.front()->get_type_info();
    if (arg_expr_ti.get_type() != kPOINT) {
      throw QueryNotSupported(rex_function->getName() + " expects a POINT");
    }
    auto function_ti = rex_function->getType();
    if (std::dynamic_pointer_cast<Analyzer::GeoOperator>(new_geoargs.front())) {
      function_ti.set_notnull(false);
    }
    if (std::dynamic_pointer_cast<Analyzer::GeoConstant>(new_geoargs.front())) {
      // TODO(adb): fixup null handling
      function_ti.set_notnull(true);
    }
    return makeExpr<Analyzer::GeoOperator>(
        function_ti,
        rex_function->getName(),
        std::vector<std::shared_ptr<Analyzer::Expr>>{new_geoargs.front()});
  }

  // All functions below use geo col as reference and expand it as necessary
  SQLTypeInfo arg_ti;
  bool with_bounds = true;
  auto geoargs =
      translateGeoFunctionArg(rex_function->getOperand(0), arg_ti, with_bounds, false);

  if (rex_function->getName() == "ST_SRID"sv) {
    Datum output_srid;
    output_srid.intval = arg_ti.get_output_srid();
    return makeExpr<Analyzer::Constant>(kINT, false, output_srid);
  }

  if (func_resolve(
          rex_function->getName(), "ST_XMin"sv, "ST_YMin"sv, "ST_XMax"sv, "ST_YMax"sv)) {
    // If type has bounds - use them, otherwise look at coords
    if (arg_ti.has_bounds()) {
      // Only need the bounds argument, discard the rest
      geoargs.erase(geoargs.begin(), geoargs.end() - 1);

      // Supply srids too - transformed geo would have a transformed bounding box
      Datum input_srid;
      input_srid.intval = arg_ti.get_input_srid();
      geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_srid));
      Datum output_srid;
      output_srid.intval = arg_ti.get_output_srid();
      geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, output_srid));

      specialized_geofunc += "_Bounds"s;
      return makeExpr<Analyzer::FunctionOper>(
          rex_function->getType(), specialized_geofunc, geoargs);
    }
  }

  // Unless overriden, function is assumed to be interested in the first geoarg only,
  // which may be a geo object (e.g. geo column), or a coord array (e.g. geo literal)
  auto discard_after_arg = 1;

  if (rex_function->getName() == "ST_Length"sv) {
    if (arg_ti.get_type() != kLINESTRING && arg_ti.get_type() != kMULTILINESTRING) {
      throw QueryNotSupported(rex_function->getName() +
                              " expects LINESTRING or MULTILINESTRING");
    }
    if (arg_ti.get_type() == kMULTILINESTRING) {
      auto ti0 = geoargs[0]->get_type_info();
      if (ti0.get_type() == kARRAY && ti0.get_subtype() == kTINYINT) {
        // Received expanded geo: widen the reach to grab linestring size array as well
        discard_after_arg = 2;
      }
    }
    specialized_geofunc += suffix(arg_ti.get_type());
    if (arg_ti.get_subtype() == kGEOGRAPHY && arg_ti.get_output_srid() == 4326) {
      if (arg_ti.get_type() == kMULTILINESTRING) {
        throw QueryNotSupported(rex_function->getName() +
                                " Geodesic is not supported for MULTILINESTRING");
      }
      specialized_geofunc += "_Geodesic"s;
    }
  }

  geoargs.erase(geoargs.begin() + discard_after_arg, geoargs.end());

  // Add input compression mode and SRID args to enable on-the-fly
  // decompression/transforms
  Datum input_compression;
  input_compression.intval = Geospatial::get_compression_scheme(arg_ti);
  geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_compression));
  Datum input_srid;
  input_srid.intval = arg_ti.get_input_srid();
  geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_srid));

  // Add output SRID arg to enable on-the-fly transforms
  Datum output_srid;
  output_srid.intval = arg_ti.get_output_srid();
  geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, output_srid));

  return makeExpr<Analyzer::FunctionOper>(
      rex_function->getType(), specialized_geofunc, geoargs);
}


namespace {

// Extract all coordinate pairs from a WKT literal and return extent as
// {xmin, ymin, xmax, ymax}. WKT coordinate sequences are always x-y pairs,
// so a pairwise scan of every number in the literal is sufficient for a
// bounding box regardless of geometry type. Returns false if not even one
// full ordinate pair is found (a single pair is a valid degenerate extent,
// e.g. for POINT literals).
bool wkt_extent(const std::string& wkt, double* ext) {
  std::vector<double> nums;
  const char* p = wkt.c_str();
  char* end = nullptr;
  while (*p) {
    if ((*p >= '0' && *p <= '9') || *p == '-' || *p == '+' || *p == '.') {
      const double v = strtod(p, &end);
      if (end != p) {
        nums.push_back(v);
        p = end;
        continue;
      }
    }
    ++p;
  }
  if (nums.size() < 2) {
    return false;
  }
  ext[0] = ext[2] = nums[0];
  ext[1] = ext[3] = nums[1];
  for (size_t i = 0; i + 1 < nums.size(); i += 2) {
    ext[0] = std::min(ext[0], nums[i]);
    ext[2] = std::max(ext[2], nums[i]);
    ext[1] = std::min(ext[1], nums[i + 1]);
    ext[3] = std::max(ext[3], nums[i + 1]);
  }
  return true;
}

}  // namespace

namespace {

bool rex_literal_int64(const RexScalar* scalar, int64_t& value) {
  const auto literal = dynamic_cast<const RexLiteral*>(scalar);
  if (!literal) {
    return false;
  }
  switch (literal->getType()) {
    case kTINYINT:
    case kSMALLINT:
    case kINT:
    case kBIGINT:
      value = literal->getVal<int64_t>();
      return true;
    case kDECIMAL:
      if (literal->getScale() == 0) {
        value = literal->getVal<int64_t>();
        return true;
      }
      return false;
    default:
      return false;
  }
}

bool rex_literal_double(const RexScalar* scalar, double& value) {
  const auto literal = dynamic_cast<const RexLiteral*>(scalar);
  if (!literal) {
    return false;
  }
  if (literal->getType() == kDOUBLE || literal->getType() == kFLOAT) {
    value = literal->getVal<double>();
    return true;
  }
  if (literal->getType() == kDECIMAL) {
    const auto scale = literal->getScale();
    if (scale > 15) {
      return false;
    }
    double scale_factor{1.0};
    for (unsigned i = 0; i < scale; ++i) {
      scale_factor *= 10.0;
    }
    value = static_cast<double>(literal->getVal<int64_t>()) /
            static_cast<double>(scale_factor);
    return true;
  }
  int64_t int_value{0};
  if (rex_literal_int64(scalar, int_value)) {
    value = static_cast<double>(int_value);
    return true;
  }
  return false;
}

bool exact_literal_extent(const std::string& wkt_or_wkb_hex, double ext[4]) {
  SQLTypeInfo geo_ti;
  std::vector<double> coords;
  std::vector<double> bounds;
  std::vector<int> ring_sizes;
  std::vector<int> poly_rings;
  if (!Geospatial::GeoTypesFactory::getGeoColumns(wkt_or_wkb_hex,
                                                  geo_ti,
                                                  coords,
                                                  bounds,
                                                  ring_sizes,
                                                  poly_rings,
                                                  false) ||
      bounds.size() != size_t(4)) {
    return false;
  }
  ext[0] = bounds[0];
  ext[1] = bounds[1];
  ext[2] = bounds[2];
  ext[3] = bounds[3];
  return std::isfinite(ext[0]) && std::isfinite(ext[1]) && std::isfinite(ext[2]) &&
         std::isfinite(ext[3]) && ext[0] <= ext[2] && ext[1] <= ext[3];
}

}  // namespace

std::vector<GeoBBoxWindow> RelAlgTranslator::extractGeoBBoxWindows(
    const RexScalar* rex,
    std::vector<std::shared_ptr<Analyzer::Expr>>* prefilter_quals) const {
  std::vector<GeoBBoxWindow> windows;
  std::function<void(const RexScalar*)> collect = [&](const RexScalar* node) {
    if (!node) {
      return;
    }
    if (const auto rex_operator = dynamic_cast<const RexOperator*>(node)) {
      if (rex_operator->getOperator() == kAND) {
        for (size_t i = 0; i < rex_operator->size(); ++i) {
          collect(rex_operator->getOperand(i));
        }
      }
      if (!dynamic_cast<const RexFunctionOperator*>(node)) {
        return;
      }
    }
    const auto rex_function = dynamic_cast<const RexFunctionOperator*>(node);
    if (!rex_function || rex_function->size() < size_t(2) ||
        !func_resolve(rex_function->getName(),
                      "ST_Intersects"sv,
                      "ST_Contains"sv,
                      "ST_Within"sv,
                      "ST_Approx_Overlaps"sv,
                      "ST_DWithin"sv)) {
      return;
    }

    double expansion{0.0};
    if (rex_function->getName() == "ST_DWithin"sv) {
      if (rex_function->size() != size_t(3) ||
          !rex_literal_double(rex_function->getOperand(2), expansion) ||
          !std::isfinite(expansion) || expansion < 0.0) {
        return;
      }
      expansion = std::nextafter(expansion, std::numeric_limits<double>::infinity());
    }

    for (size_t col_op_idx = 0; col_op_idx < 2; ++col_op_idx) {
      const size_t lit_op_idx = 1 - col_op_idx;
      const auto col_rex =
          dynamic_cast<const RexInput*>(rex_function->getOperand(col_op_idx));
      const auto lit_rex = dynamic_cast<const RexFunctionOperator*>(
          rex_function->getOperand(lit_op_idx));
      if (!col_rex || !lit_rex ||
          !func_resolve(lit_rex->getName(),
                        "ST_GeomFromText"sv,
                        "ST_GeogFromText"sv,
                        "ST_GeomFromWKB"sv,
                        "ST_GeomFromGeoJSON"sv) ||
          lit_rex->size() < size_t(1)) {
        continue;
      }
      const auto scan_source = dynamic_cast<const RelScan*>(col_rex->getSourceNode());
      const auto wkt_lit = dynamic_cast<const RexLiteral*>(lit_rex->getOperand(0));
      if (!scan_source || !wkt_lit || wkt_lit->getType() != kTEXT) {
        continue;
      }
      const auto& catalog = scan_source->getCatalog();
      const int32_t table_id = scan_source->getTableDescriptor()->tableId;
      const auto cd = catalog.getMetadataForColumnBySpi(table_id,
                                                        col_rex->getIndex() + 1);
      if (!cd || !cd->columnType.is_geometry()) {
        continue;
      }
      const auto& col_ti = cd->columnType;
      if (col_ti.get_input_srid() != col_ti.get_output_srid()) {
        continue;
      }
      if (col_ti.get_subtype() == kGEOGRAPHY) {
        continue;
      }
      int64_t literal_srid{0};
      if (lit_rex->size() > size_t(1)) {
        if (!rex_literal_int64(lit_rex->getOperand(1), literal_srid)) {
          continue;
        }
      } else if (lit_rex->getName() == "ST_GeogFromText"sv) {
        literal_srid = 4326;
      }
      if (literal_srid != col_ti.get_output_srid()) {
        continue;
      }
      const auto it_rte = input_to_nest_level_.find(col_rex->getSourceNode());
      if (it_rte == input_to_nest_level_.end()) {
        continue;
      }
      double ext[4];
      if (!exact_literal_extent(wkt_lit->getVal<std::string>(), ext)) {
        continue;
      }
      if (literal_srid == 4326) {
        constexpr double longitude_quantum = 180.0 / 2147483647.0;
        constexpr double latitude_quantum = 90.0 / 2147483647.0;
        constexpr double quantization_safety_factor = 1.0 + 1e-6;
        ext[0] -= longitude_quantum * quantization_safety_factor;
        ext[2] += longitude_quantum * quantization_safety_factor;
        ext[1] -= latitude_quantum * quantization_safety_factor;
        ext[3] += latitude_quantum * quantization_safety_factor;
      }
      ext[0] -= expansion;
      ext[1] -= expansion;
      ext[2] += expansion;
      ext[3] += expansion;
      const bool is_point = col_ti.get_type() == kPOINT;
      const size_t stats_physical_input =
          is_point ? size_t(1) : static_cast<size_t>(col_ti.get_physical_cols());
      const auto stats_column_id = catalog.getColumnIdBySpi(
          table_id,
          SPIMAP_GEO_PHYSICAL_INPUT(col_rex->getIndex(), stats_physical_input));
      GeoBBoxWindow window{{catalog.getDatabaseId(), table_id, cd->columnId},
                           {catalog.getDatabaseId(), table_id, stats_column_id},
                           it_rte->second,
                           is_point ? GeoBBoxStatsKind::kPointCoords
                                    : GeoBBoxStatsKind::kBounds,
                           col_ti.get_compression() == kENCODING_GEOINT &&
                               col_ti.get_comp_param() == 32,
                           ext[0],
                           ext[1],
                           ext[2],
                           ext[3]};
      VLOG(1) << "Geo bbox pruning extracted window for table id: " << table_id
              << ", column id: " << cd->columnId
              << ", stats column id: " << stats_column_id << ", extent: [" << ext[0]
              << ", " << ext[1] << ", " << ext[2] << ", " << ext[3] << "]";
      windows.push_back(window);
      if (prefilter_quals && g_enable_geo_row_prefilter) {
        // Row-level bbox prefilter cascade: cheap scalar comparisons injected
        // as additional conjunctive quals. Geo predicate kernels (GeoBinOper /
        // ST_* FunctionOper) are deferred behind primary quals at codegen, so
        // the exact test only runs for rows passing these comparisons.
        // Correctness: the comparisons are a necessary condition for the
        // exact predicate — intersection/containment/within-distance imply
        // overlap with the literal's bbox (already padded for literal
        // compression and expanded for DWithin in ext[]). False positives
        // only cost the exact test they would have run anyway; false
        // negatives are impossible by construction.
        const auto rte_idx = it_rte->second;
        auto make_dbl_cmp = [&](const SQLOps op,
                                std::shared_ptr<Analyzer::Expr> lhs,
                                const double v) {
          Datum d;
          d.doubleval = v;
          auto c = makeExpr<Analyzer::Constant>(kDOUBLE, false, d);
          return makeExpr<Analyzer::BinOper>(kBOOLEAN, op, kONE, lhs, c);
        };
        if (is_point) {
          // POINT coords are a raw byte blob (compressed or not), so scalar
          // decode goes through ST_X/ST_Y GeoOperators — cheap per-row
          // coordinate decode vs the full predicate kernel. GeoOperator is
          // not a deferred expr class, so these run as primary quals.
          auto pt_var = makeExpr<Analyzer::GeoColumnVar>(
              col_ti,
              shared::ColumnKey{catalog.getDatabaseId(), table_id, cd->columnId},
              rte_idx,
              /*with_bounds=*/false);
          auto st_op = [&](const char* fname) {
            return makeExpr<Analyzer::GeoOperator>(
                SQLTypeInfo(kDOUBLE, false),
                fname,
                std::vector<std::shared_ptr<Analyzer::Expr>>{pt_var});
          };
          // A point inside the literal's bbox is necessary for any supported
          // predicate (intersects/contains/within/dwithin).
          prefilter_quals->push_back(make_dbl_cmp(kGE, st_op("ST_X"), ext[0]));
          prefilter_quals->push_back(make_dbl_cmp(kLE, st_op("ST_X"), ext[2]));
          prefilter_quals->push_back(make_dbl_cmp(kGE, st_op("ST_Y"), ext[1]));
          prefilter_quals->push_back(make_dbl_cmp(kLE, st_op("ST_Y"), ext[3]));
          VLOG(1) << "Geo row prefilter injected 4 ST_X/ST_Y range quals for table id: "
                  << table_id << ", column id: " << cd->columnId;
        } else {
          // Non-point geometries carry a DOUBLE[4] bounds physical column
          // ([xmin, ymin, xmax, ymax], 1-based array indexing).
          const auto bounds_cd =
              catalog.getMetadataForColumn(table_id, stats_column_id);
          if (bounds_cd && bounds_cd->columnType.get_type() == kARRAY &&
              bounds_cd->columnType.get_elem_type().get_type() == kDOUBLE) {
            const auto& bounds_ti = bounds_cd->columnType;
            auto make_bounds_at = [&](const int64_t one_based_idx) {
              auto bounds_var = makeExpr<Analyzer::ColumnVar>(
                  bounds_ti,
                  shared::ColumnKey{catalog.getDatabaseId(),
                                    table_id,
                                    bounds_cd->columnId},
                  rte_idx);
              Datum idx_datum;
              idx_datum.intval = one_based_idx;
              auto idx_const = makeExpr<Analyzer::Constant>(kINT, false, idx_datum);
              return makeExpr<Analyzer::BinOper>(bounds_ti.get_elem_type(),
                                                 false,
                                                 kARRAY_AT,
                                                 kONE,
                                                 bounds_var,
                                                 idx_const);
            };
            // Row bounds must overlap the literal bbox for the exact
            // predicate to hold: xmin <= lit_xmax, xmax >= lit_xmin,
            // ymin <= lit_ymax, ymax >= lit_ymin.
            prefilter_quals->push_back(make_dbl_cmp(kLE, make_bounds_at(1), ext[2]));
            prefilter_quals->push_back(make_dbl_cmp(kGE, make_bounds_at(3), ext[0]));
            prefilter_quals->push_back(make_dbl_cmp(kLE, make_bounds_at(2), ext[3]));
            prefilter_quals->push_back(make_dbl_cmp(kGE, make_bounds_at(4), ext[1]));
            VLOG(1) << "Geo row prefilter injected 4 bounds-overlap quals for table id: "
                    << table_id << ", bounds column id: " << bounds_cd->columnId;
          }
        }
      }
      break;
    }
  };
  collect(rex);
  return windows;
}

std::shared_ptr<Analyzer::Expr> RelAlgTranslator::injectFlatBBoxPrefilter(
    const RexFunctionOperator* rex_function,
    std::shared_ptr<Analyzer::Expr> predicate,
    const double expansion) const {
  try {
    for (size_t col_op_idx = 0; col_op_idx < 2 && predicate; ++col_op_idx) {
      const size_t lit_op_idx = 1 - col_op_idx;
      const auto col_rex =
          dynamic_cast<const RexInput*>(rex_function->getOperand(col_op_idx));
      const auto lit_rex = dynamic_cast<const RexFunctionOperator*>(
          rex_function->getOperand(lit_op_idx));
      if (!col_rex || !lit_rex ||
          !func_resolve(lit_rex->getName(),
                        "ST_GeomFromText"sv,
                        "ST_GeogFromText"sv,
                        "ST_GeomFromWKB"sv,
                        "ST_GeomFromGeoJSON"sv)) {
        continue;
      }
      const auto wkt_lit = dynamic_cast<const RexLiteral*>(lit_rex->getOperand(0));
      const auto scan_source = dynamic_cast<const RelScan*>(col_rex->getSourceNode());
      if (!wkt_lit || !scan_source || wkt_lit->getType() != kTEXT) {
        continue;
      }
      double ext[4];
      if (!wkt_extent(wkt_lit->getVal<std::string>(), ext)) {
        continue;
      }
      ext[0] -= expansion;
      ext[1] -= expansion;
      ext[2] += expansion;
      ext[3] += expansion;
      const auto& catalog = scan_source->getCatalog();
      const int32_t table_id = scan_source->getTableDescriptor()->tableId;
      const int32_t db_id = catalog.getDatabaseId();
      const auto it_rte = input_to_nest_level_.find(col_rex->getSourceNode());
      if (it_rte == input_to_nest_level_.end()) {
        continue;
      }
      const int rte_idx = it_rte->second;
      const char* names[4] = {"bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax"};
      const ColumnDescriptor* cds[4] = {nullptr, nullptr, nullptr, nullptr};
      bool all_found = true;
      for (int k = 0; k < 4; ++k) {
        cds[k] = catalog.getMetadataForColumn(table_id, names[k]);
        if (!cds[k] || (cds[k]->columnType.get_type() != kDOUBLE &&
                        cds[k]->columnType.get_type() != kFLOAT)) {
          all_found = false;
          break;
        }
      }
      if (!all_found) {
        continue;
      }
      const int col_idx[4] = {0, 2, 1, 3};
      const double vals[4] = {ext[2], ext[0], ext[3], ext[1]};
      const SQLOps ops[4] = {kLE, kGE, kLE, kGE};
      std::shared_ptr<Analyzer::Expr> conjunct;
      for (int k = 0; k < 4; ++k) {
        const auto cd = cds[col_idx[k]];
        Datum d;
        d.doubleval = vals[k];
        auto lhs = std::make_shared<Analyzer::ColumnVar>(
            cd->columnType, shared::ColumnKey{db_id, table_id, cd->columnId}, rte_idx);
        auto rhs = makeExpr<Analyzer::Constant>(kDOUBLE, false, d);
        auto cmp = makeExpr<Analyzer::BinOper>(kBOOLEAN, ops[k], kONE, lhs, rhs);
        conjunct = conjunct ? makeExpr<Analyzer::BinOper>(kBOOLEAN, kAND, kONE, conjunct, cmp)
                            : cmp;
      }
      return makeExpr<Analyzer::BinOper>(kBOOLEAN, kAND, kONE, conjunct, predicate);
    }
  } catch (...) {
  }
  return predicate;
}

std::shared_ptr<Analyzer::Expr> RelAlgTranslator::translateBinaryGeoFunction(
    const RexFunctionOperator* rex_function) const {
  auto function_name = rex_function->getName();
  auto return_type = rex_function->getType();

  if (function_name == "ST_IntersectsBox"sv) {
    // Bounding box intersection is the only implementation supported for now, only
    // translate bounds
    CHECK_EQ(size_t(2), rex_function->size());
    auto extract_geo_bounds_from_input =
        [this, &rex_function](const size_t index) -> std::shared_ptr<Analyzer::Expr> {
      const auto rex_input =
          dynamic_cast<const RexInput*>(rex_function->getOperand(index));
      if (rex_input) {
        SQLTypeInfo ti;
        const auto exprs = translateGeoColumn(rex_input, ti, true, false);
        CHECK_GT(exprs.size(), size_t(0));
        if (ti.get_type() == kPOINT) {
          throw std::runtime_error(
              "ST_IntersectsBox is not supported for point arguments.");
        } else {
          return exprs.back();
        }
      } else {
        throw std::runtime_error(
            "Only inputs are supported as arguments to ST_IntersectsBox for now.");
      }
    };
    std::vector<std::shared_ptr<Analyzer::Expr>> geo_args;
    geo_args.push_back(extract_geo_bounds_from_input(0));
    geo_args.push_back(extract_geo_bounds_from_input(1));

    return makeExpr<Analyzer::FunctionOper>(return_type, function_name, geo_args);
  }

  if (function_name == "ST_Distance"sv || function_name == "ST_MaxDistance"sv) {
    CHECK_EQ(size_t(2), rex_function->size());
    std::vector<std::shared_ptr<Analyzer::Expr>> args;
    int legacy_transform_srid = 0;
    for (size_t i = 0; i < rex_function->size(); i++) {
      SQLTypeInfo arg0_ti;  // discard
      auto geoargs = translateGeoFunctionArg(rex_function->getOperand(i),
                                             arg0_ti,
                                             /*with_bounds=*/false,  // TODO
                                             /*expand_geo_col=*/false,
                                             /*is_projection = */ false,
                                             /*use_geo_expressions=*/true);
      if (arg0_ti.get_input_srid() != arg0_ti.get_output_srid() &&
          arg0_ti.get_output_srid() > 0 &&
          std::dynamic_pointer_cast<Analyzer::ColumnVar>(geoargs.front())) {
        // legacy transform
        CHECK(legacy_transform_srid == 0 ||
              legacy_transform_srid == arg0_ti.get_output_srid());
        legacy_transform_srid = arg0_ti.get_output_srid();
      }
      args.insert(args.end(), geoargs.begin(), geoargs.end());
    }
    return makeExpr<Analyzer::GeoOperator>(
        SQLTypeInfo(kDOUBLE, /*not_null=*/false),
        function_name,
        args,
        legacy_transform_srid > 0 ? std::make_optional<int>(legacy_transform_srid)
                                  : std::nullopt);
  }

  bool swap_args = false;
  bool with_bounds = false;
  bool negate_result = false;
  Analyzer::ExpressionPtr threshold_expr = nullptr;
  Analyzer::ExpressionPtr compare_expr = nullptr;
  if (function_name == "ST_DWithin"sv) {
    CHECK_EQ(size_t(3), rex_function->size());
    function_name = "ST_Distance";
    return_type = SQLTypeInfo(kDOUBLE, false);
    // Inject ST_DWithin's short-circuiting threshold into ST_MaxDistance
    threshold_expr = translateScalarRex(rex_function->getOperand(2));
  } else if (function_name == "ST_Equals"sv) {
    // Translate ST_Equals(g1,g2) to ST_Distance(g1,g2)<=0.0
    CHECK_EQ(size_t(2), rex_function->size());
    function_name = "ST_Distance";
    return_type = SQLTypeInfo(kDOUBLE, false);
    threshold_expr = nullptr;
    Datum d;
    d.doubleval = 0.0;
    compare_expr = makeExpr<Analyzer::Constant>(kDOUBLE, false, d);
  } else if (function_name == "ST_DFullyWithin"sv) {
    CHECK_EQ(size_t(3), rex_function->size());
    function_name = "ST_MaxDistance";
    return_type = SQLTypeInfo(kDOUBLE, false);
    // TODO: inject ST_DFullyWithin's short-circuiting threshold into ST_MaxDistance
    threshold_expr = nullptr;
  } else if (function_name == "ST_Distance"sv) {
    // TODO: pick up an outside short-circuiting threshold and inject into ST_Distance
    threshold_expr = nullptr;
  } else if (function_name == "ST_MaxDistance"sv) {
    // TODO: pick up an outside short-circuiting threshold and inject into
    // ST_MaxDistance
    threshold_expr = nullptr;
  } else {
    CHECK_EQ(size_t(2), rex_function->size());
  }
  if (function_name == "ST_Within"sv) {
    function_name = "ST_Contains";
    swap_args = true;
  } else if (function_name == "ST_Disjoint"sv) {
    function_name = "ST_Intersects";
    negate_result = true;
  }
  if (func_resolve(
          function_name, "ST_Contains"sv, "ST_Intersects"sv, "ST_Approx_Overlaps"sv)) {
    with_bounds = true;
  }

  std::vector<std::shared_ptr<Analyzer::Expr>> geoargs;
  SQLTypeInfo arg0_ti;
  SQLTypeInfo arg1_ti;

  // Proactively try to compress the first arg of ST_Intersects to preempt arg swap
  bool try_to_compress_arg0 = g_enable_geo_ops_on_uncompressed_coords &&
                              func_resolve(function_name, "ST_Intersects"sv);

  auto geoargs0 = translateGeoFunctionArg(rex_function->getOperand(swap_args ? 1 : 0),
                                          arg0_ti,
                                          with_bounds,
                                          false,
                                          false,
                                          false,
                                          try_to_compress_arg0);
  geoargs.insert(geoargs.end(), geoargs0.begin(), geoargs0.end());

  // If first arg is compressed, try to compress the second one to be able to
  // switch to faster implementations working directly on uncompressed coords
  bool try_to_compress_arg1 =
      (g_enable_geo_ops_on_uncompressed_coords &&
       func_resolve(function_name, "ST_Contains"sv, "ST_Intersects"sv) &&
       arg0_ti.get_compression() == kENCODING_GEOINT &&
       arg0_ti.get_output_srid() == 4326);

  auto geoargs1 = translateGeoFunctionArg(rex_function->getOperand(swap_args ? 0 : 1),
                                          arg1_ti,
                                          with_bounds,
                                          false,
                                          false,
                                          false,
                                          try_to_compress_arg1);
  geoargs.insert(geoargs.end(), geoargs1.begin(), geoargs1.end());

  if (arg0_ti.get_subtype() != kNULLT && arg0_ti.get_subtype() != arg1_ti.get_subtype()) {
    throw QueryNotSupported(rex_function->getName() +
                            " accepts either two GEOGRAPHY or two GEOMETRY arguments");
  }
  // Check SRID match if at least one is set/valid
  if ((arg0_ti.get_output_srid() > 0 || arg1_ti.get_output_srid() > 0) &&
      arg0_ti.get_output_srid() != arg1_ti.get_output_srid()) {
    throw QueryNotSupported(rex_function->getName() + " cannot accept different SRIDs");
  }
  if (compare_expr) {
    // We could fold the check to false here if argument geo types are different, e.g.
    // POLYGON vs POINT. However, tiny POLYGON could be "spatially" equal to a POINT.
    if (arg0_ti.get_type() != kPOINT || arg1_ti.get_type() != kPOINT) {
      // ST_Equals is translated to a simple distance check for POINTs,
      // otherwise geometries are passed to GEOS's Equals
      return nullptr;
    }
    // Look at POINT compression modes.
    if (arg0_ti.get_compression() != arg1_ti.get_compression()) {
      if ((arg0_ti.get_compression() == kENCODING_GEOINT &&
           arg0_ti.get_comp_param() == 32 &&
           arg1_ti.get_compression() == kENCODING_NONE) ||
          (arg0_ti.get_compression() == kENCODING_NONE &&
           arg1_ti.get_compression() == kENCODING_GEOINT &&
           arg0_ti.get_comp_param() == 32)) {
        // Spatial equality comparison of a compressed point vs uncompressed point.
        // Introduce tolerance into distance calculation and comparison, translate
        // ST_Equals(g1,g2) to ST_Distance(g1,g2,thereshold=tolerance)<=tolerance
        Datum tolerance;
        // Tolerance representing 0.44" to cover shifts due to GEOINT(32) compression
        tolerance.doubleval = TOLERANCE_GEOINT32;
        threshold_expr = makeExpr<Analyzer::Constant>(kDOUBLE, false, tolerance);
        compare_expr = threshold_expr;
      } else {
        throw QueryNotSupported(
            rex_function->getName() +
            " unable to calculate compression tolerance for arguments");
      }
    }
  }
  if (arg0_ti.get_type() == kMULTILINESTRING || arg1_ti.get_type() == kMULTILINESTRING) {
    throw QueryNotSupported(rex_function->getName() +
                            " currently doesn't support this argument combination");
  }

  auto can_use_compressed_coords = [](const SQLTypeInfo& i0_ti,
                                      const Analyzer::ExpressionPtrVector& i0_operands,
                                      const SQLTypeInfo& i1_ti,
                                      const Analyzer::ExpressionPtrVector& i1_operands) {
    const bool i0_is_poly =
        i0_ti.get_type() == kPOLYGON || i0_ti.get_type() == kMULTIPOLYGON;
    const bool i1_is_point = i1_ti.get_type() == kPOINT;
    const bool i1_is_literal =
        i1_operands.size() == 1 && std::dynamic_pointer_cast<const Analyzer::Constant>(
                                       i1_operands.front()) != nullptr;
    return (i0_is_poly && !i1_is_literal && i1_is_point &&
            i0_ti.get_compression() == kENCODING_GEOINT &&
            i0_ti.get_input_srid() == i0_ti.get_output_srid() &&
            i0_ti.get_compression() == i1_ti.get_compression() &&
            i1_ti.get_input_srid() == i1_ti.get_output_srid());
  };
  if (g_enable_geo_ops_on_uncompressed_coords && function_name == "ST_Contains"sv) {
    if (can_use_compressed_coords(arg0_ti, geoargs0, arg1_ti, geoargs1)) {
      // Switch to Contains implementation working directly on uncompressed coords
      function_name = "ST_cContains";
    }
  }
  if (g_enable_geo_ops_on_uncompressed_coords && function_name == "ST_Intersects"sv) {
    if (can_use_compressed_coords(arg0_ti, geoargs0, arg1_ti, geoargs1)) {
      // Switch to Intersects implementation working directly on uncompressed coords
      function_name = "ST_cIntersects";
    } else if (can_use_compressed_coords(arg1_ti, geoargs1, arg0_ti, geoargs0)) {
      // Switch to Intersects implementation working on uncompressed coords, swapped args
      function_name = "ST_cIntersects";
      geoargs.clear();
      geoargs.insert(geoargs.end(), geoargs1.begin(), geoargs1.end());
      geoargs.insert(geoargs.end(), geoargs0.begin(), geoargs0.end());
      auto tmp_ti = arg0_ti;
      arg0_ti = arg1_ti;
      arg1_ti = tmp_ti;
    }
  }

  std::string specialized_geofunc{function_name + suffix(arg0_ti.get_type()) +
                                  suffix(arg1_ti.get_type())};

  if (arg0_ti.get_subtype() == kGEOGRAPHY && arg0_ti.get_output_srid() == 4326) {
    // Need to call geodesic runtime functions
    if (function_name == "ST_Distance"sv) {
      if ((arg0_ti.get_type() == kPOINT && arg1_ti.get_type() == kPOINT) ||
          (arg0_ti.get_type() == kLINESTRING && arg1_ti.get_type() == kPOINT) ||
          (arg0_ti.get_type() == kPOINT && arg1_ti.get_type() == kLINESTRING)) {
        // Geodesic distance between points
        specialized_geofunc += "_Geodesic"s;
      } else {
        throw QueryNotSupported(function_name +
                                " currently doesn't accept non-POINT geographies");
      }
    } else if (rex_function->getName() == "ST_Contains"sv) {
      // We currently don't have a geodesic implementation of ST_Contains,
      // allowing calls to a [less precise] cartesian implementation.
    } else {
      throw QueryNotSupported(function_name + " doesn't accept geographies");
    }
  } else if (function_name == "ST_Distance"sv && rex_function->size() == 3) {
    if (arg0_ti.get_type() == kPOINT && arg1_ti.get_type() == kPOINT) {
      // Cartesian distance between points used by ST_DWithin - switch to faster Squared
      specialized_geofunc += "_Squared"s;
    }
  }

  // Add first input's compression mode and SRID args to enable on-the-fly
  // decompression/transforms
  Datum input_compression0;
  input_compression0.intval = Geospatial::get_compression_scheme(arg0_ti);
  geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_compression0));
  Datum input_srid0;
  input_srid0.intval = arg0_ti.get_input_srid();
  geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_srid0));

  // Add second input's compression mode and SRID args to enable on-the-fly
  // decompression/transforms
  Datum input_compression1;
  input_compression1.intval = Geospatial::get_compression_scheme(arg1_ti);
  geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_compression1));
  Datum input_srid1;
  input_srid1.intval = arg1_ti.get_input_srid();
  geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_srid1));

  // Add output SRID arg to enable on-the-fly transforms
  Datum output_srid;
  output_srid.intval = arg0_ti.get_output_srid();
  geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, output_srid));

  // Some geo distance functions will be injected with a short-circuit threshold.
  // Threshold value would come from Geo comparison operations or from other outer
  // geo operations, e.g. ST_DWithin
  // At this point, only ST_Distance_LineString_LineString requires a threshold arg.
  // TODO: Other combinations that involve LINESTRING, POLYGON and MULTIPOLYGON args
  // TODO: Inject threshold into ST_MaxDistance
  if (function_name == "ST_Distance"sv && arg0_ti.get_subtype() != kGEOGRAPHY &&
      (arg0_ti.get_type() != kPOINT || arg1_ti.get_type() != kPOINT)) {
    if (threshold_expr) {
      if (threshold_expr->get_type_info().get_type() != kDOUBLE) {
        const auto& threshold_ti = SQLTypeInfo(kDOUBLE, false);
        threshold_expr = threshold_expr->add_cast(threshold_ti);
      }
      threshold_expr = fold_expr(threshold_expr.get());
    } else {
      Datum d;
      d.doubleval = 0.0;
      threshold_expr = makeExpr<Analyzer::Constant>(kDOUBLE, false, d);
    }
    geoargs.push_back(threshold_expr);
  }

  auto result =
      makeExpr<Analyzer::FunctionOper>(return_type, specialized_geofunc, geoargs);
  if (negate_result) {
    return makeExpr<Analyzer::UOper>(kBOOLEAN, kNOT, result);
  }
  if (compare_expr) {
    return makeExpr<Analyzer::BinOper>(kBOOLEAN, kLE, kONE, result, compare_expr);
  }
  return result;
}

std::shared_ptr<Analyzer::Expr> RelAlgTranslator::translateTernaryGeoFunction(
    const RexFunctionOperator* rex_function) const {
  CHECK_EQ(size_t(3), rex_function->size());

  auto distance_expr = translateScalarRex(rex_function->getOperand(2));
  const auto& distance_ti = SQLTypeInfo(kDOUBLE, false);
  if (distance_expr->get_type_info().get_type() != kDOUBLE) {
    distance_expr = distance_expr->add_cast(distance_ti);
  }

  auto function_name = rex_function->getName();
  if (function_name == "ST_DWithin"sv) {
    auto return_type = rex_function->getType();
    bool swap_args = false;
    bool with_bounds = true;
    SQLTypeInfo arg0_ti;
    SQLTypeInfo arg1_ti;

    auto geoargs0 =
        translateGeoFunctionArg(rex_function->getOperand(0), arg0_ti, with_bounds, false);
    auto geoargs1 =
        translateGeoFunctionArg(rex_function->getOperand(1), arg1_ti, with_bounds, false);
    if (arg0_ti.get_subtype() != arg1_ti.get_subtype()) {
      throw QueryNotSupported(rex_function->getName() +
                              " cannot accept mixed GEOMETRY/GEOGRAPHY arguments");
    }
    auto is_geodesic = false;
    if (arg0_ti.get_subtype() == kGEOGRAPHY) {
      if (arg0_ti.get_type() == kPOINT && arg1_ti.get_type() == kPOINT) {
        is_geodesic = true;
      } else {
        throw QueryNotSupported(
            rex_function->getName() +
            " in geodesic form can only accept POINT GEOGRAPHY arguments");
      }
    }
    // Check SRID match if at least one is set/valid
    if ((arg0_ti.get_output_srid() > 0 || arg1_ti.get_output_srid() > 0) &&
        arg0_ti.get_output_srid() != arg1_ti.get_output_srid()) {
      throw QueryNotSupported(rex_function->getName() + " cannot accept different SRIDs");
    }

    if ((arg1_ti.get_type() == kPOINT && arg0_ti.get_type() != kPOINT) ||
        (arg1_ti.get_type() == kLINESTRING && arg0_ti.get_type() == kPOLYGON) ||
        (arg1_ti.get_type() == kPOLYGON && arg0_ti.get_type() == kMULTIPOLYGON)) {
      // Swap arguments and use single implementation per arg pair
      swap_args = true;
    }

    // First input's compression mode and SRID args to enable on-the-fly
    // decompression/transforms
    Datum input_compression0;
    input_compression0.intval = Geospatial::get_compression_scheme(arg0_ti);
    Datum input_srid0;
    input_srid0.intval = arg0_ti.get_input_srid();

    // Second input's compression mode and SRID args to enable on-the-fly
    // decompression/transforms
    Datum input_compression1;
    input_compression1.intval = Geospatial::get_compression_scheme(arg1_ti);
    Datum input_srid1;
    input_srid1.intval = arg1_ti.get_input_srid();

    // Output SRID arg to enable on-the-fly transforms
    Datum output_srid;
    output_srid.intval = arg0_ti.get_output_srid();

    std::string specialized_geofunc{function_name};
    std::vector<std::shared_ptr<Analyzer::Expr>> geoargs;
    if (swap_args) {
      specialized_geofunc += suffix(arg1_ti.get_type()) + suffix(arg0_ti.get_type());
      geoargs.insert(geoargs.end(), geoargs1.begin(), geoargs1.end());
      geoargs.insert(geoargs.end(), geoargs0.begin(), geoargs0.end());
      geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_compression1));
      geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_srid1));
      geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_compression0));
      geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_srid0));
    } else {
      specialized_geofunc += suffix(arg0_ti.get_type()) + suffix(arg1_ti.get_type());
      if (is_geodesic) {
        specialized_geofunc += "_Geodesic"s;
      }
      geoargs.insert(geoargs.end(), geoargs0.begin(), geoargs0.end());
      geoargs.insert(geoargs.end(), geoargs1.begin(), geoargs1.end());
      geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_compression0));
      geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_srid0));
      geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_compression1));
      geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_srid1));
    }
    geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, output_srid));
    // Also add the within distance
    geoargs.push_back(distance_expr);

    auto result =
        makeExpr<Analyzer::FunctionOper>(return_type, specialized_geofunc, geoargs);
    return result;
  }

  // Otherwise translate function as binary geo to get distance,
  // with optional short-circuiting threshold held in the third operand
  const auto geo_distance = translateBinaryGeoFunction(rex_function);
  // and generate the comparison
  return makeExpr<Analyzer::BinOper>(kBOOLEAN, kLE, kONE, geo_distance, distance_expr);
}

std::shared_ptr<Analyzer::Expr> RelAlgTranslator::translateGeoComparison(
    const RexOperator* rex_operator) const {
  if (rex_operator->size() != size_t(2)) {
    return nullptr;
  }

  auto geo_distance_expr = translateScalarRex(rex_operator->getOperand(0));
  auto func_oper = dynamic_cast<Analyzer::GeoOperator*>(geo_distance_expr.get());
  if (func_oper && func_oper->getName() == "ST_Distance"sv) {
    const auto& distance_ti = SQLTypeInfo(kDOUBLE, false);
    auto distance_expr = translateScalarRex(rex_operator->getOperand(1));
    if (distance_expr->get_type_info().get_type() != kDOUBLE) {
      distance_expr = distance_expr->add_cast(distance_ti);
    }
    distance_expr = fold_expr(distance_expr.get());
    return makeExpr<Analyzer::BinOper>(
        kBOOLEAN, rex_operator->getOperator(), kONE, geo_distance_expr, distance_expr);
  }
  return nullptr;
}

std::shared_ptr<Analyzer::Expr> RelAlgTranslator::translateFunctionWithGeoArg(
    const RexFunctionOperator* rex_function) const {
  std::string specialized_geofunc{rex_function->getName()};
  if (func_resolve(rex_function->getName(),
                   "convert_meters_to_pixel_width"sv,
                   "convert_meters_to_pixel_height"sv)) {
    CHECK_EQ(rex_function->size(), 6u);
    SQLTypeInfo arg_ti;
    std::vector<std::shared_ptr<Analyzer::Expr>> args;
    args.push_back(translateScalarRex(rex_function->getOperand(0)));
    auto geoargs =
        translateGeoFunctionArg(rex_function->getOperand(1), arg_ti, false, false);
    // only works on points
    if (arg_ti.get_type() != kPOINT) {
      throw QueryNotSupported(rex_function->getName() +
                              " expects a point for the second argument");
    }

    args.insert(args.end(), geoargs.begin(), geoargs.begin() + 1);

    // Add compression information
    Datum input_compression;
    input_compression.intval = Geospatial::get_compression_scheme(arg_ti);
    args.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_compression));
    if (arg_ti.get_input_srid() != 4326) {
      throw QueryNotSupported(
          rex_function->getName() +
          " currently only supports points of with SRID WGS84/EPSG:4326");
    }
    Datum input_srid;
    input_srid.intval = arg_ti.get_input_srid();
    args.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_srid));
    Datum output_srid;
    // Forcing web-mercator projection for now
    // TODO(croot): check that the input-to-output conversion routines exist?
    output_srid.intval =
        arg_ti.get_output_srid() != 900913 ? 900913 : arg_ti.get_output_srid();
    args.push_back(makeExpr<Analyzer::Constant>(kINT, false, output_srid));

    args.push_back(translateScalarRex(rex_function->getOperand(2)));
    args.push_back(translateScalarRex(rex_function->getOperand(3)));
    args.push_back(translateScalarRex(rex_function->getOperand(4)));
    args.push_back(translateScalarRex(rex_function->getOperand(5)));
    return makeExpr<Analyzer::FunctionOper>(
        rex_function->getType(), specialized_geofunc, args);
  } else if (rex_function->getName() == "is_point_in_view"sv) {
    CHECK_EQ(rex_function->size(), 5u);
    SQLTypeInfo arg_ti;
    std::vector<std::shared_ptr<Analyzer::Expr>> args;
    auto geoargs =
        translateGeoFunctionArg(rex_function->getOperand(0), arg_ti, false, false);
    // only works on points
    if (arg_ti.get_type() != kPOINT) {
      throw QueryNotSupported(rex_function->getName() +
                              " expects a point for the second argument");
    }

    args.insert(args.end(), geoargs.begin(), geoargs.begin() + 1);

    // Add compression information
    Datum input_compression;
    input_compression.intval = Geospatial::get_compression_scheme(arg_ti);
    args.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_compression));
    if (arg_ti.get_input_srid() != 4326) {
      throw QueryNotSupported(
          rex_function->getName() +
          " currently only supports points of with SRID WGS84/EPSG:4326");
    }
    args.push_back(translateScalarRex(rex_function->getOperand(1)));
    args.push_back(translateScalarRex(rex_function->getOperand(2)));
    args.push_back(translateScalarRex(rex_function->getOperand(3)));
    args.push_back(translateScalarRex(rex_function->getOperand(4)));
    return makeExpr<Analyzer::FunctionOper>(
        rex_function->getType(), specialized_geofunc, args);
  } else if (rex_function->getName() == "is_point_size_in_view"sv) {
    CHECK_EQ(rex_function->size(), 6u);
    SQLTypeInfo arg_ti;
    std::vector<std::shared_ptr<Analyzer::Expr>> args;
    auto geoargs =
        translateGeoFunctionArg(rex_function->getOperand(0), arg_ti, false, false);
    // only works on points
    if (arg_ti.get_type() != kPOINT) {
      throw QueryNotSupported(rex_function->getName() +
                              " expects a point for the second argument");
    }

    args.insert(args.end(), geoargs.begin(), geoargs.begin() + 1);

    // Add compression information
    Datum input_compression;
    input_compression.intval = Geospatial::get_compression_scheme(arg_ti);
    args.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_compression));
    if (arg_ti.get_input_srid() != 4326) {
      throw QueryNotSupported(
          rex_function->getName() +
          " currently only supports points of with SRID WGS84/EPSG:4326");
    }
    args.push_back(translateScalarRex(rex_function->getOperand(1)));
    args.push_back(translateScalarRex(rex_function->getOperand(2)));
    args.push_back(translateScalarRex(rex_function->getOperand(3)));
    args.push_back(translateScalarRex(rex_function->getOperand(4)));
    args.push_back(translateScalarRex(rex_function->getOperand(5)));
    return makeExpr<Analyzer::FunctionOper>(
        rex_function->getType(), specialized_geofunc, args);
  }
  CHECK(false);
  return nullptr;
}

std::shared_ptr<Analyzer::Expr> RelAlgTranslator::translateGeoBoundingBoxIntersectOper(
    const RexOperator* rex_operator) const {
  CHECK_EQ(rex_operator->size(), 2u);

  auto translate_input =
      [&](const RexScalar* operand) -> std::shared_ptr<Analyzer::Expr> {
    const auto input = dynamic_cast<const RexInput*>(operand);
    CHECK(input);

    SQLTypeInfo ti;
    const auto exprs = translateGeoColumn(input, ti, true, false);
    CHECK_GT(exprs.size(), 0u);
    if (ti.get_type() == kPOINT) {
      return exprs.front();
    } else {
      return exprs.back();
    }
  };

  SQLQualifier sql_qual{kONE};
  SQLOps sql_op{kBBOX_INTERSECT};
  return makeExpr<Analyzer::BinOper>(SQLTypeInfo(kBOOLEAN, false),
                                     false,
                                     sql_op,
                                     sql_qual,
                                     translate_input(rex_operator->getOperand(1)),
                                     translate_input(rex_operator->getOperand(0)));
}
