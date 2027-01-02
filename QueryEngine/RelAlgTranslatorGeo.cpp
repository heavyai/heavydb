/*
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <memory>
#include <vector>

#include "Geospatial/Compression.h"
#include "Geospatial/H3Shim.h"
#include "Geospatial/Types.h"
#include "QueryEngine/ExpressionRewrite.h"
#include "QueryEngine/GeoOperators/Transform.h"
#include "QueryEngine/RelAlgTranslator.h"
#include "QueryEngine/S2Covering.h"

extern bool g_enable_geo_ops_on_uncompressed_coords;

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

// Returns true if `rex` is an EMPTY geometry literal operand, e.g.
// ST_GeomFromText('POINT EMPTY') or ST_SetSRID(ST_GeomFromText('POINT EMPTY'),0).
// EMPTY literals have no physical-column representation — getGeoColumns throws
// on them — but PostGIS/OGC fix their predicate semantics independent of the
// other operand (intersects/contains/within/equals FALSE, disjoint TRUE,
// distances NULL), so callers fold them to constants at plan time instead of
// leaking an unrepresentable value into codegen.
bool is_empty_geo_literal(const RexScalar* rex) {
  bool from_text = false;
  const RexLiteral* lit = dynamic_cast<const RexLiteral*>(rex);
  if (!lit) {
    const auto fn = dynamic_cast<const RexFunctionOperator*>(rex);
    if (!fn) {
      return false;
    }
    if (func_resolve(fn->getName(), "ST_SetSRID"sv, "ST_Transform"sv) &&
        fn->size() >= size_t(1)) {
      return is_empty_geo_literal(fn->getOperand(0));
    }
    from_text = is_wkt_geo_ctor(fn->getName());
    const bool from_wkb =
        func_resolve(fn->getName(), "ST_GeomFromWKB"sv, "ST_GeomFromEWKB"sv);
    if ((!from_text && !from_wkb) || fn->size() < size_t(1)) {
      return false;
    }
    lit = dynamic_cast<const RexLiteral*>(fn->getOperand(0));
  }
  if (!lit || lit->getType() != kTEXT) {
    return false;
  }
  const std::string wkt = lit->getVal<std::string>();
  if (from_text || dynamic_cast<const RexLiteral*>(rex)) {
    // Fast reject for the common case: EMPTY carries a case-insensitive
    // "EMPTY" body marker. (WKB hex can't contain it, so FromWKB skips this.)
    size_t end = wkt.size();
    while (end > 0 && (wkt[end - 1] == ' ' || wkt[end - 1] == '\t')) {
      --end;
    }
    if (end < size_t(5)) {
      return false;
    }
    for (size_t k = 0; k < 5; ++k) {
      if ((wkt[end - 5 + k] | 0x20) != "empty"[k]) {
        return false;
      }
    }
  }
  try {
    return Geospatial::GeoTypesFactory::createGeoType(
               wkt, /*validate_with_geos_if_available=*/false)
        ->isEmpty();
  } catch (const std::exception&) {
    // Unparseable literal — not empty; the normal path reports the error.
    return false;
  }
}

// Unwrap a geo literal operand to its WKT text. Handles the shapes a literal
// takes at predicate sites: bare TEXT literal, ST_GeomFromText/ST_GeogFromText
// wrapper, or either under ST_SetSRID. ST_Transform is deliberately excluded —
// its stored WKT no longer matches the translated coordinates — as are the
// WKB/GeoJSON wrappers (not WKT). Anything else (columns, computed exprs)
// yields nullopt.
std::optional<std::string> extract_geo_literal_wkt(const RexScalar* rex) {
  const RexLiteral* lit = dynamic_cast<const RexLiteral*>(rex);
  if (!lit) {
    const auto fn = dynamic_cast<const RexFunctionOperator*>(rex);
    if (!fn || fn->size() < size_t(1)) {
      return std::nullopt;
    }
    if (fn->getName() == "ST_SetSRID"sv) {
      return extract_geo_literal_wkt(fn->getOperand(0));
    }
    if (!is_wkt_geo_ctor(fn->getName())) {
      return std::nullopt;
    }
    lit = dynamic_cast<const RexLiteral*>(fn->getOperand(0));
  }
  if (!lit || lit->getType() != kTEXT) {
    return std::nullopt;
  }
  return lit->getVal<std::string>();
}

// String-level WKT single->multi rewrap for ST_Multi literal folding.
// POINT(x y)->MULTIPOINT(x y) (flat member form OGR accepts);
// LINESTRING(...)->MULTILINESTRING((...)); POLYGON->MULTIPOLYGON likewise.
// Already-multi inputs pass through (PostGIS ST_Multi is idempotent).
std::string wrap_wkt_to_multi(const std::string& wkt) {
  const auto open = wkt.find('(');
  const std::string head =
      open == std::string::npos ? wkt : wkt.substr(0, open);
  const std::string body = open == std::string::npos ? "" : wkt.substr(open);
  // EMPTY forms: "POINT EMPTY" -> "MULTIPOINT EMPTY"
  if (open == std::string::npos) {
    const auto pos = wkt.find("EMPTY");
    if (pos != std::string::npos) {
      const auto type = wkt.substr(0, pos);
      if (type.find("MULTI") != std::string::npos ||
          type.find("GEOMETRYCOLLECTION") != std::string::npos) {
        return wkt;
      }
      if (type.find("POINT") != std::string::npos) {
        return "MULTIPOINT EMPTY";
      }
      if (type.find("LINESTRING") != std::string::npos) {
        return "MULTILINESTRING EMPTY";
      }
      if (type.find("POLYGON") != std::string::npos) {
        return "MULTIPOLYGON EMPTY";
      }
    }
    throw QueryNotSupported("ST_Multi: unsupported literal '" + wkt + "'");
  }
  if (head.find("MULTI") != std::string::npos ||
      head.find("GEOMETRYCOLLECTION") != std::string::npos) {
    return wkt;
  }
  if (head.find("POINT") != std::string::npos) {
    return "MULTIPOINT" + body;
  }
  if (head.find("LINESTRING") != std::string::npos) {
    return "MULTILINESTRING(" + body + ")";
  }
  if (head.find("POLYGON") != std::string::npos) {
    return "MULTIPOLYGON(" + body + ")";
  }
  throw QueryNotSupported("ST_Multi: unsupported literal '" + wkt + "'");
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
                                        "ST_Collect"sv,
                                        "ST_SymDifference"sv,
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
    } else if (is_wkt_geo_ctor(rex_function->getName()) ||
               func_resolve(rex_function->getName(),
                            "ST_GeomFromWKB"sv,
                            "ST_GeomFromGeoJSON"sv)) {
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
        // Geography is geodetic by definition (PostGIS semantics): an omitted
        // SRID means 4326, not planar. Without this, the geodesic dispatch
        // (which keys on output_srid == 4326) silently falls through to
        // planar-degree math for default-SRID literals while the identical
        // query with an explicit 4326 goes geodesic — a silent unit flip.
        if (srid == 0 && is_wkt_geog_ctor(rex_function->getName())) {
          srid = 4326;
        }
        arg_ti.set_input_srid(srid);  // Input SRID
        // leave the output srid unset in case a transform was above us

        if (is_wkt_geog_ctor(rex_function->getName())) {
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
      // Geography is geodetic by definition (PostGIS semantics): omitted SRID
      // means 4326, not planar — same silent-unit-flip fix as the expressions path.
      if (srid == 0 && is_wkt_geog_ctor(rex_function->getName())) {
        srid = 4326;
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
      arg_ti.set_subtype(is_wkt_geog_ctor(rex_function->getName()) ? kGEOGRAPHY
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
    } else if (rex_function->getName() == "ST_Force2D"sv) {
      // heavydb geometry storage is 2D-only, so Force2D is an identity
      // passthrough: translate the operand exactly as if bare.
      CHECK_EQ(size_t(1), rex_function->size());
      const auto rex_scalar0 =
          dynamic_cast<const RexScalar*>(rex_function->getOperand(0));
      if (!rex_scalar0) {
        throw QueryNotSupported(rex_function->getName() +
                                ": expects scalar as first argument");
      }
      return translateGeoFunctionArg(rex_scalar0,
                                     arg_ti,
                                     with_bounds,
                                     expand_geo_col,
                                     is_projection,
                                     use_geo_expressions,
                                     try_to_compress);
    } else if (rex_function->getName() == "ST_Multi"sv) {
      // Literal-fold only for now: physical layouts differ between the
      // single and multi types (e.g. POINT has 1 phys col, MULTIPOINT 2),
      // so column-level multi-ification needs real materialization.
      CHECK_EQ(size_t(1), rex_function->size());
      const auto wkt = extract_geo_literal_wkt(rex_function->getOperand(0));
      if (!wkt) {
        throw QueryNotSupported(
            "ST_Multi on non-literal geometry args is not yet supported");
      }
      const auto inner_fn =
          dynamic_cast<const RexFunctionOperator*>(rex_function->getOperand(0));
      if (inner_fn && is_wkt_geog_ctor(inner_fn->getName())) {
        throw QueryNotSupported(
            "ST_Multi over a geography literal is not yet supported");
      }
      int32_t srid = 0;
      if (inner_fn && inner_fn->size() == size_t(2)) {
        const auto srid_lit =
            dynamic_cast<const RexLiteral*>(inner_fn->getOperand(1));
        if (srid_lit) {
          const auto e = translateLiteral(srid_lit);
          auto ce = std::dynamic_pointer_cast<Analyzer::Constant>(e);
          if (ce && e->get_type_info().get_type() == kINT) {
            srid = ce->get_constval().intval;
          }
        }
      }
      const auto multi_wkt = wrap_wkt_to_multi(*wkt);
      arg_ti.set_input_srid(srid);
      arg_ti.set_output_srid(srid);
      RexLiteral rex_literal{multi_wkt, kTEXT, kNULLT, 0, 0, 0, 0};
      return translateGeoLiteral(&rex_literal, arg_ti, with_bounds);
    } else if (func_resolve(rex_function->getName(), "ST_Point"sv, "ST_MakePoint"sv)) {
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
            std::string("ST_Point"),  // MakePoint aliases the same codegen name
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
    } else if (rex_function->getName() == "ST_MakeEnvelope"sv) {
      // ST_MakeEnvelope(xmin, ymin, xmax, ymax [, srid]) -> POLYGON
      CHECK(rex_function->size() == size_t(4) || rex_function->size() == size_t(5));
      arg_ti.set_type(kPOLYGON);
      arg_ti.set_subtype(kGEOMETRY);
      arg_ti.set_compression(kENCODING_NONE);

      int32_t srid = 0;
      if (rex_function->size() == 5) {
        const auto rex_literal =
            dynamic_cast<const RexLiteral*>(rex_function->getOperand(4));
        if (!rex_literal) {
          throw QueryNotSupported(rex_function->getName() +
                                  ": fifth argument is expected to be a literal");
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
        if (srid < 0) {
          throw QueryNotSupported(rex_function->getName() + ": negative SRID " +
                                  std::to_string(srid));
        }
      }
      arg_ti.set_input_srid(srid);
      arg_ti.set_output_srid(srid);

      // Fold the four bounds to constants when possible (geo-literal path).
      // Runtime bounds (post-aggregate doubles from an ST_Extent expansion,
      // or column-driven envelopes) go through the Geos_4d scalar-args ctor.
      std::shared_ptr<Analyzer::Constant> bounds[4];
      Analyzer::ExpressionPtrVector bound_exprs;
      bool all_const{true};
      for (size_t i = 0; i < 4; ++i) {
        auto coord = translateScalarRex(rex_function->getOperand(i));
        auto cast_coord = coord->add_cast(SQLTypeInfo(kDOUBLE, false));
        auto folded = fold_expr(cast_coord.get());
        bounds[i] = std::dynamic_pointer_cast<Analyzer::Constant>(folded);
        bound_exprs.push_back(folded);
        if (!bounds[i]) {
          all_const = false;
        } else {
          CHECK(bounds[i]->get_type_info().get_type() == kDOUBLE);
        }
      }
      if (!all_const) {
        arg_ti.set_notnull(false);
        const SQLTypeInfo scalar_ti(kDOUBLE, false);
        return {makeExpr<Analyzer::GeoBinOper>(
            Geospatial::GeoBase::GeoOp::kMAKEENVELOPE,
            arg_ti,
            scalar_ti,
            scalar_ti,
            bound_exprs,
            Analyzer::ExpressionPtrVector{})};
      }
      const auto& xmin = bounds[0]->get_constval().doubleval;
      const auto& ymin = bounds[1]->get_constval().doubleval;
      const auto& xmax = bounds[2]->get_constval().doubleval;
      const auto& ymax = bounds[3]->get_constval().doubleval;
      std::ostringstream ss;
      ss << std::setprecision(std::numeric_limits<double>::digits10 + 1) << std::fixed;
      ss << "POLYGON((" << xmin << " " << ymin << "," << xmax << " " << ymin << ","
         << xmax << " " << ymax << "," << xmin << " " << ymax << "," << xmin << " "
         << ymin << "))";
      if (use_geo_expressions) {
        // Expression context consumers (ST_Area, ST_Perimeter, ...) require a
        // single GeoConstant — the physical array form violates their
        // CHECK_EQ(geoargs.size(), 1).
        const bool validate_with_geos_if_available = false;
        auto geospatial_base = Geospatial::GeoTypesFactory::createGeoType(
            ss.str(), validate_with_geos_if_available);
        CHECK(geospatial_base);
        SQLTypeInfo ti;
        ti.set_type(get_ti_from_geo(geospatial_base.get()));
        ti.set_subtype(kGEOMETRY);
        ti.set_input_srid(arg_ti.get_input_srid());
        ti.set_output_srid(arg_ti.get_output_srid());
        if (ti.get_output_srid() == 4326 ||
            arg_ti.get_compression() == kENCODING_GEOINT) {
          ti.set_compression(kENCODING_GEOINT);
          ti.set_comp_param(32);
        }
        ti.set_notnull(true);
        arg_ti = ti;
        return {makeExpr<Analyzer::GeoConstant>(std::move(geospatial_base), ti)};
      }
      RexLiteral rex_literal{ss.str(), kTEXT, kNULLT, 0, 0, 0, 0};
      auto args = translateGeoLiteral(&rex_literal, arg_ti, false);
      CHECK(arg_ti.get_type() == kPOLYGON);
      return args;
    } else if (rex_function->getName() == "ST_MakeLine"sv) {
      // ST_MakeLine(pt, pt) -> LINESTRING. Operands must be literal points in
      // any supported form: ST_Point/ST_MakePoint calls with constant args,
      // text literals carrying point WKT/WKB-hex/GeoJSON, or ST_GeomFrom*
      // wrappers around such literals. Column-driven point expressions would
      // need a linestring constructor codegen that does not exist.
      CHECK_EQ(size_t(2), rex_function->size());
      auto point_xy = [this](const RexScalar* rex)
          -> std::optional<std::pair<double, double>> {
        auto from_text = [](const std::string& s)
            -> std::optional<std::pair<double, double>> {
          SQLTypeInfo tti(kGEOMETRY, kGEOMETRY, true);
          std::vector<double> coords;
          std::vector<double> bounds;
          std::vector<int> ring_sizes;
          std::vector<int> poly_rings;
          if (!Geospatial::GeoTypesFactory::getGeoColumns(
                  s, tti, coords, bounds, ring_sizes, poly_rings, false)) {
            return std::nullopt;
          }
          if (tti.get_type() != kPOINT || coords.size() < 2) {
            return std::nullopt;
          }
          return std::make_pair(coords[0], coords[1]);
        };
        if (const auto lit = dynamic_cast<const RexLiteral*>(rex)) {
          if (lit->getType() != kTEXT) {
            return std::nullopt;
          }
          return from_text(lit->getVal<std::string>());
        }
        if (const auto fn = dynamic_cast<const RexFunctionOperator*>(rex)) {
          if (func_resolve(fn->getName(), "ST_Point"sv, "ST_MakePoint"sv) &&
              fn->size() == size_t(2)) {
            double xy[2];
            for (size_t i = 0; i < 2; ++i) {
              auto coord = translateScalarRex(fn->getOperand(i));
              auto cast_coord = coord->add_cast(SQLTypeInfo(kDOUBLE, false));
              auto folded = fold_expr(cast_coord.get());
              auto cc = std::dynamic_pointer_cast<Analyzer::Constant>(folded);
              if (!cc || cc->get_type_info().get_type() != kDOUBLE) {
                return std::nullopt;
              }
              xy[i] = cc->get_constval().doubleval;
            }
            return std::make_pair(xy[0], xy[1]);
          }
          if ((is_wkt_geo_ctor(fn->getName()) ||
               func_resolve(fn->getName(),
                            "ST_GeomFromWKB"sv,
                            "ST_GeomFromGeoJSON"sv)) &&
              fn->size() >= size_t(1)) {
            const auto lit = dynamic_cast<const RexLiteral*>(fn->getOperand(0));
            if (!lit || lit->getType() != kTEXT) {
              return std::nullopt;
            }
            return from_text(lit->getVal<std::string>());
          }
        }
        return std::nullopt;
      };
      auto p1 = point_xy(rex_function->getOperand(0));
      auto p2 = point_xy(rex_function->getOperand(1));
      if (!p1 || !p2) {
        throw QueryNotSupported(
            rex_function->getName() + ": operands must be literal points");
      }
      arg_ti.set_type(kLINESTRING);
      arg_ti.set_subtype(kGEOMETRY);
      arg_ti.set_input_srid(0);
      arg_ti.set_output_srid(0);
      arg_ti.set_compression(kENCODING_NONE);
      std::ostringstream ss;
      ss << std::setprecision(std::numeric_limits<double>::digits10 + 1) << std::fixed;
      ss << "LINESTRING(" << p1->first << " " << p1->second << "," << p2->first << " "
         << p2->second << ")";
      if (use_geo_expressions) {
        // Same GeoConstant requirement as ST_MakeEnvelope — expression
        // context consumers CHECK_EQ(geoargs.size(), 1).
        const bool validate_with_geos_if_available = false;
        auto geospatial_base = Geospatial::GeoTypesFactory::createGeoType(
            ss.str(), validate_with_geos_if_available);
        CHECK(geospatial_base);
        SQLTypeInfo ti;
        ti.set_type(get_ti_from_geo(geospatial_base.get()));
        ti.set_subtype(kGEOMETRY);
        ti.set_input_srid(arg_ti.get_input_srid());
        ti.set_output_srid(arg_ti.get_output_srid());
        ti.set_notnull(true);
        arg_ti = ti;
        return {makeExpr<Analyzer::GeoConstant>(std::move(geospatial_base), ti)};
      }
      RexLiteral rex_literal{ss.str(), kTEXT, kNULLT, 0, 0, 0, 0};
      auto args = translateGeoLiteral(&rex_literal, arg_ti, false);
      CHECK(arg_ti.get_type() == kLINESTRING);
      return args;
    } else if (func_resolve(rex_function->getName(),
                            "H3_CellToBoundary_POLYGON"sv,
                            "S2_CellToBoundary_POLYGON"sv,
                            "A5_CellToBoundary_POLYGON"sv,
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
    } else if (func_resolve(rex_function->getName(),
                            "ST_ConvexHull"sv,
                            "ST_Boundary"sv,
                            "ST_PointOnSurface"sv,
                            "ST_Envelope"sv,
                            "ST_ExteriorRing"sv,
                            "ST_MakeValid"sv,
                            "ST_UnaryUnion"sv,
                            "ST_LineMerge"sv,
                            "ST_Polygonize"sv,
                            "ST_Reverse"sv)) {
      CHECK_EQ(size_t(1), rex_function->size());
      // What geo type will the constructor return? Could be anything.
      return {translateUnaryGeoConstructor(rex_function, arg_ti, with_bounds)};
    } else if (func_resolve(rex_function->getName(),
                            "ST_Intersection"sv,
                            "ST_Difference"sv,
                            "ST_Union"sv,
                            "ST_Collect"sv,
                            "ST_SymDifference"sv,
                            "ST_Buffer"sv,
                            "ST_ConcaveHull"sv,
                            "ST_InteriorRingN"sv,
                            "ST_Simplify"sv,
                            "ST_SimplifyPreserveTopology"sv,
                            "ST_Rotate"sv,
                            "ST_SnapToGrid"sv,
                            "ST_Expand"sv,
                            "ST_LineInterpolatePoint"sv,
                            "ST_GeometryN"sv)) {
      CHECK_EQ(size_t(2), rex_function->size());
      // What geo type will the constructor return? Could be anything.
      return {translateBinaryGeoConstructor(rex_function, arg_ti, with_bounds)};
    } else if (rex_function->getName() == "ST_CollectionExtract"sv) {
      CHECK(size_t(1) == rex_function->size() || size_t(2) == rex_function->size());
      // 1-arg form defaults to polygon extract (PostGIS) via the unary
      // ctor path; 2-arg takes the explicit member-type scalar.
      if (rex_function->size() == size_t(1)) {
        return {translateUnaryGeoConstructor(rex_function, arg_ti, with_bounds)};
      }
      return {translateBinaryGeoConstructor(rex_function, arg_ti, with_bounds)};
    } else if (func_resolve(rex_function->getName(),
                            "ST_Translate"sv,
                            "ST_Scale"sv)) {
      CHECK_EQ(size_t(3), rex_function->size());
      return {translateBinaryGeoConstructor(rex_function, arg_ti, with_bounds)};
    } else if (func_resolve(rex_function->getName(), "ST_Affine"sv)) {
      CHECK_EQ(size_t(7), rex_function->size());
      return {translateBinaryGeoConstructor(rex_function, arg_ti, with_bounds)};
    } else if (func_resolve(rex_function->getName(),
                            "ST_IsEmpty"sv,
                            "ST_IsValid"sv,
                            "ST_IsSimple"sv,
                            "ST_IsRing"sv)) {
      CHECK_EQ(size_t(1), rex_function->size());
      return {translateUnaryGeoPredicate(rex_function, arg_ti, with_bounds)};
    } else if (func_resolve(rex_function->getName(),
                            "ST_Equals"sv,
                            "ST_Touches"sv,
                            "ST_Crosses"sv,
                            "ST_Overlaps"sv,
                            "ST_Covers"sv,
                            "ST_CoveredBy"sv)) {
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
  // Literal-producing constructors (parsed literals and constant-folding
  // constructors like MakeEnvelope/MakeLine) resolve to compressed-coord
  // Constant arrays, not GeoExprs — they must take the GeoUOper literal path
  // below rather than the geo-expressions path.
  const bool use_geo_projections =
      !(is_wkt_geo_ctor(rex_function->getName()) ||
        rex_function->getName() == "ST_GeomFromWKB" ||
        rex_function->getName() == "ST_GeomFromGeoJSON" ||
        rex_function->getName() == "ST_MakeEnvelope" ||
        rex_function->getName() == "ST_MakeLine" ||
        rex_function->getName() == "ST_SetSRID" ||
        rex_function->getName() == "ST_Force2D" ||
        rex_function->getName() == "ST_Multi");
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
                                      "ST_Collect"sv,
                                      "ST_SymDifference"sv,
                                      "ST_Buffer"sv,
                                      "ST_ConcaveHull"sv,
                                      "ST_ConvexHull"sv,
                                      "ST_Rotate"sv,
                                      "ST_SnapToGrid"sv,
                                      "ST_Expand"sv,
                                      "ST_Translate"sv,
                                      "ST_Scale"sv,
                                      "ST_Affine"sv,
                                      "ST_MakeValid"sv,
                                      "ST_UnaryUnion"sv,
                                      "ST_LineMerge"sv,
                                      "ST_Polygonize"sv,
                                      "ST_LineInterpolatePoint"sv,
                                      "ST_GeometryN"sv,
                                      "ST_CollectionExtract"sv,
                                      "ST_Reverse"sv)) {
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
  } else if (rex_function->getName() == "H3_CellToBoundary_POLYGON" ||
             rex_function->getName() == "S2_CellToBoundary_POLYGON" ||
             rex_function->getName() == "A5_CellToBoundary_POLYGON") {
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
  } else if (rex_function->getName() == "ST_Collect"sv) {
    op = Geospatial::GeoBase::GeoOp::kCOLLECT;
  } else if (rex_function->getName() == "ST_Buffer"sv) {
    op = Geospatial::GeoBase::GeoOp::kBUFFER;
  } else if (rex_function->getName() == "ST_ConcaveHull"sv) {
    op = Geospatial::GeoBase::GeoOp::kCONCAVEHULL;
  } else if (rex_function->getName() == "ST_SymDifference"sv) {
    op = Geospatial::GeoBase::GeoOp::kSYMDIFFERENCE;
  } else if (rex_function->getName() == "ST_InteriorRingN"sv) {
    op = Geospatial::GeoBase::GeoOp::kINTERIORRINGN;
  } else if (rex_function->getName() == "ST_Simplify"sv) {
    op = Geospatial::GeoBase::GeoOp::kSIMPLIFY;
  } else if (rex_function->getName() == "ST_SimplifyPreserveTopology"sv) {
    op = Geospatial::GeoBase::GeoOp::kSIMPLIFYPRESERVETOPOLOGY;
  } else if (rex_function->getName() == "ST_Rotate"sv) {
    op = Geospatial::GeoBase::GeoOp::kROTATE;
  } else if (rex_function->getName() == "ST_SnapToGrid"sv) {
    op = Geospatial::GeoBase::GeoOp::kSNAPTOGRID;
  } else if (rex_function->getName() == "ST_Expand"sv) {
    op = Geospatial::GeoBase::GeoOp::kEXPAND;
  } else if (rex_function->getName() == "ST_Translate"sv) {
    op = Geospatial::GeoBase::GeoOp::kTRANSLATE;
  } else if (rex_function->getName() == "ST_Scale"sv) {
    op = Geospatial::GeoBase::GeoOp::kSCALE;
  } else if (rex_function->getName() == "ST_Affine"sv) {
    op = Geospatial::GeoBase::GeoOp::kAFFINE;
  } else if (rex_function->getName() == "ST_LineInterpolatePoint"sv) {
    op = Geospatial::GeoBase::GeoOp::kLINEINTERPOLATEPOINT;
  } else if (rex_function->getName() == "ST_GeometryN"sv) {
    op = Geospatial::GeoBase::GeoOp::kGEOMETRYN;
  } else if (rex_function->getName() == "ST_CollectionExtract"sv) {
    op = Geospatial::GeoBase::GeoOp::kCOLLECTIONEXTRACT;
  }

  Analyzer::ExpressionPtrVector geoargs0{};
  Analyzer::ExpressionPtrVector geoargs1{};
  SQLTypeInfo arg0_ti;
  SQLTypeInfo arg1_ti;
  if (func_resolve(rex_function->getName(),
                   "ST_Intersection"sv,
                   "ST_Difference"sv,
                   "ST_Union"sv,
                   "ST_Collect"sv,
                   "ST_SymDifference"sv,
                   "ST_Buffer"sv,
                   "ST_ConcaveHull"sv,
                   "ST_InteriorRingN"sv,
                   "ST_Simplify"sv,
                   "ST_SimplifyPreserveTopology"sv,
                   "ST_Rotate"sv,
                   "ST_SnapToGrid"sv,
                   "ST_Expand"sv,
                   "ST_Translate"sv,
                   "ST_Scale"sv,
                   "ST_Affine"sv,
                   "ST_LineInterpolatePoint"sv,
                   "ST_GeometryN"sv,
                   "ST_CollectionExtract"sv)) {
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
                   "ST_Union"sv,
                   "ST_Collect"sv,
                   "ST_SymDifference"sv)) {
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
  } else if (func_resolve(rex_function->getName(),
                            "ST_Buffer"sv,
                            "ST_ConcaveHull"sv,
                            "ST_InteriorRingN"sv,
                            "ST_Simplify"sv,
                            "ST_SimplifyPreserveTopology"sv,
                            "ST_Rotate"sv,
                            "ST_SnapToGrid"sv,
                            "ST_Expand"sv,
                            "ST_Translate"sv,
                            "ST_Scale"sv,
                            "ST_Affine"sv,
                            "ST_LineInterpolatePoint"sv,
                            "ST_GeometryN"sv,
                            "ST_CollectionExtract"sv)) {
    // Trailing args: double scalars. Most ops take one; ST_Translate/ST_Scale
    // take two (x,y). All are packed into geoargs1 — codegenGeoArgs emits
    // them as consecutive doubles matching the runtime ABI.
    arg1_ti = SQLTypeInfo(kDOUBLE, false);
    for (size_t i = 1; i < rex_function->size(); ++i) {
      auto param_expr = translateScalarRex(rex_function->getOperand(i));
      if (param_expr->get_type_info().get_type() != kDOUBLE) {
        param_expr = param_expr->add_cast(arg1_ti);
      }
      geoargs1.push_back(param_expr);
    }
  }

  // Record the optional transform request that can be sent by an ecompassing TRANSFORM
  auto srid = ti.get_output_srid();
  // Build the typeinfo of the constructed geometry. Output type fidelity
  // (batch-5): affine/grid/simplify ops preserve the input type exactly;
  // InteriorRingN yields LINESTRING. Exception: POINT inputs stay
  // MULTIPOLYGON-declared for type stability (a degenerate-result
  // accommodation; fromWkb honors declared non-polygon types but the
  // static-type system's declared-vs-actual contract is kept simple here).
  // Set ops and the buffer family keep MULTIPOLYGON — their output type is
  // input-dependent.
  SQLTypeInfo arg_ti = arg0_ti;
  arg_ti.set_type(kMULTIPOLYGON);
  if (func_resolve(rex_function->getName(),
                   "ST_Rotate"sv,
                   "ST_SnapToGrid"sv,
                   "ST_Expand"sv,
                   "ST_Translate"sv,
                   "ST_Scale"sv,
                   "ST_Affine"sv,
                   "ST_Simplify"sv,
                   "ST_SimplifyPreserveTopology"sv)) {
    if (arg0_ti.get_type() != kPOINT) {
      arg_ti.set_type(arg0_ti.get_type());
    }
  } else if (func_resolve(rex_function->getName(), "ST_InteriorRingN"sv)) {
    arg_ti.set_type(kLINESTRING);
  } else if (func_resolve(rex_function->getName(), "ST_Collect"sv)) {
    // Pairwise collect: same geometry family -> flat MULTI* of that family.
    // Mixed families would need GEOMETRYCOLLECTION output — not
    // representable in this type system.
    const auto family = [](SQLTypes t) -> SQLTypes {
      switch (t) {
        case kPOINT:
        case kMULTIPOINT:
          return kMULTIPOINT;
        case kLINESTRING:
        case kMULTILINESTRING:
          return kMULTILINESTRING;
        case kPOLYGON:
        case kMULTIPOLYGON:
          return kMULTIPOLYGON;
        default:
          return kNULLT;
      }
    };
    const auto out_type = family(arg0_ti.get_type());
    if (out_type == kNULLT || family(arg1_ti.get_type()) != out_type) {
      throw QueryNotSupported(
          "ST_Collect requires arguments of the same geometry family "
          "(GEOMETRYCOLLECTION output is not supported)");
    }
    arg_ti.set_type(out_type);
  } else if (func_resolve(rex_function->getName(), "ST_GeometryN"sv)) {
    // Member type follows the input's multi family; single inputs return
    // themselves (n=1) so the input type holds there too. GeometryN is
    // postprocess-bypassed, so honest POINT results are declared as such.
    if (arg0_ti.get_type() == kMULTIPOINT) {
      arg_ti.set_type(kPOINT);
    } else if (arg0_ti.get_type() == kMULTILINESTRING) {
      arg_ti.set_type(kLINESTRING);
    } else if (arg0_ti.get_type() == kMULTIPOLYGON) {
      arg_ti.set_type(kPOLYGON);
    } else {
      arg_ti.set_type(arg0_ti.get_type());
    }
  } else if (func_resolve(rex_function->getName(), "ST_CollectionExtract"sv)) {
    // Requested member type -> output multi family. The type scalar is a
    // literal in virtually all real usage; non-literal defaults to the
    // PostGIS 1-arg polygon form's declaration.
    int32_t member_type = 3;
    if (const auto rex_literal =
            dynamic_cast<const RexLiteral*>(rex_function->getOperand(1))) {
      const auto e = translateLiteral(rex_literal);
      auto ce = std::dynamic_pointer_cast<Analyzer::Constant>(e);
      if (ce) {
        if (e->get_type_info().get_type() == kINT) {
          member_type = ce->get_constval().intval;
        } else if (e->get_type_info().get_type() == kSMALLINT) {
          member_type = ce->get_constval().smallintval;
        } else if (e->get_type_info().get_type() == kTINYINT) {
          member_type = ce->get_constval().tinyintval;
        }
      }
    }
    if (member_type == 1) {
      arg_ti.set_type(kMULTIPOINT);
    } else if (member_type == 2) {
      arg_ti.set_type(kMULTILINESTRING);
    }
  } else if (func_resolve(rex_function->getName(), "ST_LineInterpolatePoint"sv)) {
    arg_ti.set_type(kPOINT);
  }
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
  // EMPTY-literal fold (see is_empty_geo_literal): ST_IsEmpty on an EMPTY
  // literal is TRUE by definition — no GEOS or physical columns needed.
  // The other unary predicates keep the controlled literal-parse error.
  if (rex_function->getName() == "ST_IsEmpty"sv &&
      is_empty_geo_literal(rex_function->getOperand(0))) {
    ti = SQLTypeInfo(kBOOLEAN, false);
    Datum d;
    d.boolval = true;
    return makeExpr<Analyzer::Constant>(ti, /*is_null=*/false, d);
  }
#ifndef ENABLE_GEOS
  throw QueryNotSupported(rex_function->getName() +
                          " geo predicate requires enabled GEOS support");
#endif
  SQLTypeInfo arg_ti;
  auto geoargs =
      translateGeoFunctionArg(rex_function->getOperand(0), arg_ti, false, true, true);
  ti = SQLTypeInfo(kBOOLEAN, false);
  Geospatial::GeoBase::GeoOp op;
  if (rex_function->getName() == "ST_IsEmpty"sv) {
    op = Geospatial::GeoBase::GeoOp::kISEMPTY;
  } else if (rex_function->getName() == "ST_IsValid"sv) {
    op = Geospatial::GeoBase::GeoOp::kISVALID;
  } else if (rex_function->getName() == "ST_IsSimple"sv) {
    op = Geospatial::GeoBase::GeoOp::kISSIMPLE;
  } else {
    op = Geospatial::GeoBase::GeoOp::kISRING;
  }
  return makeExpr<Analyzer::GeoUOper>(op, ti, arg_ti, geoargs);
}

std::shared_ptr<Analyzer::Expr> RelAlgTranslator::translateBinaryGeoPredicate(
    const RexFunctionOperator* rex_function,
    SQLTypeInfo& ti,
    const bool with_bounds) const {
  Geospatial::GeoBase::GeoOp op;
  if (rex_function->getName() == "ST_Equals"sv) {
    op = Geospatial::GeoBase::GeoOp::kEQUALS;
  } else if (rex_function->getName() == "ST_Touches"sv) {
    op = Geospatial::GeoBase::GeoOp::kTOUCHES;
  } else if (rex_function->getName() == "ST_Crosses"sv) {
    op = Geospatial::GeoBase::GeoOp::kCROSSES;
  } else if (rex_function->getName() == "ST_Overlaps"sv) {
    op = Geospatial::GeoBase::GeoOp::kOVERLAPS;
  } else if (rex_function->getName() == "ST_Covers"sv) {
    op = Geospatial::GeoBase::GeoOp::kCOVERS;
  } else if (rex_function->getName() == "ST_CoveredBy"sv) {
    op = Geospatial::GeoBase::GeoOp::kCOVEREDBY;
  } else if (rex_function->getName() == "ST_Relate"sv) {
    op = Geospatial::GeoBase::GeoOp::kRELATE;
  } else {
    throw QueryNotSupported(rex_function->getName() + " geo predicate is not supported");
  }
  // EMPTY-literal fold (see is_empty_geo_literal): every GEOS binary
  // predicate here is FALSE against an EMPTY operand per PostGIS. ST_Relate
  // is excluded — its DE-9IM against EMPTY is pattern-dependent, so it keeps
  // the controlled literal-parse error below.
  if (op != Geospatial::GeoBase::GeoOp::kRELATE &&
      (is_empty_geo_literal(rex_function->getOperand(0)) ||
       is_empty_geo_literal(rex_function->getOperand(1)))) {
    ti = SQLTypeInfo(kBOOLEAN, false);
    Datum d;
    d.boolval = false;
    return makeExpr<Analyzer::Constant>(ti, /*is_null=*/false, d);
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
  if (op == Geospatial::GeoBase::GeoOp::kRELATE) {
    CHECK_EQ(rex_function->size(), size_t(3));
    // DE-9IM pattern: must be a string literal — it is embedded into the
    // generated code as a global string constant at codegen time.
    auto pattern_expr = translateScalarRex(rex_function->getOperand(2));
    const auto pattern_const = dynamic_cast<const Analyzer::Constant*>(pattern_expr.get());
    if (!pattern_const || !pattern_const->get_type_info().is_string() ||
        !pattern_const->get_constval().stringval) {
      throw QueryNotSupported(
          "ST_Relate requires a string-literal DE-9IM pattern (e.g. 'T*F**FFF*')");
    }
    geoargs1.push_back(pattern_expr);
  }
  ti = SQLTypeInfo(kBOOLEAN, false);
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
  if (rex_function->getName() == "ST_Boundary"sv) {
    op = Geospatial::GeoBase::GeoOp::kBOUNDARY;
  } else if (rex_function->getName() == "ST_PointOnSurface"sv) {
    op = Geospatial::GeoBase::GeoOp::kPOINTONSURFACE;
  } else if (rex_function->getName() == "ST_Envelope"sv) {
    op = Geospatial::GeoBase::GeoOp::kENVELOPE;
  } else if (rex_function->getName() == "ST_ExteriorRing"sv) {
    op = Geospatial::GeoBase::GeoOp::kEXTERIORRING;
  } else if (rex_function->getName() == "ST_MakeValid"sv) {
    op = Geospatial::GeoBase::GeoOp::kMAKEVALID;
  } else if (rex_function->getName() == "ST_UnaryUnion"sv) {
    op = Geospatial::GeoBase::GeoOp::kUNARYUNION;
  } else if (rex_function->getName() == "ST_LineMerge"sv) {
    op = Geospatial::GeoBase::GeoOp::kLINEMERGE;
  } else if (rex_function->getName() == "ST_Polygonize"sv) {
    op = Geospatial::GeoBase::GeoOp::kPOLYGONIZE;
  } else if (rex_function->getName() == "ST_CollectionExtract"sv) {
    op = Geospatial::GeoBase::GeoOp::kCOLLECTIONEXTRACT;
  } else if (rex_function->getName() == "ST_Reverse"sv) {
    op = Geospatial::GeoBase::GeoOp::kREVERSE;
  }

  Analyzer::ExpressionPtrVector geoargs0{};
  SQLTypeInfo arg0_ti;
  if (func_resolve(rex_function->getName(),
                   "ST_ConvexHull"sv,
                   "ST_Boundary"sv,
                   "ST_PointOnSurface"sv,
                   "ST_Envelope"sv,
                   "ST_ExteriorRing"sv,
                   "ST_MakeValid"sv,
                   "ST_UnaryUnion"sv,
                   "ST_LineMerge"sv,
                   "ST_Polygonize"sv,
                   "ST_CollectionExtract"sv,
                   "ST_Reverse"sv)) {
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
  if (rex_function->getName() == "ST_ExteriorRing"sv) {
    arg_ti.set_type(kLINESTRING);
  } else if (rex_function->getName() == "ST_LineMerge"sv &&
             IS_GEO_LINE(arg0_ti.get_type())) {
    // LineMerge preserves the line family: LINESTRING->LINESTRING; a
    // LINESTRING result under a MULTILINESTRING declaration is the
    // degenerate multi-of-1 the static-type system already accommodates.
    arg_ti.set_type(arg0_ti.get_type());
  } else if (rex_function->getName() == "ST_Reverse"sv) {
    // Reverse preserves the input type exactly (vertex order only).
    arg_ti.set_type(arg0_ti.get_type());
  }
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
    // Operand-derived nullability: computed geo (constructors, transforms)
    // can carry NULL since the Phase 3.2 null-propagation ruling, and
    // Calcite's inferred return type treats those operands as NOT NULL.
    auto expr_ti = rex_function->getType();
    expr_ti.set_notnull(arg_ti.get_notnull());
    return makeExpr<Analyzer::GeoOperator>(
        expr_ti,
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
    auto expr_ti = rex_function->getType();
    expr_ti.set_notnull(arg_ti.get_notnull());
    return makeExpr<Analyzer::GeoOperator>(
        expr_ti,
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
    // Operand-derived nullability (see ST_NRings above).
    auto expr_ti = rex_function->getType();
    expr_ti.set_notnull(arg_ti.get_notnull());
    return makeExpr<Analyzer::GeoOperator>(
        expr_ti,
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
    // Operand-derived nullability: GeoOperator/GeoBinOper/GeoUOper operands
    // may carry NULL (Phase 3.2); GeoConstant operands report notnull here.
    function_ti.set_notnull(arg_expr_ti.get_notnull());
    return makeExpr<Analyzer::GeoOperator>(
        function_ti,
        rex_function->getName(),
        std::vector<std::shared_ptr<Analyzer::Expr>>{new_geoargs.front()});
  }

  // DGGS constructor fusion: rewrite
  //   ST_XMax(S2_CellToBoundary_POLYGON(c))  -->  S2_CellXMax(c)
  // and likewise for XMin/YMin/YMax and the A5_ constructor family.
  // The fused UDFs share bit-exact decode logic with the boundary
  // constructors, so the rewrite is semantics-preserving while avoiding
  // both geometry materialization and the geo-encoding-parts expansion
  // machinery. The constructor operand may arrive directly or — after
  // QueryPlanDagExtractor decomposition — as an input reference into a
  // project node computing exactly the constructor call.
  if (func_resolve(
          rex_function->getName(), "ST_XMin"sv, "ST_YMin"sv, "ST_XMax"sv, "ST_YMax"sv)) {
    const RexScalar* operand = rex_function->getOperand(0);
    const RexFunctionOperator* ctor_rex =
        dynamic_cast<const RexFunctionOperator*>(operand);
    VLOG(1) << "DGGS fusion probe: " << rex_function->getName()
            << " operand is RexFunctionOperator=" << (ctor_rex ? 1 : 0)
            << " RexInput=" << (dynamic_cast<const RexInput*>(operand) ? 1 : 0)
            << " RexRef=" << (dynamic_cast<const RexRef*>(operand) ? 1 : 0)
            << " RexOperator=" << (dynamic_cast<const RexOperator*>(operand) ? 1 : 0);
    if (!ctor_rex) {
      // Decomposition look-through: heavydb splits complex projections into
      // stacked project nodes, so the constructor usually reaches this point
      // as a bare input reference whose source project computes exactly the
      // constructor call. Resolve through the reference — the cell argument
      // still translates correctly because input_to_nest_level_ covers every
      // node of the query tree in this translator instance.
      const auto input_rex = dynamic_cast<const RexInput*>(operand);
      if (input_rex) {
        const auto project =
            dynamic_cast<const RelProject*>(input_rex->getSourceNode());
        VLOG(1) << "DGGS fusion probe: RexInput source is RelProject="
                << (project ? 1 : 0) << " index=" << input_rex->getIndex()
                << (project ? " project_size=" + std::to_string(project->size()) : "");
        if (project && input_rex->getIndex() < project->size()) {
          ctor_rex = dynamic_cast<const RexFunctionOperator*>(
              project->getProjectAt(input_rex->getIndex()));
          VLOG(1) << "DGGS fusion probe: project-expr is RexFunctionOperator="
                  << (ctor_rex ? 1 : 0)
                  << (ctor_rex ? " name=" + ctor_rex->getName() : "");
        }
      }
    } else {
      VLOG(1) << "DGGS fusion probe: direct operand name=" << ctor_rex->getName()
              << " size=" << ctor_rex->size();
    }
    if (ctor_rex && ctor_rex->size() >= size_t(1)) {
      static const std::pair<std::string_view, std::string_view> dggs_ctor_systems[] = {
          {"S2_CellToBoundary_POLYGON"sv, "S2"sv},
          {"A5_CellToBoundary_POLYGON"sv, "A5"sv}};
      for (const auto& [ctor_name, sys] : dggs_ctor_systems) {
        if (ctor_rex->getName() != ctor_name) {
          continue;
        }
        const auto suffix = rex_function->getName().substr(3);  // XMin/XMax/YMin/YMax
        const std::string fused_name =
            std::string(sys) + "_Cell" + std::string(suffix);
        auto cell_expr = translateScalarRex(ctor_rex->getOperand(0));
        CHECK(cell_expr);
        VLOG(1) << "DGGS fusion: rewrote " << rex_function->getName() << "("
                << ctor_rex->getName() << ") -> " << fused_name;
        return makeExpr<Analyzer::FunctionOper>(
            rex_function->getType(),
            fused_name,
            std::vector<std::shared_ptr<Analyzer::Expr>>{cell_expr});
      }
    }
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
    // If type has bounds - use them, otherwise look at coords. The bounds
    // specialization is only valid when the operand expanded into physical
    // geo column parts, in which case the trailing geoarg is the stored
    // DOUBLE[] bounds array. Computed geo expressions (e.g. DGGS cell
    // boundary constructors behind views) carry bounds metadata in their
    // type but expand to a bare geometry expression instead; binding that
    // to the _Bounds UDF (which expects DOUBLE[]) fails at runtime with
    // "Could not bind ST_XMin_Bounds(GEOMETRY...)". Detect the mismatch and
    // fall through to the coords-based path.
    const bool have_physical_bounds =
        arg_ti.has_bounds() && !geoargs.empty() &&
        geoargs.back()->get_type_info().is_array() &&
        geoargs.back()->get_type_info().get_subtype() == kDOUBLE;
    if (have_physical_bounds) {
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

std::shared_ptr<Analyzer::Expr> RelAlgTranslator::translateBinaryGeoFunction(
    const RexFunctionOperator* rex_function) const {
  auto function_name = rex_function->getName();
  auto return_type = rex_function->getType();

  // EMPTY-literal fold (see is_empty_geo_literal): with an EMPTY operand,
  // OGC/PostGIS fix the result regardless of the other argument — all
  // positive predicates (contains/intersects/within/equals/dwithin/
  // dfullwithin/approx_overlaps/touches-adjacent ops) are FALSE, disjoint
  // is TRUE, and distances are NULL. Folding to a constant also covers the
  // ST_Within→Contains, ST_Disjoint→!Intersects, and ST_Equals→Distance
  // rewrites below, which preserve those outcomes.
  if (rex_function->size() >= 2 &&
      (is_empty_geo_literal(rex_function->getOperand(0)) ||
       is_empty_geo_literal(rex_function->getOperand(1)))) {
    if (func_resolve(function_name,
                     "ST_Distance"sv,
                     "ST_MaxDistance"sv,
                     "ST_Azimuth"sv,
                     "ST_LineLocatePoint"sv)) {
      return makeExpr<Analyzer::Constant>(kDOUBLE, /*is_null=*/true);
    }
    Datum d;
    d.boolval = (function_name == "ST_Disjoint"sv);
    return makeExpr<Analyzer::Constant>(SQLTypeInfo(kBOOLEAN, /*not_null=*/false),
                                        /*is_null=*/false,
                                        d);
  }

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

  if (function_name == "ST_Azimuth"sv) {
    // PostGIS contract: both inputs must be POINTs ("Argument must be POINT
    // geometries"), NULL on coincident inputs, azimuth normalized to
    // [0, 2*pi) clockwise from the +Y axis. Rewritten over the proven
    // ST_X/ST_Y operand path:
    //   az  = Atan2(x_b - x_a, y_b - y_a)
    //   res = CASE WHEN x_a = x_b AND y_a = y_b THEN NULL
    //         ELSE az - Floor(az / (2*pi)) * (2*pi) END
    // NULL operand rows propagate as NULL through ST_X/ST_Y, matching
    // PostGIS. GEOGRAPHY inputs are rejected: the spheroid azimuth is a
    // different algorithm, not this planar formula.
    CHECK_EQ(size_t(2), rex_function->size());
    std::vector<std::shared_ptr<Analyzer::Expr>> pt_args;
    std::vector<SQLTypeInfo> pt_tis;
    for (size_t i = 0; i < 2; i++) {
      SQLTypeInfo arg_ti;
      auto exprs = translateGeoFunctionArg(rex_function->getOperand(i),
                                           arg_ti,
                                           /*with_bounds=*/false,
                                           /*expand_geo_col=*/true,
                                           /*is_projection=*/true,
                                           /*use_geo_expressions=*/true);
      if (exprs.size() != size_t(1) || !exprs.front() ||
          exprs.front()->get_type_info().get_type() != kPOINT) {
        if (exprs.size() == size_t(1) && exprs.front() &&
            exprs.front()->get_type_info().get_type() == kNULLT) {
          // PostGIS: ST_Azimuth(NULL, p) is NULL, not a type error.
          return makeExpr<Analyzer::Constant>(kDOUBLE, /*is_null=*/true);
        }
        throw QueryNotSupported(rex_function->getName() +
                                " is only valid for point inputs");
      }
      pt_args.push_back(exprs.front());
      pt_tis.push_back(arg_ti);
    }
    if ((pt_tis[0].get_subtype() == kGEOGRAPHY) !=
        (pt_tis[1].get_subtype() == kGEOGRAPHY)) {
      throw QueryNotSupported(rex_function->getName() +
                              " accepts either two GEOGRAPHY or two GEOMETRY arguments");
    }
    if (pt_tis[0].get_subtype() == kGEOGRAPHY) {
      throw QueryNotSupported("ST_Azimuth over GEOGRAPHY is not yet supported");
    }
    if ((pt_tis[0].get_output_srid() > 0 || pt_tis[1].get_output_srid() > 0) &&
        pt_tis[0].get_output_srid() != pt_tis[1].get_output_srid()) {
      throw QueryNotSupported(rex_function->getName() + " cannot accept different SRIDs");
    }
    const SQLTypeInfo dbl_ti(kDOUBLE, /*not_null=*/false);
    auto point_coord = [&](const size_t index, const std::string& coord_name) {
      return makeExpr<Analyzer::GeoOperator>(
          dbl_ti,
          coord_name,
          std::vector<std::shared_ptr<Analyzer::Expr>>{pt_args[index]});
    };
    const auto x_a = point_coord(0, "ST_X");
    const auto y_a = point_coord(0, "ST_Y");
    const auto x_b = point_coord(1, "ST_X");
    const auto y_b = point_coord(1, "ST_Y");
    const auto azimuth = makeExpr<Analyzer::FunctionOper>(
        dbl_ti,
        "Atan2",
        std::vector<std::shared_ptr<Analyzer::Expr>>{
            makeExpr<Analyzer::BinOper>(kDOUBLE, kMINUS, kONE, x_b, x_a),
            makeExpr<Analyzer::BinOper>(kDOUBLE, kMINUS, kONE, y_b, y_a)});
    Datum two_pi_d;
    two_pi_d.doubleval = 6.2831853071795864769;
    const auto two_pi =
        makeExpr<Analyzer::Constant>(dbl_ti, /*is_null=*/false, two_pi_d);
    const auto full_turns = makeExpr<Analyzer::FunctionOper>(
        dbl_ti,
        "Floor",
        std::vector<std::shared_ptr<Analyzer::Expr>>{makeExpr<Analyzer::BinOper>(
            kDOUBLE, kDIVIDE, kONE, azimuth, two_pi)});
    const auto normalized = makeExpr<Analyzer::BinOper>(
        kDOUBLE,
        kMINUS,
        kONE,
        azimuth,
        makeExpr<Analyzer::BinOper>(kDOUBLE, kMULTIPLY, kONE, full_turns, two_pi));
    const auto coincident = makeExpr<Analyzer::BinOper>(
        kBOOLEAN,
        kAND,
        kONE,
        makeExpr<Analyzer::BinOper>(kBOOLEAN, kEQ, kONE, x_a, x_b),
        makeExpr<Analyzer::BinOper>(kBOOLEAN, kEQ, kONE, y_a, y_b));
    std::list<std::pair<std::shared_ptr<Analyzer::Expr>,
                        std::shared_ptr<Analyzer::Expr>>>
        when_list;
    when_list.emplace_back(coincident,
                           makeExpr<Analyzer::Constant>(kDOUBLE, /*is_null=*/true));
    return makeExpr<Analyzer::CaseExpr>(
        dbl_ti, /*has_agg=*/false, when_list, normalized);
  }

  if (function_name == "ST_LineLocatePoint"sv) {
    // PostGIS contract: LINESTRING x POINT -> fraction of the line's
    // length [0,1] where the point's nearest on-line location lies.
    // Rides the geo x geo -> scalar Geos_Wkb_Wkb_Scalar entry
    // (GEOSProjectNormalized); NULL input rows write NULL_DOUBLE.
    CHECK_EQ(size_t(2), rex_function->size());
    SQLTypeInfo arg0_ti;
    SQLTypeInfo arg1_ti;
    auto geoargs0 = translateGeoFunctionArg(rex_function->getOperand(0),
                                            arg0_ti,
                                            /*with_bounds=*/false,
                                            /*expand_geo_col=*/true,
                                            /*is_projection=*/true,
                                            /*use_geo_expressions=*/false);
    auto geoargs1 = translateGeoFunctionArg(rex_function->getOperand(1),
                                            arg1_ti,
                                            /*with_bounds=*/false,
                                            /*expand_geo_col=*/true,
                                            /*is_projection=*/true,
                                            /*use_geo_expressions=*/false);
    if (arg0_ti.get_type() == kNULLT || arg1_ti.get_type() == kNULLT) {
      // PostGIS: NULL operand -> NULL, not a type error.
      return makeExpr<Analyzer::Constant>(kDOUBLE, /*is_null=*/true);
    }
    if (arg0_ti.get_type() != kLINESTRING || arg1_ti.get_type() != kPOINT) {
      throw QueryNotSupported(rex_function->getName() +
                              " is only valid for LINESTRING and POINT inputs");
    }
    if ((arg0_ti.get_subtype() == kGEOGRAPHY) !=
        (arg1_ti.get_subtype() == kGEOGRAPHY)) {
      throw QueryNotSupported(rex_function->getName() +
                              " accepts either two GEOGRAPHY or two GEOMETRY arguments");
    }
    if (arg0_ti.get_subtype() == kGEOGRAPHY) {
      throw QueryNotSupported(
          "ST_LineLocatePoint over GEOGRAPHY is not yet supported");
    }
    if ((arg0_ti.get_output_srid() > 0 || arg1_ti.get_output_srid() > 0) &&
        arg0_ti.get_output_srid() != arg1_ti.get_output_srid()) {
      throw QueryNotSupported(rex_function->getName() + " cannot accept different SRIDs");
    }
    return makeExpr<Analyzer::GeoBinOper>(
        Geospatial::GeoBase::GeoOp::kLINELOCATEPOINT,
        SQLTypeInfo(kDOUBLE, /*not_null=*/false),
        arg0_ti,
        arg1_ti,
        geoargs0,
        geoargs1);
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

  // Plan-time S2 covering for polygon-literal x point predicates (Phase 4.2
  // step-4): rasterize the literal into inside/maybe cell-id sets at one S2
  // level and dispatch to the ST_CVR_* kernel variants, which map each row's
  // point to its level-L cell and binary-search the two sorted arrays before
  // deciding whether the exact refine must run. A cell is only "inside" with
  // zero boundary contact, so verdicts are identical to the uncovered path.
  heavydb::S2Covering s2_covering;
  bool use_covering = false;
  if (func_resolve(function_name, "ST_Contains"sv, "ST_Intersects"sv)) {
    // After the Within swap above, arg0 is the container slot. For symmetric
    // Intersects a literal at arg1 is normalized to arg0 below. Restricted to
    // GEOMETRY at 4326 — the covering grid is a lon/lat tessellation and the
    // geography subtype has no cartesian predicate to refine through anyway.
    int lit_pos = -1;
    for (int i = 0; i < 2; ++i) {
      const auto& ti = (i == 0) ? arg0_ti : arg1_ti;
      if (ti.get_type() == kPOLYGON && ti.get_subtype() != kGEOGRAPHY &&
          ti.get_output_srid() == 4326 &&
          ti.get_input_srid() == ti.get_output_srid() &&
          extract_geo_literal_wkt(
              rex_function->getOperand(swap_args ? 1 - i : i))) {
        lit_pos = i;
        break;
      }
    }
    const int pt_pos = 1 - lit_pos;
    const auto& pt_ti = (pt_pos == 0) ? arg0_ti : arg1_ti;
    if (lit_pos >= 0 && pt_ti.get_type() == kPOINT &&
        (lit_pos == 0 || function_name == "ST_Intersects"sv)) {
      const auto wkt = extract_geo_literal_wkt(
          rex_function->getOperand(swap_args ? 1 - lit_pos : lit_pos));
      CHECK(wkt);
      if (lit_pos == 1) {
        // Intersects is symmetric — move the literal into the arg0 slot the
        // covering kernels expect (mirrors the compressed-coords swap below).
        std::swap(geoargs0, geoargs1);
        std::swap(arg0_ti, arg1_ti);
        geoargs.clear();
        geoargs.insert(geoargs.end(), geoargs0.begin(), geoargs0.end());
        geoargs.insert(geoargs.end(), geoargs1.begin(), geoargs1.end());
      }
      std::vector<double> coords;
      std::vector<double> bounds;
      std::vector<int> ring_sizes;
      std::vector<int> poly_rings;
      SQLTypeInfo cov_ti;
      cov_ti.set_output_srid(arg0_ti.get_output_srid());
      if (Geospatial::GeoTypesFactory::getGeoColumns(
              *wkt,
              cov_ti,
              coords,
              bounds,
              ring_sizes,
              poly_rings,
              /*validate_with_geos_if_available=*/false)) {
        use_covering = heavydb::s2_covering_build(
            coords, ring_sizes, /*max_cells=*/512, s2_covering);
      }
    }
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
  if (!use_covering && g_enable_geo_ops_on_uncompressed_coords &&
      function_name == "ST_Contains"sv) {
    if (can_use_compressed_coords(arg0_ti, geoargs0, arg1_ti, geoargs1)) {
      // Switch to Contains implementation working directly on uncompressed coords
      function_name = "ST_cContains";
    }
  }
  if (!use_covering && g_enable_geo_ops_on_uncompressed_coords &&
      function_name == "ST_Intersects"sv) {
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
  if (use_covering) {
    // "ST_Contains" -> "ST_CVR_Contains_Polygon_Point" — fixed shape because
    // the covering path always normalizes to literal POLYGON arg0 x POINT arg1.
    specialized_geofunc =
        "ST_CVR_"s + function_name.substr(3) + "_Polygon_Point"s;
  }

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

  if (use_covering) {
    // Trailing ST_CVR_* args: sorted cell-id arrays (inside, maybe) packed
    // as TINYINT bytes + the covering level. These ride the same
    // array-constant codegen path as the literal's coord/ring arrays.
    for (const auto* ids : {&s2_covering.inside_ids, &s2_covering.maybe_ids}) {
      // Literal-array codegen supports no BIGINT subtype — pack each 64-bit
      // cell id as 8 TINYINT bytes (little-endian, the same byte-level
      // convention compressed-coord literals use); the kernel reinterprets.
      std::list<std::shared_ptr<Analyzer::Expr>> id_exprs;
      for (const auto id : *ids) {
        const auto* bytes = reinterpret_cast<const uint8_t*>(&id);
        for (size_t b = 0; b < sizeof(int64_t); ++b) {
          Datum d;
          d.tinyintval = static_cast<int8_t>(bytes[b]);
          id_exprs.push_back(makeExpr<Analyzer::Constant>(kTINYINT, false, d));
        }
      }
      SQLTypeInfo arr_ti = SQLTypeInfo(kARRAY, true);
      arr_ti.set_subtype(kTINYINT);
      arr_ti.set_size(ids->size() * sizeof(int64_t));
      geoargs.push_back(makeExpr<Analyzer::Constant>(arr_ti, false, id_exprs));
    }
    Datum lvl;
    lvl.intval = s2_covering.level;
    geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, lvl));
  }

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

  // EMPTY-literal fold (see is_empty_geo_literal): ST_DWithin/ST_DFullyWithin
  // against an EMPTY geometry are FALSE per PostGIS. Folded here — not in
  // translateBinaryGeoFunction — because this caller wraps the distance in a
  // numeric comparison and a folded bool would type-mismatch it.
  if (func_resolve(rex_function->getName(), "ST_DWithin"sv, "ST_DFullyWithin"sv) &&
      (is_empty_geo_literal(rex_function->getOperand(0)) ||
       is_empty_geo_literal(rex_function->getOperand(1)))) {
    Datum d;
    d.boolval = false;
    return makeExpr<Analyzer::Constant>(SQLTypeInfo(kBOOLEAN, /*not_null=*/false),
                                        /*is_null=*/false,
                                        d);
  }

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
