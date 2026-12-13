/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "Shared/sqltypes.h"

class OGRGeometry;
class OGRCoordinateTransformation;

namespace Geospatial {

struct WkbView {
  uint8_t const* ptr_;
  size_t size_;
};

class GeoTypesError : public std::runtime_error {
 public:
  explicit GeoTypesError(const std::string& type, const int ogr_err)
      : std::runtime_error("Geo" + type +
                           " Error: " + GeoTypesError::OGRErrorToStr(ogr_err)) {}
  explicit GeoTypesError(const std::string& type, const std::string& err)
      : std::runtime_error("Geo" + type + " Error: " + err) {}

 private:
  static std::string OGRErrorToStr(const int ogr_err);
};

class GeoTypesFactory;

class GeoBase {
 public:
  GeoBase() : owns_geom_obj_(true) {}
  virtual ~GeoBase();

  std::string getWktString() const;
  std::string getGeoJSONString() const;
  bool getWkb(std::vector<uint8_t>&) const;
  uint8_t* getWkb(size_t& wkb_size) const;  // mallocs memory which must be freed
  enum class GeoType {
    kPOINT,
    kLINESTRING,
    kPOLYGON,
    kMULTIPOLYGON,
    kGEOMETRY,
    kGEOMETRYCOLLECTION,
    kMULTILINESTRING,
    kMULTIPOINT
  };
  enum class GeoOp {
    kPROJECTION = 0,
    kINTERSECTION = 1,
    kDIFFERENCE = 2,
    kUNION = 3,
    kBUFFER = 4,
    kISVALID = 5,
    kISEMPTY = 6,
    kEQUALS = 7,
    kCONCAVEHULL = 8,
    kCONVEXHULL = 9,
    kTOUCHES = 10,
    kCROSSES = 11,
    kOVERLAPS = 12,
    kCOVERS = 13,
    kCOVEREDBY = 14,
    kISSIMPLE = 15,
    kISRING = 16,
    kSYMDIFFERENCE = 17,
    kBOUNDARY = 18,
    kPOINTONSURFACE = 19,
    kENVELOPE = 20,
    kEXTERIORRING = 21,
    kINTERIORRINGN = 22,
    kSIMPLIFY = 23,
    kSIMPLIFYPRESERVETOPOLOGY = 24,
    kROTATE = 25,
    kSNAPTOGRID = 26,
    kEXPAND = 27,
    kTRANSLATE = 28,
    kSCALE = 29,
    kAFFINE = 30,
    kRELATE = 31,
    kMAKEVALID = 32,
    kUNARYUNION = 33,
    kLINEMERGE = 34,
    kPOLYGONIZE = 35,
    kSNAP = 36,
    kLINEINTERPOLATEPOINT = 37,
    kGEOMETRYN = 38,
    kCOLLECTIONEXTRACT = 39,
    kLINELOCATEPOINT = 40,
    kREVERSE = 41,
    kCOLLECT = 42,
    kMAKEENVELOPE = 43
  };
  virtual GeoType getType() const = 0;
  const OGRGeometry* getOGRGeometry() const { return geom_; }

  int32_t getBestPlanarSRID() const;
  bool transform(int32_t srid0, int32_t srid1);
  bool transform(SQLTypeInfo& ti);
  static std::shared_ptr<OGRCoordinateTransformation> getTransformation(int32_t srid0,
                                                                        int32_t srid1);

  virtual bool operator==(const GeoBase& other) const;

  bool isEmpty() const;

  std::unique_ptr<GeoBase> run(GeoOp op, const GeoBase& other) const;
  std::unique_ptr<GeoBase> optimized_run(GeoOp op, const GeoBase& other) const;
  std::unique_ptr<GeoBase> run(GeoOp op, double param) const;
  bool run(GeoOp op) const;

  virtual std::unique_ptr<GeoBase> clone() const = 0;

 protected:
  GeoBase(OGRGeometry* geom, const bool owns_geom_obj)
      : geom_(geom), owns_geom_obj_(owns_geom_obj) {}
  OGRGeometry* geom_ = nullptr;
  bool owns_geom_obj_;

  static int createFromWktString(const std::string& wkt, OGRGeometry** geom);
  static int createFromWkbView(OGRGeometry** geom, WkbView const);

  friend class GeoTypesFactory;
};

class GeoPoint : public GeoBase {
 public:
  GeoPoint(const std::vector<double>& coords);
  GeoPoint(const std::string& wkt);

  void getColumns(std::vector<double>& coords) const;
  GeoType getType() const final { return GeoType::kPOINT; }

  std::unique_ptr<GeoBase> clone() const override;

 protected:
  GeoPoint(OGRGeometry* geom, const bool owns_geom_obj) : GeoBase(geom, owns_geom_obj) {}

  friend class GeoTypesFactory;
};

class GeoMultiPoint : public GeoBase {
 public:
  GeoMultiPoint(const std::vector<double>& coords);
  GeoMultiPoint(const std::string& wkt);

  void getColumns(std::vector<double>& coords, std::vector<double>& bounds) const;
  GeoType getType() const final { return GeoType::kMULTIPOINT; }

  std::unique_ptr<GeoBase> clone() const final;

 protected:
  GeoMultiPoint(OGRGeometry* geom, const bool owns_geom_obj)
      : GeoBase(geom, owns_geom_obj) {}

  friend class GeoTypesFactory;
};

class GeoLineString : public GeoBase {
 public:
  GeoLineString(const std::vector<double>& coords);
  GeoLineString(const std::string& wkt);

  void getColumns(std::vector<double>& coords, std::vector<double>& bounds) const;
  GeoType getType() const final { return GeoType::kLINESTRING; }

  std::unique_ptr<GeoBase> clone() const final;

 protected:
  GeoLineString(OGRGeometry* geom, const bool owns_geom_obj)
      : GeoBase(geom, owns_geom_obj) {}

  friend class GeoTypesFactory;
};

class GeoMultiLineString : public GeoBase {
 public:
  GeoMultiLineString(const std::vector<double>& coords,
                     const std::vector<int32_t>& linestring_sizes);
  GeoMultiLineString(const std::string& wkt);

  void getColumns(std::vector<double>& coords,
                  std::vector<int32_t>& linestring_sizes,
                  std::vector<double>& bounds) const;
  GeoType getType() const final { return GeoType::kMULTILINESTRING; }

  std::unique_ptr<GeoBase> clone() const final;

 protected:
  GeoMultiLineString(OGRGeometry* geom, const bool owns_geom_obj)
      : GeoBase(geom, owns_geom_obj) {}

  friend class GeoTypesFactory;
};

class GeoPolygon : public GeoBase {
 public:
  GeoPolygon(const std::vector<double>& coords, const std::vector<int32_t>& ring_sizes);
  GeoPolygon(const std::string& wkt);

  void getColumns(std::vector<double>& coords,
                  std::vector<int32_t>& ring_sizes,
                  std::vector<double>& bounds) const;
  GeoType getType() const final { return GeoType::kPOLYGON; }

  int32_t getNumInteriorRings() const;

  std::unique_ptr<GeoBase> clone() const final;

 protected:
  GeoPolygon(OGRGeometry* geom, const bool owns_geom_obj)
      : GeoBase(geom, owns_geom_obj) {}

  friend class GeoTypesFactory;
};

class GeoMultiPolygon : public GeoBase {
 public:
  GeoMultiPolygon(const std::vector<double>& coords,
                  const std::vector<int32_t>& ring_sizes,
                  const std::vector<int32_t>& poly_rings);
  GeoMultiPolygon(const std::string& wkt);

  void getColumns(std::vector<double>& coords,
                  std::vector<int32_t>& ring_sizes,
                  std::vector<int32_t>& poly_rings,
                  std::vector<double>& bounds) const;
  GeoType getType() const final { return GeoType::kMULTIPOLYGON; }

  std::unique_ptr<GeoBase> clone() const final;

 protected:
  GeoMultiPolygon(OGRGeometry* geom, const bool owns_geom_obj)
      : GeoBase(geom, owns_geom_obj) {}

  friend class GeoTypesFactory;
};

// TODO: with addition of MULTILINESTING and generic GEOMETRY, GEOMETRYCOLLECTION types
// need to rename poly-specific ring_sizes and poly_rings arrays and columns to meta
// names. First meta layer above the coords: meta1 array will contain component sizes
//   - for MULTILINESTRING it will hold linestring sizes
//   - for POLYGON and MULTIPOLYGON it will hold ring sizes
// Second meta layer above the coords: meta2 array will contain larger component sizes
//   - for MULTIPOLYGON it will hold poly sizes in terms of rings (ring counts)
// Thrid meta layer above the coords: meta3 array will contain geometry kinds
//   - for GEOMETRY it will hold the single geometry kind
//   - for GEOMETRYCOLLECTION it will hold geometry kinds included in the collection

class GeoGeometry : public GeoBase {
 public:
  GeoGeometry(const std::vector<double>& coords,
              const std::vector<int32_t>& ring_sizes,
              const std::vector<int32_t>& poly_rings,
              const std::vector<int32_t>& geo_kinds){};
  GeoGeometry(const std::string& wkt){};

  void getColumns(std::vector<double>& coords,
                  std::vector<int32_t>& ring_sizes,
                  std::vector<int32_t>& poly_rings,
                  std::vector<int32_t>& geo_kinds,
                  std::vector<double>& bounds) const {};
  GeoType getType() const final { return GeoType::kGEOMETRY; }

  std::unique_ptr<GeoBase> clone() const final;

 protected:
  GeoGeometry(OGRGeometry* geom, const bool owns_geom_obj)
      : GeoBase(geom, owns_geom_obj) {
    if (!isEmpty()) {
      throw GeoTypesError("GeoTypesFactory", "Non-empty GEOMETRY");
    }
  }

  friend class GeoTypesFactory;
};

class GeoGeometryCollection : public GeoBase {
 public:
  GeoGeometryCollection(const std::vector<double>& coords,
                        const std::vector<int32_t>& ring_sizes,
                        const std::vector<int32_t>& poly_rings,
                        const std::vector<int32_t>& geo_kinds){};
  GeoGeometryCollection(const std::string& wkt);

  void getColumns(std::vector<double>& coords,
                  std::vector<int32_t>& ring_sizes,
                  std::vector<int32_t>& poly_rings,
                  std::vector<int32_t>& geo_kinds,
                  std::vector<double>& bounds) const {};
  GeoType getType() const final { return GeoType::kGEOMETRYCOLLECTION; }

  std::unique_ptr<GeoBase> clone() const final;

 protected:
  GeoGeometryCollection(OGRGeometry* geom, const bool owns_geom_obj)
      : GeoBase(geom, owns_geom_obj) {
    if (!isEmpty()) {
      throw GeoTypesError("GeoTypesFactory", "Non-empty GEOMETRYCOLLECTION");
    }
  }

  friend class GeoTypesFactory;
};

class GeoTypesFactory {
 public:
  static OGRGeometry* createOGRGeometry(const std::string& wkt_or_wkb_hex,
                                        const bool validate_with_geos_if_available);

  static std::unique_ptr<GeoBase> createGeoType(
      const std::string& wkt_or_wkb_hex,
      const bool validate_with_geos_if_available);
  static std::unique_ptr<GeoBase> createGeoType(
      const WkbView,
      const bool validate_with_geos_if_available);
  static std::unique_ptr<GeoBase> createGeoType(
      OGRGeometry* geom,
      const bool validate_with_geos_if_available);

  static bool getGeoColumns(const std::string& wkt_or_wkb_hex,
                            SQLTypeInfo& ti,
                            std::vector<double>& coords,
                            std::vector<double>& bounds,
                            std::vector<int>& ring_sizes,
                            std::vector<int>& poly_rings,
                            const bool validate_with_geos_if_available);

  static bool getGeoColumns(const std::vector<uint8_t>& wkb,
                            SQLTypeInfo& ti,
                            std::vector<double>& coords,
                            std::vector<double>& bounds,
                            std::vector<int>& ring_sizes,
                            std::vector<int>& poly_rings,
                            const bool validate_with_geos_if_available);

  static bool getGeoColumns(OGRGeometry* geom,
                            SQLTypeInfo& ti,
                            std::vector<double>& coords,
                            std::vector<double>& bounds,
                            std::vector<int>& ring_sizes,
                            std::vector<int>& poly_rings,
                            const bool validate_with_geos_if_available);

  template <typename VectorType>
  static bool getGeoColumns(const VectorType* wkt_or_wkb_hex_column,
                            SQLTypeInfo& ti,
                            std::vector<std::vector<double>>& coords_column,
                            std::vector<std::vector<double>>& bounds_column,
                            std::vector<std::vector<int>>& ring_sizes_column,
                            std::vector<std::vector<int>>& poly_rings_column,
                            const bool validate_with_geos_if_available);

  static void getNullGeoColumns(SQLTypeInfo& ti,
                                std::vector<double>& coords,
                                std::vector<double>& bounds,
                                std::vector<int>& ring_sizes,
                                std::vector<int>& poly_rings);

 private:
  static std::unique_ptr<Geospatial::GeoBase> createGeoTypeImpl(
      OGRGeometry* geom,
      const bool owns_geom_obj = true);
  static void getGeoColumnsImpl(const std::unique_ptr<GeoBase>& geospatial_base,
                                SQLTypeInfo& ti,
                                std::vector<double>& coords,
                                std::vector<double>& bounds,
                                std::vector<int>& ring_sizes,
                                std::vector<int>& poly_rings);
};

}  // namespace Geospatial
