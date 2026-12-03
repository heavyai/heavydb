/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include "Shared/funcannotations.h"

// NULL geometry input test shared by toWkb and the Geos_Wkb* entry points:
// varlen physical columns arrive as a null pointer (NULL array datum /
// undecodable flatbuffer slot), and fixed-size point coords arrive carrying
// the compress_null_point sentinel encoding. Host-side only — not exported
// to the JIT symbol table.
bool is_null_geo_input(int32_t type,
                       const int8_t* coords,
                       int64_t coords_size,
                       int32_t ic);

extern "C" RUNTIME_EXPORT NEVER_INLINE uint8_t* toWkb(
    size_t* wkb_size,
    int type,  // internal geometry type
    int8_t* coords,
    int64_t coords_size,
    int32_t* meta1,      // e.g. ring_sizes
    int64_t meta1_size,  // e.g. num_rings
    int32_t* meta2,      // e.g. rings (number of rings in each poly)
    int64_t meta2_size,  // e.g. num_polys
    int32_t ic,          // input compression
    int32_t srid_in,     // input srid
    int32_t srid_out,    // output srid
    int32_t* best_planar_srid_ptr);

extern "C" RUNTIME_EXPORT NEVER_INLINE bool fromWkb(const uint8_t* wkb_ptr,
                                                    const size_t wkb_size,
                                                    int* result_type,
                                                    int8_t** result_coords,
                                                    int64_t* result_coords_size,
                                                    int32_t** result_meta1,
                                                    int64_t* result_meta1_size,
                                                    int32_t** result_meta2,
                                                    int64_t* result_meta2_size,
                                                    int32_t result_srid_in,
                                                    int32_t result_srid_out,
                                                    int32_t* best_planar_srid_ptr,
                                                    int32_t declared_type);
