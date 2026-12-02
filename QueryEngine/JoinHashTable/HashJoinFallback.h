/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "QueryEngine/JoinHashTable/HashJoin.h"

extern bool g_enable_hash_join_layout_fallback;

namespace hash_join {

inline bool retryPerfectAsBaseline(const std::exception& error,
                                   bool layout_fallback,
                                   bool has_size_hint) {
  if (dynamic_cast<const TooManyHashEntries*>(&error)) {
    // A sparse perfect range can still fit in a keyed table.
    return true;
  }
  if (!layout_fallback || dynamic_cast<const HashJoinOutOfMemory*>(&error)) {
    return false;
  }
  if (dynamic_cast<const JoinHashTableTooBig*>(&error)) {
    return !has_size_hint;
  }
  return dynamic_cast<const HashJoinFail*>(&error) != nullptr;
}

enum class QualifierFailure { Rethrow, RejectCandidate, RequestCpu };

inline QualifierFailure routeQualifierFailure(const std::exception& error,
                                              bool layout_fallback,
                                              bool has_size_hint,
                                              bool gpu,
                                              bool allow_cpu_retry) {
  if (dynamic_cast<const HashJoinOutOfMemory*>(&error)) {
    return layout_fallback && gpu && allow_cpu_retry ? QualifierFailure::RequestCpu
                                                     : QualifierFailure::RejectCandidate;
  }
  if (dynamic_cast<const JoinHashTableTooBig*>(&error) ||
      dynamic_cast<const TooManyHashEntries*>(&error)) {
    return layout_fallback && !has_size_hint ? QualifierFailure::RejectCandidate
                                             : QualifierFailure::Rethrow;
  }
  if (has_size_hint &&
      dynamic_cast<const TooBigHashTableForBoundingBoxIntersect*>(&error)) {
    return QualifierFailure::Rethrow;
  }
  return dynamic_cast<const HashJoinFail*>(&error) ? QualifierFailure::RejectCandidate
                                                   : QualifierFailure::Rethrow;
}

}  // namespace hash_join
