/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "DataMgr/MemoryLevel.h"
#include "Shared/DbObjectKeys.h"

extern bool g_enable_parallel_join_column_fetch;

inline bool can_fetch_join_columns_in_parallel(const shared::TableKey& key,
                                               Data_Namespace::MemoryLevel level) {
  // Temporary inputs may materialize a ResultSet; only parallelize physical uploads.
  return g_enable_parallel_join_column_fetch && level == Data_Namespace::GPU_LEVEL &&
         key.db_id > 0 && key.table_id > 0;
}
