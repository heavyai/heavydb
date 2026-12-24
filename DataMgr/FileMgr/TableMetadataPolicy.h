/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace File_Namespace {

enum class TableMetadataPolicy : uint8_t { Pages, SidecarCache, SidecarOnly };

// Unlike an eligibility refusal, this requires the maintenance caller to close
// the manager and recover from the last durable epoch.
class TableMetadataRewriteError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

TableMetadataPolicy parse_table_metadata_policy(const std::string& name);
const char* table_metadata_policy_name(TableMetadataPolicy policy);

}  // namespace File_Namespace
