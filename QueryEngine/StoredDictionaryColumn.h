/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

struct ColumnDescriptor;
struct TableDescriptor;

// A physical text marker is a property of the source encoder, not its statistics.
bool column_stores_dictionary_empty_marker(const TableDescriptor& table,
                                           const ColumnDescriptor& column);
