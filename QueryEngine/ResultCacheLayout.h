/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

class RelAlgNode;

// A DAG hash does not encode terminal wide-decimal lowering or caller capability.
bool has_context_dependent_decimal_output(const RelAlgNode* node);
