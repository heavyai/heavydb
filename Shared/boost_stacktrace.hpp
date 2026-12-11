/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef BOOST_STACKTRACE_H
#define BOOST_STACKTRACE_H

#if defined(__APPLE__) && !defined(BOOST_STACKTRACE_GNU_SOURCE_NOT_REQUIRED)
#define BOOST_STACKTRACE_GNU_SOURCE_NOT_REQUIRED 1
#endif
#include <boost/stacktrace.hpp>

#endif  // BOOST_STACKTRACE_H
