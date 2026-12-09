/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>

namespace bbox_tuning {

enum class Candidate { Current, Previous, TryLargerBins };

struct Estimate {
  std::size_t bytes;
  double keys_per_bin;
};

inline Candidate chooseCandidate(const Estimate current,
                                 const std::size_t budget,
                                 const Estimate* previous) {
  const bool previous_fits = previous && previous->bytes <= budget;
  if (current.bytes > budget) {
    return previous_fits ? Candidate::Previous : Candidate::TryLargerBins;
  }
  // Larger bins can be denser. An over-budget predecessor is not a fallback.
  return previous_fits && current.keys_per_bin > previous->keys_per_bin
             ? Candidate::Previous
             : Candidate::Current;
}

}  // namespace bbox_tuning
