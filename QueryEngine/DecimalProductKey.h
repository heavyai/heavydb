/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <optional>
#include <string_view>

namespace decimal_product_ir {
enum class KeyPart { Bits127To96, Bits95To64, Bits63To32, Bits31To0 };

inline std::optional<KeyPart> keyPart(std::string_view name) {
  if (name == "$DECIMAL_PRODUCT_KEY_3") {
    return KeyPart::Bits127To96;
  } else if (name == "$DECIMAL_PRODUCT_KEY_2") {
    return KeyPart::Bits95To64;
  } else if (name == "$DECIMAL_PRODUCT_KEY_1") {
    return KeyPart::Bits63To32;
  } else if (name == "$DECIMAL_PRODUCT_KEY_0") {
    return KeyPart::Bits31To0;
  }
  return std::nullopt;
}
}  // namespace decimal_product_ir
