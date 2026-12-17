// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[allow(dead_code, unused_imports)]
pub mod model {
    include!(concat!(env!("OUT_DIR"), "/heavydb.rs"));
}

#[cfg(feature = "cpp")]
#[allow(unused, clippy::all)]
mod bridge {
    include!(concat!(env!("OUT_DIR"), "/bridge_mod.rs"));
}
