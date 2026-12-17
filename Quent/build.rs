// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use quent_instrumentation_build::{EventOptions, Options, generate};
use quent_schema_codegen_cpp as cpp;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=model.yaml");
    println!("cargo:rerun-if-changed=Telemetry.cpp");
    println!("cargo:rerun-if-changed=Telemetry.h");
    println!("cargo:rerun-if-changed=Resources.h");
    println!("cargo:rerun-if-changed=ResourceSampler.h");
    println!("cargo:rerun-if-changed=ResourceCapture.h");
    println!("cargo:rerun-if-changed=revision.txt");
    let parsed = quent_yaml::parse_from_file("model.yaml")?;
    for warning in parsed.warnings {
        println!("cargo:warning={warning}");
    }
    generate(
        &parsed.schema,
        &Options {
            events: EventOptions {
                serde: true,
                ..Default::default()
            },
            ..Default::default()
        },
    )?;

    if std::env::var_os("CARGO_FEATURE_CPP").is_none() {
        return Ok(());
    }
    let options = cpp::Options {
        crate_name: env!("CARGO_PKG_NAME").to_owned(),
        instrumentation_path: "crate::model".to_owned(),
        exporters: cpp::Exporters {
            ndjson: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let files = cpp::emit(&parsed.schema, &options)?;
    let bridges = cpp::write_bridge_files(&files, &options)?;
    let mut build = cxx_build::bridges(bridges);
    let include = cpp::stage_cxx_headers(&options)?;
    let revision = std::fs::read_to_string("revision.txt").unwrap_or_else(|_| "unknown".into());
    let revision = format!("{:?}", revision.trim());
    build
        .include(include)
        .file("Telemetry.cpp")
        .define("HEAVYDB_ENABLE_QUENT", "1")
        .define("HEAVYDB_QUENT_REVISION", revision.as_str())
        .std("c++20")
        .compile("heavydb_quent_bridge");
    Ok(())
}
