// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::HashSet,
    io,
    net::SocketAddr,
    path::{Path, PathBuf},
};

mod resources;

use nvtx_server::{NvtxImporterError, NvtxImporterResult, routes as nvtx_routes};
use quent_analyzer::context::{ContextInventory, index_contexts};
use quent_build_info::ArtifactInfo;
use quent_events::{Event, EventPayload};
use quent_io::{
    ImporterProvider,
    filesystem::{Format, importer},
};
use quent_nvtx_events::{NvtxEvent, NvtxEventAttributes, NvtxMessage};
use quent_query_engine_server::{analyzer_service_router_with_routes, error::ServerResult};
use quent_simulator_store as query_engine;
use resources::{HeavyDbAnalyzer, TraceEvent};
use serde::{Deserialize, de::DeserializeOwned};

fn read<P: EventPayload + DeserializeOwned + 'static>(
    context: &Path,
    mut consume: impl FnMut(Event<P>),
) -> ServerResult<()> {
    let stream = context.join(P::NAME);
    for file in stream.read_dir()? {
        let path = file?.path();
        if path.extension().is_some_and(|ext| ext == "ndjson") {
            let options = importer::Options {
                format: Format::Ndjson,
                path,
            };
            for event in options.create_importer()? {
                consume(event?);
            }
        }
    }
    Ok(())
}

fn inventory(context: &Path) -> ServerResult<ContextInventory> {
    let artifact = ArtifactInfo::read_sidecar(context)?;
    let mut inventory = ContextInventory::default();
    if artifact.model.name == "HeavyDB" {
        read::<query_engine::EngineEvent>(context, |event| {
            inventory.analysis_target_ids.insert(event.id);
        })?;
    }
    Ok(inventory)
}

fn load(context: &Path) -> ServerResult<Vec<Event<TraceEvent>>> {
    let mut events = Vec::new();
    // These streams use the same event payloads as the stock query-engine analyzer.
    // HeavyDB-only streams stay in the original artifact.
    macro_rules! read_streams {
        ($($payload:ident),+ $(,)?) => {$(
            read::<query_engine::$payload>(context, |event| {
                events.push(Event::new(event.id, event.timestamp, TraceEvent::Query(Box::new(event.data.into()))));
            })?;
        )+};
    }
    read_streams!(
        EngineEvent,
        WorkerEvent,
        QueryEvent,
        PlanEvent,
        OperatorEvent,
        PortEvent,
        TaskExecutorEvent,
        TaskExecutorThreadEvent
    );

    // The simulator analyzer requires allocation before a task can exit. HeavyDB
    // records abandoned queue entries without an allocation. Their operator statistics
    // and original task events remain available even though the UI omits those tasks.
    let mut allocated = HashSet::new();
    let mut tasks = Vec::new();
    read::<query_engine::TaskEvent>(context, |event| {
        if matches!(event.data, query_engine::TaskEvent::Allocating { .. }) {
            allocated.insert(event.id);
        }
        tasks.push(event);
    })?;
    events.extend(
        tasks
            .into_iter()
            .filter(|event| allocated.contains(&event.id))
            .map(|event| {
                Event::new(
                    event.id,
                    event.timestamp,
                    TraceEvent::Query(Box::new(event.data.into())),
                )
            }),
    );
    resources::read_resources(context, &mut events)?;
    Ok(events)
}

#[derive(Deserialize)]
enum ActivityEvent {
    Completed {
        instance_name: String,
        queued_at_ns: Option<u64>,
        started_at_ns: Option<u64>,
        finished_at_ns: u64,
        thread_id: u32,
    },
}

impl EventPayload for ActivityEvent {
    const NAME: &'static str = "Activity";
}

// Project typed HeavyDB activities onto Quent's existing range timeline.
// The capture itself stores Activity events. The query-engine analyzer only
// imports plan operators and their execution tasks.
fn load_activities(context: &Path) -> NvtxImporterResult<Option<Vec<Event<NvtxEvent>>>> {
    if !context.join(ActivityEvent::NAME).is_dir() {
        return Ok(None);
    }
    const PHASES: u64 = 1;
    const QUEUE_WAIT: u64 = 2;
    let mut events = Vec::new();
    let mut next_queue_range = 0;
    read::<ActivityEvent>(context, |event| {
        let ActivityEvent::Completed {
            instance_name,
            queued_at_ns,
            started_at_ns,
            finished_at_ns,
            thread_id,
        } = event.data;
        if events.is_empty() {
            let timestamp = queued_at_ns.or(started_at_ns).unwrap_or(finished_at_ns);
            for (domain, name) in [
                (PHASES, "HeavyDB phases"),
                (QUEUE_WAIT, "HeavyDB queue wait"),
            ] {
                events.push(Event::new(
                    event.id,
                    timestamp,
                    NvtxEvent::DomainCreate {
                        domain,
                        name: name.into(),
                    },
                ));
            }
        }
        let attributes = NvtxEventAttributes {
            message: Some(NvtxMessage::String(instance_name)),
            ..Default::default()
        };
        let dequeued_at_ns = started_at_ns.unwrap_or(finished_at_ns);
        if let Some(queued_at_ns) = queued_at_ns.filter(|time| *time < dequeued_at_ns) {
            next_queue_range += 1;
            events.push(Event::new(
                event.id,
                queued_at_ns,
                NvtxEvent::RangeStart {
                    domain: QUEUE_WAIT,
                    range_id: next_queue_range,
                    attributes: attributes.clone(),
                },
            ));
            events.push(Event::new(
                event.id,
                dequeued_at_ns,
                NvtxEvent::RangeEnd {
                    domain: QUEUE_WAIT,
                    range_id: next_queue_range,
                },
            ));
        }
        if let Some(started_at_ns) = started_at_ns.filter(|time| *time < finished_at_ns) {
            events.push(Event::new(
                event.id,
                started_at_ns,
                NvtxEvent::RangePush {
                    domain: PHASES,
                    thread_id,
                    attributes,
                },
            ));
            events.push(Event::new(
                event.id,
                finished_at_ns,
                NvtxEvent::RangePop {
                    domain: PHASES,
                    thread_id,
                },
            ));
        }
    })
    .map_err(NvtxImporterError::new)?;
    // Completed activities arrive in exit order, including nested ranges.
    // Put domain declarations before any reconstructed range.
    if events.len() >= 2 {
        let origin = events
            .iter()
            .map(|event| event.timestamp)
            .min()
            .unwrap_or(0);
        events[0].timestamp = origin.saturating_sub(1);
        events[1].timestamp = origin.saturating_sub(1);
    }
    Ok(Some(events))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(std::env::args_os().nth(1).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: heavydb-quent-viewer CAPTURE_DIR",
        )
    })?)
    .canonicalize()?;
    let address: SocketAddr = std::env::var("QUENT_ANALYZER_ADDRESS")
        .unwrap_or_else(|_| "127.0.0.1:8080".into())
        .parse()?;
    let import_root = root.clone();
    let importer = move |id| {
        let events = load(&import_root.join(format!("{id}")))?;
        Ok(Box::new(events.into_iter()) as Box<dyn Iterator<Item = _>>)
    };
    let activity_root = root.clone();
    let lister = move || index_contexts(&root, inventory);
    let router = analyzer_service_router_with_routes::<HeavyDbAnalyzer>(
        Box::new(importer),
        Box::new(lister),
        None,
        nvtx_routes(Box::new(move |id| {
            load_activities(&activity_root.join(id.to_string()))
        })),
    )?;
    let listener = tokio::net::TcpListener::bind(address).await?;
    eprintln!("Quent UI listening on http://{}", listener.local_addr()?);
    axum::serve(listener, router).await?;
    Ok(())
}
