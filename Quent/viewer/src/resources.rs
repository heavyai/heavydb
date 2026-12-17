// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, path::Path};

use heavydb_quent::model::{
    ByteChannelEvent, CpuActivityEvent, GpuActivityEvent, HeavyDb, MemoryGaugeEvent,
    ObservedDeviceEvent, PageFaultCounterEvent,
};
use quent_analyzer::{
    AnalyzerResult, Entity,
    resource::{CapacityDecl, CapacityValue, ResourceTypeDecl, Usage},
    timeline::binned::resource::ResourceTimelineBuilder,
};
use quent_events::{Event, EventModel, EventPayload};
use quent_query_engine_analyzer::{QueryEngineModel, ui::UiAnalyzer};
use quent_query_engine_server::error::ServerResult;
use quent_query_engine_ui as qe;
use quent_simulator_analyzer::SimulatorUiAnalyzer;
use quent_simulator_store::SimulatorEvent;
use quent_time::span::SpanUnixNanoSec;
use quent_ui::{
    FsmTypeSelection, Resource, ResourceGroup, ResourceGroupNode, ResourceGroupTypeDecl,
    ResourceTree,
    entities::request::{EntityListRequest, EntityScope},
    quantity::{PrefixSystem, QuantitySpec},
    timeline::{
        categorical::CategoricalTimelineRequest,
        request::{
            BulkChunkedTimelineRequest, BulkTimelineRequest, SingleTimelineRequest, TimelineRequest,
        },
        response::{
            BulkChunkedTimelinesResponse, BulkTimelinesResponse, BulkTimelinesResponseEntry,
            ResourceTimeline, ResourceTimelineBinned, SingleTimelineResponse,
        },
    },
};
use serde::de::DeserializeOwned;
use uuid::Uuid;

const DEVICE_GROUP: &str = "observed_device";

pub(super) enum TraceEvent {
    Query(Box<SimulatorEvent>),
    Declaration(SeriesDeclaration),
    Device(Device),
    Interval(Interval),
}

pub(super) struct Device {
    worker: Uuid,
    name: String,
}

#[derive(Clone, Copy)]
enum Capacity {
    Memory,
    Cpu,
    Gpu,
    Bytes,
    Faults,
}

impl Capacity {
    fn name(self) -> &'static str {
        match self {
            Self::Memory | Self::Bytes => "bytes",
            Self::Cpu => "millicores",
            Self::Gpu => "percent",
            Self::Faults => "faults",
        }
    }

    fn is_rate(self) -> bool {
        matches!(self, Self::Bytes | Self::Faults)
    }
}

pub(super) struct SeriesDeclaration {
    parent: Uuid,
    name: String,
    type_name: String,
    capacity: Capacity,
}

pub(super) struct Interval {
    span: SpanUnixNanoSec,
    value: CapacityValue,
    request: Option<Uuid>,
    operator: Option<Uuid>,
    point_transfer: bool,
}

impl Interval {
    fn new(capacity: Capacity, amount: u64, start: u64, end: u64) -> Option<Self> {
        let span = SpanUnixNanoSec::try_new(start, end).ok()?;
        (span.duration() > 0).then(|| Self {
            span,
            value: CapacityValue::new(capacity.name(), amount),
            request: None,
            operator: None,
            point_transfer: false,
        })
    }
}

// Quent bins both held capacity and work done over a time range. The wrapper
// supplies the actual resource ID, time range and capacity from the capture.
struct ResourceUse<'a> {
    id: Uuid,
    interval: &'a Interval,
}

impl<'a> Usage<'a> for ResourceUse<'a> {
    fn entity_id(&self) -> Uuid {
        self.id
    }

    fn resource_id(&self) -> Uuid {
        self.id
    }

    fn capacities(&self) -> impl Iterator<Item = &'a CapacityValue> {
        std::iter::once(&self.interval.value)
    }

    fn span(&self) -> SpanUnixNanoSec {
        self.interval.span
    }
}

fn read_stream<P: EventPayload + DeserializeOwned + 'static>(
    context: &Path,
    events: &mut Vec<Event<TraceEvent>>,
    convert: impl Fn(Event<P>) -> Option<TraceEvent>,
) -> ServerResult<()> {
    if context.join(P::NAME).is_dir() {
        super::read::<P>(context, |event| {
            let (id, timestamp) = (event.id, event.timestamp);
            if let Some(data) = convert(event) {
                events.push(Event::new(id, timestamp, data));
            }
        })?;
    }
    Ok(())
}

pub(super) fn read_resources(
    context: &Path,
    events: &mut Vec<Event<TraceEvent>>,
) -> ServerResult<()> {
    read_stream(context, events, |event: Event<ObservedDeviceEvent>| {
        let ObservedDeviceEvent::Declaration {
            worker_id,
            instance_name,
            ..
        } = event.data;
        Some(TraceEvent::Device(Device {
            worker: worker_id.target,
            name: instance_name,
        }))
    })?;

    // Every stream is decoded with the instrumentation generator's event types.
    macro_rules! read_series {
        ($event:ident, $capacity:ident, $field:ident $(, $extra:pat => |$stamp:ident| $convert:expr)?) => {
            read_stream(context, events, |event: Event<$event>| {
                match event.data {
                    $event::Declaration { device_id, instance_name, series_type, .. } =>
                        Some(TraceEvent::Declaration(SeriesDeclaration {
                            parent: device_id.target,
                            name: instance_name,
                            type_name: format!("heavydb_{series_type}"),
                            capacity: Capacity::$capacity,
                        })),
                    $event::Observed { $field, start_ns, end_ns } =>
                        Interval::new(Capacity::$capacity, $field, start_ns, end_ns)
                            .map(TraceEvent::Interval),
                    $($extra => { let $stamp = event.timestamp; $convert },)?
                }
            })?;
        };
    }
    read_series!(MemoryGaugeEvent, Memory, bytes);
    read_series!(CpuActivityEvent, Cpu, millicores);
    read_series!(GpuActivityEvent, Gpu, percent);
    read_series!(PageFaultCounterEvent, Faults, faults);
    read_series!(
        ByteChannelEvent, Bytes, bytes,
        ByteChannelEvent::Transferred { bytes, query_id, operator_id } => |timestamp| {
            // Keep the exact transfer timestamp. In the binner one nanosecond
            // gives the point mass to its bin, whose width sets the shown rate.
            Interval::new(Capacity::Bytes, bytes, timestamp, timestamp.saturating_add(1))
                .map(|mut interval| {
                    interval.request = query_id.map(|id| id.target);
                    interval.operator = operator_id.map(|id| id.target);
                    interval.point_transfer = true;
                    TraceEvent::Interval(interval)
                })
        }
    );
    Ok(())
}

#[derive(Default)]
struct Observations {
    devices: BTreeMap<Uuid, Device>,
    declarations: BTreeMap<Uuid, SeriesDeclaration>,
    intervals: BTreeMap<Uuid, Vec<Interval>>,
    types: BTreeMap<String, ResourceTypeDecl>,
}

fn attach_device(
    node: &mut ResourceTree<qe::EntityRef>,
    worker: Uuid,
    pending: &mut Option<ResourceTree<qe::EntityRef>>,
) {
    if let ResourceTree::ResourceGroup(group) = node {
        if matches!(group.id, qe::EntityRef::Worker(id) if id == worker) {
            group.children.extend(pending.take());
        } else {
            for child in &mut group.children {
                attach_device(child, worker, pending);
                if pending.is_none() {
                    break;
                }
            }
        }
    }
}

fn update_group_type(bundle: &mut qe::QueryBundle, group: &str, resources: &[String]) {
    let declaration = bundle
        .entities
        .resource_group_types
        .entry(group.into())
        .or_insert_with(|| ResourceGroupTypeDecl {
            name: group.into(),
            display_order: vec![FsmTypeSelection::All],
            contains_resource_types: Vec::new(),
        });
    for name in resources {
        if !declaration.contains_resource_types.contains(name) {
            declaration.contains_resource_types.push(name.clone());
        }
    }
}

impl Observations {
    fn insert(&mut self, event: Event<TraceEvent>) {
        match event.data {
            TraceEvent::Query(_) => unreachable!("query events are decoded separately"),
            TraceEvent::Device(device) => {
                self.devices.insert(event.id, device);
            }
            TraceEvent::Declaration(series) => {
                self.types
                    .entry(series.type_name.clone())
                    .or_insert_with(|| {
                        let capacity = series.capacity;
                        let capacity_decl = if capacity.is_rate() {
                            CapacityDecl::new_rate(capacity.name())
                        } else {
                            CapacityDecl::new_occupancy(capacity.name())
                        };
                        ResourceTypeDecl::new(series.type_name.clone(), [capacity_decl])
                    });
                self.declarations.insert(event.id, series);
            }
            TraceEvent::Interval(interval) => {
                self.intervals.entry(event.id).or_default().push(interval);
            }
        }
    }

    fn augment(&self, bundle: &mut qe::QueryBundle) {
        if self.devices.is_empty() {
            return;
        }
        for (name, symbol, label) in [
            ("millicores", "mCPU", "millicores"),
            ("percent", "%", "percent"),
            ("faults", "faults", "faults"),
        ] {
            bundle.quantity_specs.insert(
                name.into(),
                QuantitySpec {
                    symbol: symbol.into(),
                    singular: label.into(),
                    plural: label.into(),
                    occupancy_prefix: PrefixSystem::None,
                    rate_prefix: PrefixSystem::None,
                },
            );
        }

        for (&id, device) in &self.devices {
            if !bundle.entities.workers.contains_key(&device.worker) {
                continue;
            }
            let mut children = Vec::new();
            let mut type_names = Vec::new();
            for (&resource_id, series) in &self.declarations {
                if series.parent != id {
                    continue;
                }
                let type_name = &series.type_name;
                bundle
                    .entities
                    .resource_types
                    .entry(type_name.clone())
                    .or_insert_with(|| (&self.types[type_name]).into());
                bundle.entities.resources.insert(
                    resource_id,
                    Resource {
                        id: resource_id,
                        instance_name: series.name.clone(),
                        type_name: type_name.clone(),
                        parent_group_id: id,
                    },
                );
                type_names.push(type_name.clone());
                children.push(ResourceTree::Resource(qe::EntityRef::Resource(resource_id)));
            }
            if children.is_empty() {
                continue;
            }
            bundle.entities.resource_groups.insert(
                id,
                ResourceGroup {
                    id,
                    type_name: DEVICE_GROUP.into(),
                    instance_name: device.name.clone(),
                    parent_group_id: Some(device.worker),
                },
            );
            for group in [DEVICE_GROUP, "worker", "engine"] {
                update_group_type(bundle, group, &type_names);
            }
            let mut pending = Some(ResourceTree::ResourceGroup(ResourceGroupNode {
                id: qe::EntityRef::ResourceGroup(id),
                children,
            }));
            attach_device(&mut bundle.resource_tree, device.worker, &mut pending);
            if let Some(pending) = pending
                && let ResourceTree::ResourceGroup(root) = &mut bundle.resource_tree
            {
                root.children
                    .push(ResourceTree::ResourceGroup(ResourceGroupNode {
                        id: qe::EntityRef::Worker(device.worker),
                        children: vec![pending],
                    }));
            }
        }
    }

    fn measures(&self, request: &TimelineRequest<qe::OperatorFilter>) -> bool {
        match request {
            TimelineRequest::Resource(req) => self.declarations.contains_key(&req.resource_id),
            TimelineRequest::ResourceGroup(req) => self.types.contains_key(&req.resource_type_name),
        }
    }
}

pub(super) struct HeavyDbAnalyzer {
    base: SimulatorUiAnalyzer,
    resources: Observations,
}

impl HeavyDbAnalyzer {
    fn resource_timeline(
        &self,
        request: &TimelineRequest<qe::OperatorFilter>,
        query: Uuid,
    ) -> AnalyzerResult<SingleTimelineResponse> {
        let epoch = self.query_engine_model().query_epoch(query)?;
        let config = request.config().try_into_binned_span(epoch)?;
        let engine = self.base.model.engine()?.id();
        let (type_name, operators) = match request {
            TimelineRequest::Resource(req) => (
                self.resources.declarations[&req.resource_id]
                    .type_name
                    .as_str(),
                &req.application.operator_ids,
            ),
            TimelineRequest::ResourceGroup(req) => (
                req.resource_type_name.as_str(),
                &req.app_params.operator_ids,
            ),
        };
        let mut builder =
            ResourceTimelineBuilder::try_new(&self.resources.types[type_name], config, None)?;
        let mut gpu_count = 0;
        for (&id, series) in &self.resources.declarations {
            let Some(device) = self.resources.devices.get(&series.parent) else {
                continue;
            };
            let selected = match request {
                TimelineRequest::Resource(req) => id == req.resource_id,
                TimelineRequest::ResourceGroup(req) => {
                    series.type_name == type_name
                        && [series.parent, device.worker, engine].contains(&req.resource_group_id)
                }
            };
            if !selected {
                continue;
            }
            gpu_count += usize::from(matches!(series.capacity, Capacity::Gpu));
            if let Some(intervals) = self.resources.intervals.get(&id) {
                for interval in intervals {
                    if !interval.span.intersects(&config.span)
                        || interval.request.is_some_and(|id| id != query)
                        || (interval.point_transfer
                            && !operators.is_empty()
                            && !interval.operator.is_some_and(|id| operators.contains(&id)))
                    {
                        continue;
                    }
                    builder.try_push(&ResourceUse { id, interval })?;
                }
            }
        }
        let mut result = builder.build();
        // A device reports percent of its own capacity. The grouped view
        // shows average activity across its measured GPUs.
        if gpu_count > 1
            && let Some(values) = result.data.get_mut("percent")
        {
            for value in values {
                *value /= gpu_count as f64;
            }
        }
        let config = config.try_to_secs_relative(epoch)?;
        Ok(SingleTimelineResponse {
            config,
            data: ResourceTimeline::Binned(ResourceTimelineBinned {
                config,
                capacities_values: result
                    .data
                    .into_iter()
                    .map(|(name, bins)| (name.into(), bins))
                    .collect(),
                long_fsms: Vec::new(),
            }),
        })
    }

    fn entry(
        &self,
        request: &TimelineRequest<qe::OperatorFilter>,
        query: Uuid,
    ) -> BulkTimelinesResponseEntry {
        match self.resource_timeline(request, query) {
            Ok(timeline) => BulkTimelinesResponseEntry::Ok {
                config: timeline.config,
                message: String::new(),
                data: timeline.data,
            },
            Err(error) => BulkTimelinesResponseEntry::Error {
                message: error.to_string(),
            },
        }
    }
}

impl UiAnalyzer for HeavyDbAnalyzer {
    type Event = TraceEvent;

    fn try_new(
        engine_id: Uuid,
        events: impl Iterator<Item = Event<TraceEvent>>,
    ) -> AnalyzerResult<Self> {
        let mut resources = Observations::default();
        let query = events.filter_map(|event| match event.data {
            TraceEvent::Query(base) => Some(Event::new(event.id, event.timestamp, *base)),
            _ => {
                resources.insert(event);
                None
            }
        });
        let base = SimulatorUiAnalyzer::try_new(engine_id, query)?;
        for intervals in resources.intervals.values_mut() {
            intervals.sort_unstable_by_key(|interval| interval.span.start());
        }
        Ok(Self { base, resources })
    }

    fn extract_engine(
        engine_id: Uuid,
        events: impl Iterator<Item = Event<TraceEvent>>,
    ) -> AnalyzerResult<qe::Engine> {
        SimulatorUiAnalyzer::extract_engine(
            engine_id,
            events.filter_map(|event| match event.data {
                TraceEvent::Query(base) => Some(Event::new(event.id, event.timestamp, *base)),
                _ => None,
            }),
        )
    }

    fn engine_initial_group_by_attribute() -> Option<String> {
        SimulatorUiAnalyzer::engine_initial_group_by_attribute()
    }

    fn query_initial_group_by_attribute(&self) -> Option<String> {
        self.base.query_initial_group_by_attribute()
    }

    fn query_engine_model(&self) -> &impl QueryEngineModel {
        self.base.query_engine_model()
    }

    fn query_bundle(&self, query_id: Uuid) -> AnalyzerResult<qe::QueryBundle> {
        let mut bundle = self.base.query_bundle(query_id)?;
        self.resources.augment(&mut bundle);
        bundle.schema = HeavyDb::schema();
        Ok(bundle)
    }

    fn list_entities(
        &self,
        request: EntityListRequest<qe::QueryFilter, qe::OperatorFilter>,
    ) -> AnalyzerResult<qe::EntityListResponse> {
        let measured = match request.entry.filter.scope.as_ref() {
            Some(EntityScope::Resource { resource_id }) => {
                self.resources.declarations.contains_key(resource_id)
            }
            Some(EntityScope::ResourceGroup {
                resource_type_name, ..
            }) => self.resources.types.contains_key(resource_type_name),
            None => false,
        };
        if measured {
            return Ok(qe::EntityListResponse {
                items: Vec::new(),
                total: 0,
            });
        }
        self.base.list_entities(request)
    }

    fn single_resource_timeline(
        &self,
        request: SingleTimelineRequest<qe::QueryFilter, qe::OperatorFilter>,
    ) -> AnalyzerResult<SingleTimelineResponse> {
        if self.resources.measures(&request.entry) {
            self.resource_timeline(&request.entry, request.app_params.query_id)
        } else {
            self.base.single_resource_timeline(request)
        }
    }

    fn bulk_resource_timeline(
        &self,
        mut request: BulkTimelineRequest<qe::QueryFilter, qe::OperatorFilter>,
    ) -> AnalyzerResult<BulkTimelinesResponse> {
        let mut measured = std::collections::HashMap::new();
        request.entries.retain(|key, entry| {
            if self.resources.measures(entry) {
                measured.insert(key.clone(), self.entry(entry, request.app_params.query_id));
                false
            } else {
                true
            }
        });
        let mut result = self.base.bulk_resource_timeline(request)?;
        result.entries.extend(measured);
        Ok(result)
    }

    fn bulk_chunked_resource_timeline(
        &self,
        mut request: BulkChunkedTimelineRequest<qe::QueryFilter, qe::OperatorFilter>,
    ) -> AnalyzerResult<BulkChunkedTimelinesResponse> {
        let mut measured = std::collections::HashMap::new();
        request.entries.retain(|key, entry| {
            if self.resources.measures(entry) {
                measured.insert(
                    key.clone(),
                    request
                        .configs
                        .iter()
                        .map(|&config| {
                            self.entry(
                                &entry.clone().with_config(config),
                                request.app_params.query_id,
                            )
                        })
                        .collect::<Vec<_>>(),
                );
                false
            } else {
                true
            }
        });
        let mut result = self.base.bulk_chunked_resource_timeline(request)?;
        result.entries.extend(measured);
        Ok(result)
    }

    fn data_flow_timeline(
        &self,
        request: CategoricalTimelineRequest<qe::QueryFilter>,
    ) -> AnalyzerResult<qe::DataFlowTimelineBinned> {
        self.base.data_flow_timeline(request)
    }
}
