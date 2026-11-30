//! Query-traffic analysis for static Vamana / DiskANN graphs.
//!
//! The crate does not modify graph construction, adjacency, or the ordinary
//! search path. It invokes the opt-in [`rust_diskann::DiskANN::search_with_trace`]
//! API to measure which nodes are discovered and expanded by a query workload,
//! then identifies traffic hubs and existing hub-to-hub highway edges.

use anndists::prelude::Distance;
use rayon::prelude::*;
use rust_diskann::{DiskANN, DiskAnnError, SearchTrace};
use serde::Serialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use thiserror::Error;

/// Which query-traffic signal defines a hub.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HubScore {
    /// Count nodes whose adjacency rows were actually expanded.
    Expanded,
    /// Count nodes whose query distance was evaluated for the first time.
    Discovered,
}

/// Parameters for an offline hub-highway analysis.
#[derive(Clone, Debug, Serialize)]
pub struct HubConfig {
    /// Number of nearest neighbors requested during each traced search.
    pub k: usize,
    /// Beam width used for each traced Vamana search.
    pub beam_width: usize,
    /// Inclusive percentile threshold used to label traffic hubs, in `(0, 100]`.
    pub hub_percentile: f64,
    /// Query-traffic quantity used to rank nodes.
    pub score: HubScore,
    /// Exclude every query's initial entry point from its traffic counts.
    ///
    /// This is enabled by default because Vamana's medoid is the ordinary
    /// search seed and otherwise receives one artificial access per query.
    pub exclude_entry_point: bool,
    /// Run a second traced pass to count first-discovery flow on hub-to-hub
    /// edges. Disabling it still identifies the existing highway subgraph.
    pub measure_highway_flow: bool,
}

impl Default for HubConfig {
    fn default() -> Self {
        Self {
            k: 10,
            beam_width: 256,
            hub_percentile: 99.0,
            score: HubScore::Expanded,
            exclude_entry_point: true,
            measure_highway_flow: true,
        }
    }
}

/// Per-node structural and workload measurements.
#[derive(Clone, Debug, Serialize)]
pub struct NodeMetrics {
    pub node_id: u32,
    /// Queries for which this node was the configured entry point.
    pub entry_count: u64,
    /// Number of traced searches that first discovered this node.
    pub discovered_count: u64,
    /// Number of traced searches that expanded this node's outgoing row.
    pub expanded_count: u64,
    /// Selected hub score after optional entry-point exclusion.
    pub hub_score: u64,
    /// Static directed graph in-degree, computed from all adjacency rows.
    pub in_degree: u64,
    pub is_hub: bool,
}

/// A traffic hub selected from the node metrics.
#[derive(Clone, Debug, Serialize)]
pub struct HubNode {
    pub node_id: u32,
    pub hub_score: u64,
    pub expanded_count: u64,
    pub discovered_count: u64,
    pub in_degree: u64,
}

/// An existing Vamana edge whose endpoints are both traffic hubs.
#[derive(Clone, Debug, Serialize)]
pub struct HighwayEdge {
    pub source: u32,
    pub target: u32,
    /// Times this directed edge first discovered its target in the optional
    /// second traced query pass.
    pub first_discovery_flow: u64,
}

/// Aggregate properties of the directed hub-highway subgraph.
#[derive(Clone, Debug, Serialize)]
pub struct HighwaySummary {
    /// Fraction of all graph nodes labelled as traffic hubs. Ties at the
    /// percentile threshold are retained.
    pub hub_node_fraction: f64,
    pub total_graph_edges: u64,
    pub hub_outgoing_edges: u64,
    pub non_hub_outgoing_edges: u64,
    pub hub_to_hub_edges: u64,
    pub non_hub_to_hub_edges: u64,
    pub hub_to_hub_fraction: f64,
    pub non_hub_to_hub_fraction: f64,
    /// `hub_to_hub_fraction / non_hub_to_hub_fraction`, or zero when the
    /// background fraction is zero.
    pub hub_to_hub_enrichment: f64,
    pub first_discovery_flow: u64,
}

/// Work performed by the traced query workload.
#[derive(Clone, Debug, Serialize)]
pub struct QuerySummary {
    pub queries: usize,
    pub mean_discovered_nodes: f64,
    pub mean_expanded_nodes: f64,
}

/// Complete output of a hub-highway analysis.
#[derive(Clone, Debug, Serialize)]
pub struct HubReport {
    pub config: HubConfig,
    pub index_nodes: usize,
    pub entry_point: u32,
    pub hub_score_threshold: u64,
    pub query_summary: QuerySummary,
    /// One record for every Vamana node, in node-ID order.
    pub nodes: Vec<NodeMetrics>,
    /// Hub records sorted by descending traffic score, then node ID.
    pub hubs: Vec<HubNode>,
    /// Existing directed `hub -> hub` edges, sorted by observed flow.
    pub highway_edges: Vec<HighwayEdge>,
    pub highway_summary: HighwaySummary,
}

/// Failures raised before or during an offline analysis.
#[derive(Debug, Error)]
pub enum HubError {
    #[error("the query workload is empty")]
    EmptyQueries,
    #[error("hub percentile must be in (0, 100], got {0}")]
    InvalidPercentile(f64),
    #[error("hub analysis requires a committed static index; commit the update session first")]
    DynamicIndex,
    #[error(transparent)]
    DiskAnn(#[from] DiskAnnError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

#[derive(Debug)]
struct VisitAccumulator {
    entry_counts: Vec<u64>,
    discovered_counts: Vec<u64>,
    expanded_counts: Vec<u64>,
    total_discovered: u64,
    total_expanded: u64,
}

impl VisitAccumulator {
    fn new(node_count: usize) -> Self {
        Self {
            entry_counts: vec![0; node_count],
            discovered_counts: vec![0; node_count],
            expanded_counts: vec![0; node_count],
            total_discovered: 0,
            total_expanded: 0,
        }
    }

    fn record(&mut self, trace: &SearchTrace, exclude_entry_point: bool) {
        let entry = trace.entry_point as usize;
        if entry < self.entry_counts.len() {
            self.entry_counts[entry] += 1;
        }
        for &node in &trace.discovered_nodes {
            if exclude_entry_point && node == trace.entry_point {
                continue;
            }
            if let Some(count) = self.discovered_counts.get_mut(node as usize) {
                *count += 1;
                self.total_discovered += 1;
            }
        }
        for &node in &trace.expanded_nodes {
            if exclude_entry_point && node == trace.entry_point {
                continue;
            }
            if let Some(count) = self.expanded_counts.get_mut(node as usize) {
                *count += 1;
                self.total_expanded += 1;
            }
        }
    }

    fn merge(mut self, other: Self) -> Self {
        for (left, right) in self.entry_counts.iter_mut().zip(other.entry_counts) {
            *left += right;
        }
        for (left, right) in self
            .discovered_counts
            .iter_mut()
            .zip(other.discovered_counts)
        {
            *left += right;
        }
        for (left, right) in self.expanded_counts.iter_mut().zip(other.expanded_counts) {
            *left += right;
        }
        self.total_discovered += other.total_discovered;
        self.total_expanded += other.total_expanded;
        self
    }
}

/// Analyze traffic hubs and existing hub-highway edges in a committed Vamana
/// graph using a supplied query workload.
///
/// The graph itself is never changed. Searches run in parallel through Rayon;
/// each worker keeps thread-local counters and they are reduced after the query
/// pass, so no per-node locks occur in the hot traversal loop.
pub fn analyze<T, D>(
    index: &DiskANN<T, D>,
    queries: &[Vec<T>],
    config: HubConfig,
) -> Result<HubReport, HubError>
where
    T: bytemuck::Pod + Copy + Send + Sync + 'static,
    D: Distance<T> + Send + Sync + Copy + Clone + 'static,
{
    validate_config(&config)?;
    if queries.is_empty() {
        return Err(HubError::EmptyQueries);
    }
    if index.is_updating() {
        return Err(HubError::DynamicIndex);
    }
    let node_count = index.num_vectors;
    let visits = queries
        .par_iter()
        .fold(
            || VisitAccumulator::new(node_count),
            |mut accumulator, query| {
                let result = index.search_with_trace(query, config.k, config.beam_width);
                accumulator.record(&result.trace, config.exclude_entry_point);
                accumulator
            },
        )
        .reduce(
            || VisitAccumulator::new(node_count),
            VisitAccumulator::merge,
        );

    let hub_scores = match config.score {
        HubScore::Expanded => &visits.expanded_counts,
        HubScore::Discovered => &visits.discovered_counts,
    };
    let threshold = percentile_threshold(hub_scores, config.hub_percentile);
    let hub_mask = hub_scores
        .iter()
        .map(|score| *score > 0 && *score >= threshold)
        .collect::<Vec<_>>();
    let in_degrees = collect_in_degrees(index)?;
    let hub_flow = if config.measure_highway_flow {
        collect_hub_discovery_flow(index, queries, &config, &hub_mask)
    } else {
        HashMap::new()
    };
    let (mut highway_edges, highway_summary) = collect_highway_edges(index, &hub_mask, &hub_flow)?;
    highway_edges.sort_by(|left, right| {
        right
            .first_discovery_flow
            .cmp(&left.first_discovery_flow)
            .then_with(|| left.source.cmp(&right.source))
            .then_with(|| left.target.cmp(&right.target))
    });

    let nodes = (0..node_count)
        .map(|node| NodeMetrics {
            node_id: node as u32,
            entry_count: visits.entry_counts[node],
            discovered_count: visits.discovered_counts[node],
            expanded_count: visits.expanded_counts[node],
            hub_score: hub_scores[node],
            in_degree: in_degrees[node],
            is_hub: hub_mask[node],
        })
        .collect::<Vec<_>>();
    let mut hubs = nodes
        .iter()
        .filter(|node| node.is_hub)
        .map(|node| HubNode {
            node_id: node.node_id,
            hub_score: node.hub_score,
            expanded_count: node.expanded_count,
            discovered_count: node.discovered_count,
            in_degree: node.in_degree,
        })
        .collect::<Vec<_>>();
    hubs.sort_by(|left, right| {
        right
            .hub_score
            .cmp(&left.hub_score)
            .then_with(|| left.node_id.cmp(&right.node_id))
    });

    Ok(HubReport {
        config,
        index_nodes: node_count,
        entry_point: index.entry_point_id(),
        hub_score_threshold: threshold,
        query_summary: QuerySummary {
            queries: queries.len(),
            mean_discovered_nodes: visits.total_discovered as f64 / queries.len() as f64,
            mean_expanded_nodes: visits.total_expanded as f64 / queries.len() as f64,
        },
        nodes,
        hubs,
        highway_edges,
        highway_summary,
    })
}

/// Serialize a complete analysis report as human-readable JSON.
pub fn write_json(path: impl AsRef<Path>, report: &HubReport) -> Result<(), HubError> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, report)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}

fn validate_config(config: &HubConfig) -> Result<(), HubError> {
    if !(config.hub_percentile > 0.0 && config.hub_percentile <= 100.0) {
        return Err(HubError::InvalidPercentile(config.hub_percentile));
    }
    Ok(())
}

fn percentile_threshold(scores: &[u64], percentile: f64) -> u64 {
    let mut sorted = scores.to_vec();
    sorted.sort_unstable();
    let rank = ((percentile / 100.0) * (sorted.len().saturating_sub(1) as f64)).ceil() as usize;
    sorted[rank.min(sorted.len().saturating_sub(1))]
}

fn collect_in_degrees<T, D>(index: &DiskANN<T, D>) -> Result<Vec<u64>, HubError>
where
    T: bytemuck::Pod + Copy + Send + Sync + 'static,
    D: Distance<T> + Send + Sync + Copy + Clone + 'static,
{
    let mut in_degrees = vec![0_u64; index.num_vectors];
    for source in 0..index.num_vectors as u32 {
        for target in index.out_neighbors(source)? {
            if let Some(in_degree) = in_degrees.get_mut(target as usize) {
                *in_degree += 1;
            }
        }
    }
    Ok(in_degrees)
}

fn collect_hub_discovery_flow<T, D>(
    index: &DiskANN<T, D>,
    queries: &[Vec<T>],
    config: &HubConfig,
    hub_mask: &[bool],
) -> HashMap<u64, u64>
where
    T: bytemuck::Pod + Copy + Send + Sync + 'static,
    D: Distance<T> + Send + Sync + Copy + Clone + 'static,
{
    queries
        .par_iter()
        .fold(HashMap::new, |mut counts, query| {
            let trace = index
                .search_with_trace(query, config.k, config.beam_width)
                .trace;
            for (source, target) in trace.first_discovery_edges {
                if hub_mask.get(source as usize).copied().unwrap_or(false)
                    && hub_mask.get(target as usize).copied().unwrap_or(false)
                {
                    *counts.entry(edge_key(source, target)).or_insert(0) += 1;
                }
            }
            counts
        })
        .reduce(HashMap::new, |mut left, right| {
            for (edge, count) in right {
                *left.entry(edge).or_insert(0) += count;
            }
            left
        })
}

fn collect_highway_edges<T, D>(
    index: &DiskANN<T, D>,
    hub_mask: &[bool],
    flow: &HashMap<u64, u64>,
) -> Result<(Vec<HighwayEdge>, HighwaySummary), HubError>
where
    T: bytemuck::Pod + Copy + Send + Sync + 'static,
    D: Distance<T> + Send + Sync + Copy + Clone + 'static,
{
    let mut edges = Vec::new();
    let mut total_graph_edges = 0_u64;
    let mut hub_outgoing_edges = 0_u64;
    let mut non_hub_outgoing_edges = 0_u64;
    let mut hub_to_hub_edges = 0_u64;
    let mut non_hub_to_hub_edges = 0_u64;

    for source in 0..index.num_vectors as u32 {
        let source_is_hub = hub_mask[source as usize];
        for target in index.out_neighbors(source)? {
            total_graph_edges += 1;
            let target_is_hub = hub_mask.get(target as usize).copied().unwrap_or(false);
            if source_is_hub {
                hub_outgoing_edges += 1;
                if target_is_hub {
                    hub_to_hub_edges += 1;
                    edges.push(HighwayEdge {
                        source,
                        target,
                        first_discovery_flow: flow
                            .get(&edge_key(source, target))
                            .copied()
                            .unwrap_or(0),
                    });
                }
            } else {
                non_hub_outgoing_edges += 1;
                if target_is_hub {
                    non_hub_to_hub_edges += 1;
                }
            }
        }
    }

    let first_discovery_flow = edges.iter().map(|edge| edge.first_discovery_flow).sum();
    let hub_to_hub_fraction = fraction(hub_to_hub_edges, hub_outgoing_edges);
    let non_hub_to_hub_fraction = fraction(non_hub_to_hub_edges, non_hub_outgoing_edges);
    let hub_to_hub_enrichment = if non_hub_to_hub_fraction == 0.0 {
        0.0
    } else {
        hub_to_hub_fraction / non_hub_to_hub_fraction
    };
    Ok((
        edges,
        HighwaySummary {
            hub_node_fraction: hub_mask.iter().filter(|is_hub| **is_hub).count() as f64
                / index.num_vectors as f64,
            total_graph_edges,
            hub_outgoing_edges,
            non_hub_outgoing_edges,
            hub_to_hub_edges,
            non_hub_to_hub_edges,
            hub_to_hub_fraction,
            non_hub_to_hub_fraction,
            hub_to_hub_enrichment,
            first_discovery_flow,
        },
    ))
}

fn edge_key(source: u32, target: u32) -> u64 {
    ((source as u64) << 32) | target as u64
}

fn fraction(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

#[cfg(test)]
mod tests {
    use super::{HubConfig, analyze};
    use anndists::dist::DistL2;
    use rust_diskann::{DiskANN, DiskAnnParams};
    use std::collections::HashSet;
    use std::fs;

    #[test]
    fn static_analysis_collects_traffic_and_only_reports_real_highway_edges() {
        let path = std::env::temp_dir().join(format!(
            "vamana-hub-static-analysis-{}.db",
            std::process::id()
        ));
        let vectors = (0..48)
            .map(|id| {
                let cluster = if id < 24 { 0.0 } else { 10.0 };
                vec![cluster + (id % 6) as f32 * 0.1, (id / 6) as f32 * 0.1]
            })
            .collect::<Vec<_>>();
        let index = DiskANN::<f32, DistL2>::build_index_with_params(
            &vectors,
            DistL2,
            path.to_str().unwrap(),
            DiskAnnParams {
                max_degree: 12,
                build_beam_width: 32,
                alpha: 1.2,
                extra_seeds: 1,
            },
        )
        .unwrap();
        let report = analyze(
            &index,
            &vectors,
            HubConfig {
                hub_percentile: 90.0,
                ..HubConfig::default()
            },
        )
        .unwrap();

        assert_eq!(report.index_nodes, vectors.len());
        assert_eq!(report.query_summary.queries, vectors.len());
        assert_eq!(report.nodes.len(), vectors.len());
        assert!(!report.hubs.is_empty());
        let entry = index.entry_point_id() as usize;
        assert_eq!(report.nodes[entry].entry_count, vectors.len() as u64);
        assert_eq!(report.nodes[entry].hub_score, 0);
        let hubs = report
            .hubs
            .iter()
            .map(|hub| hub.node_id)
            .collect::<HashSet<_>>();
        for edge in &report.highway_edges {
            assert!(hubs.contains(&edge.source));
            assert!(hubs.contains(&edge.target));
            assert!(
                index
                    .out_neighbors(edge.source)
                    .unwrap()
                    .contains(&edge.target)
            );
        }
        fs::remove_file(path).unwrap();
    }
}
