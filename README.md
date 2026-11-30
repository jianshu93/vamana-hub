# vamana-hub

`vamana-hub` is a Rust library for measuring query-traffic hubs and the
existing hub-highway subgraph of a committed static Vamana graph. It is designed
for experiments inspired by the Hub Highway Hypothesis, not for changing Vamana
construction or ordinary ANN search.

The crate uses the opt-in `rust_diskann::DiskANN::search_with_trace` API. The
default Vamana builder, on-disk format, and `search` / `search_with_dists`
paths are unchanged. A trace records:

- the entry point;
- nodes whose query distance was first evaluated (`discovered`);
- nodes whose adjacency row was actually expanded (`expanded`);
- the graph edge that first discovered each non-entry node.

By default, hubs are nodes in the inclusive top 1% of entry-excluded expansion
counts. Excluding the entry is important: a conventional Vamana search begins
at the medoid, so counting it would manufacture one access per query and turn
the medoid into a trivial false hub.

After identifying hubs, the library scans the immutable Vamana adjacency rows:
an existing directed edge whose source and target are both hubs is a highway
edge. An optional second traced query pass counts first-discovery flow on those
edges. The report also includes static in-degree, which is useful as a cheap
candidate-hub diagnostic but is deliberately not the default hub definition.
The highway summary additionally reports the hub-to-hub edge fraction, the
non-hub-to-hub background fraction, and their ratio as an enrichment statistic.

## Fashion-MNIST experiment

Download the standard ANN-Benchmarks data to this crate directory, then run:

```bash
curl -LO http://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5
cargo run --release --example fashion_mnist -- \
  --data fashion-mnist-784-euclidean.hdf5 \
  --index fashion-vamana.db \
  --output fashion-vamana-hubs.json \
  --threads 16
```

The example builds a Vamana graph with `R=48`, construction beam `128`, and
`alpha=1.2` if the index is absent. It then traces the 10,000 Fashion-MNIST test
queries with beam `384`, reports the top traffic hubs and highway enrichment,
and writes all node metrics plus highway edges to JSON.

Useful variations:

```bash
# Use only 1,000 queries for a quick iteration.
cargo run --release --example fashion_mnist -- --queries 1000

# Score first distance evaluations rather than actual graph expansions.
cargo run --release --example fashion_mnist -- --discovered-score

# Deliberately include the fixed medoid entry, to quantify the entry-point bias.
cargo run --release --example fashion_mnist -- --include-entry-point
```

## Library use

```rust,no_run
use anndists::dist::DistL2;
use rust_diskann::DiskANN;
use vamana_hub::{HubConfig, analyze, write_json};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let index = DiskANN::<f32, DistL2>::open_index_with("index.db", DistL2)?;
let queries: Vec<Vec<f32>> = vec![vec![0.0; index.dim]];
let report = analyze(&index, &queries, HubConfig::default())?;
write_json("vamana-hubs.json", &report)?;
# Ok(()) }
```

`analyze` is parallel across queries through Rayon. Each worker keeps local
counter arrays, then the arrays are reduced, so the tracing pass needs no shared
node-level locks. The adjacency scan is read-only and does not change the
memory-mapped graph.

## Interpretation

A high hub-to-hub edge fraction alone does not prove a global highway. In
clustered genome data, local cluster medoids can be hubs without bridging other
clusters. Compare the hub-to-hub fraction to non-hub-to-hub connectivity, inspect
the directed highway edges and their measured flow, and repeat with held-out
genome queries and cluster-stratified entry points before drawing a global
navigability conclusion.
