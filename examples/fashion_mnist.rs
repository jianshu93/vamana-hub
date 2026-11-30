use anndists::dist::DistL2;
use clap::Parser;
use hdf5::File;
use rayon::ThreadPoolBuilder;
use rust_diskann::{DiskANN, DiskAnnParams};
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;
use vamana_hub::{HubConfig, HubScore, analyze, write_json};

/// Reproduce a hub-highway analysis on the ANN-Benchmarks Fashion-MNIST data.
#[derive(Debug, Parser)]
#[command(author, version, about)]
struct Args {
    /// ANN-Benchmarks Fashion-MNIST HDF5 file.
    #[arg(long, default_value = "fashion-mnist-784-euclidean.hdf5")]
    data: PathBuf,

    /// Static Vamana index path; it is built if absent.
    #[arg(long, default_value = "fashion-vamana.db")]
    index: PathBuf,

    /// JSON report written by the hub analysis.
    #[arg(long, default_value = "fashion-vamana-hubs.json")]
    output: PathBuf,

    /// Rebuild the index even when --index already exists.
    #[arg(long)]
    rebuild: bool,

    /// Limit the number of Fashion-MNIST test queries; all 10,000 are used by default.
    #[arg(long)]
    queries: Option<usize>,

    /// Rayon worker threads. Omit to use Rayon defaults.
    #[arg(long)]
    threads: Option<usize>,

    #[arg(long, default_value_t = 48)]
    max_degree: usize,

    #[arg(long, default_value_t = 128)]
    build_beam: usize,

    #[arg(long, default_value_t = 1.2)]
    alpha: f32,

    #[arg(long, default_value_t = 1)]
    extra_seeds: usize,

    #[arg(long, default_value_t = 384)]
    search_beam: usize,

    #[arg(long, default_value_t = 99.0)]
    hub_percentile: f64,

    /// Use every first distance evaluation instead of only frontier expansions.
    #[arg(long)]
    discovered_score: bool,

    /// Keep the medoid entry point in traffic scores. Disabled by default to
    /// avoid treating the fixed Vamana seed as a trivial hub.
    #[arg(long)]
    include_entry_point: bool,

    /// Skip the second pass that counts first-discovery flow on hub-to-hub edges.
    #[arg(long)]
    no_highway_flow: bool,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    if let Some(threads) = args.threads {
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()?;
    }
    if !args.data.is_file() {
        return Err(format!(
            "Fashion-MNIST HDF5 data file does not exist: {}",
            args.data.display()
        )
        .into());
    }

    let file = File::open(&args.data)?;
    let train = load_matrix(&file, "train")?;
    let test = load_matrix(&file, "test")?;
    let query_count = args.queries.unwrap_or(test.len()).min(test.len());
    let queries = &test[..query_count];
    println!(
        "Fashion-MNIST: train={} dim={} queries={}",
        train.len(),
        train.first().map_or(0, Vec::len),
        queries.len()
    );

    let index = if args.rebuild || !args.index.exists() {
        println!(
            "Building Vamana: R={} build_beam={} alpha={} extra_seeds={}",
            args.max_degree, args.build_beam, args.alpha, args.extra_seeds
        );
        let started = Instant::now();
        let index = DiskANN::<f32, DistL2>::build_index_with_params(
            &train,
            DistL2,
            args.index.to_str().ok_or("index path is not valid UTF-8")?,
            DiskAnnParams {
                max_degree: args.max_degree,
                build_beam_width: args.build_beam,
                alpha: args.alpha,
                extra_seeds: args.extra_seeds,
            },
        )?;
        println!("Built in {:.3}s", started.elapsed().as_secs_f64());
        index
    } else {
        println!("Opening static Vamana index: {}", args.index.display());
        DiskANN::<f32, DistL2>::open_index_with(
            args.index.to_str().ok_or("index path is not valid UTF-8")?,
            DistL2,
        )?
    };

    let config = HubConfig {
        k: 10,
        beam_width: args.search_beam,
        hub_percentile: args.hub_percentile,
        score: if args.discovered_score {
            HubScore::Discovered
        } else {
            HubScore::Expanded
        },
        exclude_entry_point: !args.include_entry_point,
        measure_highway_flow: !args.no_highway_flow,
    };
    let started = Instant::now();
    let report = analyze(&index, queries, config)?;
    write_json(&args.output, &report)?;

    println!(
        "Hub analysis complete in {:.3}s: hubs={} threshold={} entry={} mean_expanded={:.2}",
        started.elapsed().as_secs_f64(),
        report.hubs.len(),
        report.hub_score_threshold,
        report.entry_point,
        report.query_summary.mean_expanded_nodes,
    );
    println!(
        "Highway: hub fraction={:.4}, hub->hub={}/{} ({:.4}), nonhub->hub={}/{} ({:.4}), enrichment={:.2}x, first-discovery flow={}",
        report.highway_summary.hub_node_fraction,
        report.highway_summary.hub_to_hub_edges,
        report.highway_summary.hub_outgoing_edges,
        report.highway_summary.hub_to_hub_fraction,
        report.highway_summary.non_hub_to_hub_edges,
        report.highway_summary.non_hub_outgoing_edges,
        report.highway_summary.non_hub_to_hub_fraction,
        report.highway_summary.hub_to_hub_enrichment,
        report.highway_summary.first_discovery_flow,
    );
    println!("Top traffic hubs (node, score, in-degree):");
    for hub in report.hubs.iter().take(20) {
        println!("{}\t{}\t{}", hub.node_id, hub.hub_score, hub.in_degree);
    }
    println!("Wrote {}", args.output.display());
    Ok(())
}

fn load_matrix(file: &File, name: &str) -> Result<Vec<Vec<f32>>, Box<dyn Error>> {
    let dataset = file.dataset(name)?;
    let matrix = dataset.read_2d::<f32>()?;
    Ok(matrix.outer_iter().map(|row| row.to_vec()).collect())
}
