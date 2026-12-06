//! Discover and compile coupled row reductions from Burn through native Linalg and CubeCL.

mod fuser;
mod linalg;
mod lower;
mod operation_ir_to_linalg;

// Share numerical comparisons and device selection with the Burn integration matrix.
#[cfg(test)]
#[allow(
    dead_code,
    reason = "Library tests share the matrix tolerance and device helpers."
)]
#[path = "../tests/utils.rs"]
mod utils;

use std::sync::atomic::{AtomicU64, Ordering};

pub use burn_cubecl::fusion::RegistryError;

/// Register the Neptune fusion provider before Burn starts a fusion stream.
pub fn install() -> Result<(), RegistryError> {
    fuser::install()
}

pub(crate) static FUSED_CALLS: AtomicU64 = AtomicU64::new(0);
static LOOP_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static REDUCE_CALLS: AtomicU64 = AtomicU64::new(0);
static MATMUL_CALLS: AtomicU64 = AtomicU64::new(0);
pub(crate) static FALLBACK_CALLS: AtomicU64 = AtomicU64::new(0);

/// Burn regions completed by Neptune and regions replayed by Burn, counted once per region.
#[derive(Debug, Clone, Copy, Default, Eq, PartialEq)]
pub struct Stats {
    pub fused_regions: u64,
    pub fallback: u64,
    /// Generated loop kernels submitted by the generic lowerer.
    pub loop_dispatches: u64,
    /// Library matmul submissions (the library chooses its GPU schedule).
    pub matmul_calls: u64,
    /// Library reduction submissions, including numerical range checks.
    pub reduce_calls: u64,
}

/// Read process-wide dispatch counters without resetting them.
pub fn stats() -> Stats {
    Stats {
        fused_regions: FUSED_CALLS.load(Ordering::Relaxed),
        fallback: FALLBACK_CALLS.load(Ordering::Relaxed),
        loop_dispatches: LOOP_DISPATCHES.load(Ordering::Relaxed),
        matmul_calls: MATMUL_CALLS.load(Ordering::Relaxed),
        reduce_calls: REDUCE_CALLS.load(Ordering::Relaxed),
    }
}

pub(crate) fn record_dispatch(name: &'static str) {
    match name {
        "neptune_linalg_loops"
        | "neptune_linalg_plane_reduce"
        | "neptune_linalg_map_maxabs"
        | "neptune_linalg_group_reduce" => {
            LOOP_DISPATCHES.fetch_add(1, Ordering::Relaxed);
        }
        "cubek.reduce.maxabs" => {
            REDUCE_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        "cubecl.matmul" | "cubecl.matmul.aligned_columns" => {
            MATMUL_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        _ => {}
    }
    if std::env::var_os("NEPTUNE_TRACE_DISPATCH").is_some() {
        eprintln!("[neptune dispatch] {name}");
    }
}

fn record_ir(stage: &str, function: &linalg::LinalgIr) {
    if dump_ir_enabled() {
        write_ir(stage, &function.to_string());
    }
}
fn dump_ir_enabled() -> bool {
    std::env::var_os("NEPTUNE_DUMP_IR").is_some_and(|v| v == "1")
        || std::env::var_os("NEPTUNE_DUMP_DIR").is_some()
}
fn write_ir(stage: &str, text: &str) {
    let stderr = std::env::var_os("NEPTUNE_DUMP_IR").is_some_and(|v| v == "1");
    let dir = std::env::var_os("NEPTUNE_DUMP_DIR");
    if stderr {
        eprintln!("[neptune {stage}]\n{text}");
    }
    if let Some(dir) = dir {
        let path = std::path::Path::new(&dir).join(format!("{stage}.ir"));
        if let Err(error) = std::fs::create_dir_all(dir).and_then(|_| std::fs::write(&path, text)) {
            eprintln!("Could not write {}: {error}", path.display());
        }
    }
}
