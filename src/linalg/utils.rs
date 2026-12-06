use pliron_linalg::pliron_mlir_builtin::attributes::{AffineExpr, AffineMap};

pub fn dims_map(rank: usize, dims: impl IntoIterator<Item = usize>) -> AffineMap {
    AffineMap {
        dimensions: rank,
        symbols: 0,
        results: dims.into_iter().map(AffineExpr::dimension).collect(),
    }
}
