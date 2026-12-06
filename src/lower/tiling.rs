//! Bound materialized intermediates by tiling a parallel result dimension.
//! Dimensions are related by SSA values and structured indexing maps. Equal
//! numeric extents alone do not imply that two dimensions can be tiled together.
use super::{Node, Source, TensorSpec};

pub(super) struct Tiling {
    pub tensors: Vec<Option<usize>>,
    pub loops: Vec<Option<usize>>,
    pub extent: usize,
    pub chunk: usize,
}

struct Classes(Vec<usize>);
impl Classes {
    fn root(&mut self, mut x: usize) -> usize {
        while self.0[x] != x {
            self.0[x] = self.0[self.0[x]];
            x = self.0[x];
        }
        x
    }
    fn merge(&mut self, x: usize, y: usize) {
        let x = self.root(x);
        let y = self.root(y);
        self.0[x] = y;
    }
}

pub(super) fn last_uses(
    nodes: &[Node],
    tensors: &[TensorSpec],
    inputs: usize,
    output: usize,
) -> Vec<Vec<usize>> {
    let mut end = vec![0; tensors.len()];
    for (i, node) in nodes.iter().enumerate() {
        for &s in &node.outputs {
            end[s] = i;
        }
        for operand in node.loops.inputs.iter().chain(&node.loops.inits) {
            if let Source::Buffer(s) = operand.source {
                end[s] = i;
            }
        }
    }
    let mut release = vec![Vec::new(); nodes.len()];
    for (s, i) in end.into_iter().enumerate().skip(inputs) {
        if s != output {
            release[i].push(s);
        }
    }
    release
}

/// A parallel pointwise writer may consume an internal tensor's allocation at
/// its last use if every read of that tensor addresses the very element written.
pub(super) fn reuse(
    nodes: &[Node],
    tensors: &[TensorSpec],
    release: &[Vec<usize>],
    output: usize,
) -> Vec<Option<usize>> {
    nodes
        .iter()
        .zip(release)
        .map(|(node, dead)| {
            let [dst] = *node.outputs.as_slice() else {
                return None;
            };
            let lp = &node.loops;
            if dst == output || !lp.reduced.is_empty() {
                return None;
            }
            let accesses = || lp.inputs.iter().chain(&lp.inits);
            dead.iter().copied().find(|&src| {
                src != dst
                    && tensors[src].shape == tensors[dst].shape
                    && tensors[src].dtype == tensors[dst].dtype
                    && accesses().any(|a| a.source == Source::Buffer(src))
                    && accesses()
                        .filter(|a| a.source == Source::Buffer(src))
                        .all(|a| a.axes == lp.inits[0].axes)
            })
        })
        .collect()
}

fn peak(
    nodes: &[Node],
    tensors: &[TensorSpec],
    release: &[Vec<usize>],
    reuse: &[Option<usize>],
    output: usize,
    axis: &[Option<usize>],
    chunk: usize,
) -> Option<usize> {
    let bytes = |s: usize| {
        let t = &tensors[s];
        match axis.get(s).copied().flatten() {
            Some(a) => t.bytes() / t.shape[a] * chunk,
            None => t.bytes(),
        }
    };
    let mut live = 0usize;
    let mut max = 0;
    for ((node, release), alias) in nodes.iter().zip(release).zip(reuse) {
        for &s in &node.outputs {
            if s != output && alias.is_none() {
                live = live.checked_add(bytes(s))?;
            }
        }
        max = max.max(live);
        for &s in release {
            if Some(s) != *alias {
                live = live.checked_sub(bytes(s))?;
            }
        }
    }
    // Conservatively allow the tails of all aligned rows to survive through
    // buffer reuse. RHS packing is sequential, so only its largest allocation
    // is simultaneously live. A tile of the column dimension stays dense.
    let mut border = 0usize;
    let mut packed = 0;
    for node in nodes {
        if let Some(pad) = node.padding {
            let out = node.outputs[0];
            if axis.get(out).copied().flatten() != Some(pad.axis) {
                let (extra, rhs) =
                    pad.storage(bytes(out), bytes(pad.rhs) / tensors[pad.rhs].dtype.size())?;
                border = border.checked_add(extra)?;
                packed = packed.max(rhs);
            }
        }
    }
    max.checked_add(border)?.checked_add(packed)
}

/// Ok(None) means the untiled plan already fits. Err means no safe parallel
/// slice can make its intermediate working set fit.
pub(super) fn plan(
    nodes: &[Node],
    tensors: &[TensorSpec],
    release: &[Vec<usize>],
    reuse: &[Option<usize>],
    output: usize,
    budget: usize,
    alignment: usize,
) -> Result<Option<Tiling>, ()> {
    if peak(nodes, tensors, release, reuse, output, &[], 1).ok_or(())? <= budget {
        return Ok(None);
    }
    let mut ndim = 0;
    let offsets: Vec<_> = tensors
        .iter()
        .map(|t| {
            let n = ndim;
            ndim += t.shape.rank();
            n
        })
        .collect();
    let mut classes = Classes((0..ndim).collect());
    let mut node_axes = Vec::new();
    for node in nodes {
        let lp = &node.loops;
        let mut anchors = vec![None; lp.extents.len()];
        let mut bind = |slot: usize, axes: &[Option<usize>]| {
            for (physical, a) in axes.iter().enumerate() {
                if let Some(d) = a {
                    let id = offsets[slot] + physical;
                    if let Some(other) = anchors[*d] {
                        classes.merge(id, other)
                    } else {
                        anchors[*d] = Some(id)
                    }
                }
            }
        };
        for arg in lp.inputs.iter().chain(&lp.inits) {
            if let Source::Buffer(s) = arg.source {
                bind(s, &arg.axes);
            }
        }
        for (s, init) in node.outputs.iter().zip(&lp.inits) {
            bind(*s, &init.axes);
        }
        node_axes.push(anchors);
    }
    let roots: Vec<_> = (0..ndim).map(|i| classes.root(i)).collect();
    let mut best = None;
    for (physical, &extent) in tensors[output].shape.iter().enumerate() {
        if extent < 2 {
            continue;
        }
        let class = roots[offsets[output] + physical];
        let mut dims = Vec::new();
        for (t, &base) in tensors.iter().zip(&offsets) {
            let mut axes = (0..t.shape.rank()).filter(|i| roots[base + i] == class);
            let axis = axes.next();
            if axes.next().is_some() || axis.is_some_and(|d| t.shape[d] != extent) {
                break;
            }
            dims.push(axis);
        }
        if dims.len() != tensors.len() {
            continue;
        }
        let mut loops = Vec::new();
        for (node, anchors) in nodes.iter().zip(&node_axes) {
            let mut axes = anchors
                .iter()
                .enumerate()
                .filter_map(|(i, a)| a.filter(|&id| roots[id] == class).map(|_| i));
            let axis = axes.next();
            if axes.next().is_some() || axis.is_some_and(|d| node.loops.reduced.contains(&d)) {
                break;
            }
            loops.push(axis);
        }
        if loops.len() != nodes.len() {
            continue;
        }
        // Find the largest fitting slice. Its tail gets a separately verified
        // loop shape. Honor the alignment needed for the caller's output view.
        let mut low = 0;
        let mut high = extent;
        while low + 1 < high {
            let mid = low + (high - low) / 2;
            if peak(nodes, tensors, release, reuse, output, &dims, mid).ok_or(())? <= budget {
                low = mid;
            } else {
                high = mid;
            }
        }
        let stride = tensors[output].shape[physical + 1..]
            .iter()
            .product::<usize>()
            * tensors[output].dtype.size();
        let gcd = |mut a: usize, mut b: usize| {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        };
        let multiple = alignment.max(1) / gcd(alignment.max(1), stride);
        let chunk = (low / multiple) * multiple;
        if chunk == 0 {
            continue;
        }
        let count = extent.div_ceil(chunk);
        let repeated = nodes
            .iter()
            .zip(&loops)
            .filter(|(_, a)| a.is_none())
            .map(|(n, _)| n.loops.work())
            .sum::<u128>();
        // Favor a small number of dispatches and avoid recomputing entire
        // invariant producers. Keep the first output axis on exact ties.
        let cost = (repeated.saturating_mul((count - 1) as u128), count);
        if best.as_ref().is_none_or(|(prev, _)| cost < *prev) {
            best = Some((
                cost,
                Tiling {
                    tensors: dims,
                    loops,
                    extent,
                    chunk,
                },
            ));
        }
    }
    best.map(|(_, p)| Some(p)).ok_or(())
}
