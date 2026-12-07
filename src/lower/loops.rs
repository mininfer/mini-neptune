//! Derive the iteration domain and operand accesses from a structured operation.
//! A work item owns a parallel coordinate and folds its reduction axes in order.
mod group;
mod plane;
pub(super) use group::DependentReduction;
pub(super) use plane::{MapMaxAbs, PlaneReduction};

use super::{Literal, Source, builder::Cursor, dtype, scalar};
use crate::linalg::LinalgIr;
use cubecl_ir::pliron::value::Value as GpuValue;
use pliron_linalg::{
    attributes::IteratorType,
    ops::{GenericOp, ReduceOp},
    pliron::{
        basic_block::BasicBlock, context::Ptr, operation::Operation, r#type::Typed, value::Value,
    },
    pliron_mlir_builtin::{
        attributes::{AffineExpr, AffineMap},
        types::tensor_parts,
    },
};
use rustc_hash::FxHashMap;

#[derive(Clone, Debug)]
pub(super) struct Operand {
    pub(super) source: Source,
    pub(super) axes: Vec<Option<usize>>,
    dtype: burn_std::DType,
}

#[derive(Clone)]
pub(super) struct Loops {
    pub(super) range_guard: Option<super::contraction::RangeGuard>,
    pub(super) extents: Vec<usize>,
    parallel: Vec<usize>,
    pub(super) reduced: Vec<usize>,
    pub(super) inputs: Vec<Operand>,
    pub(super) inits: Vec<Operand>,
    pub(super) body: Option<Ptr<BasicBlock>>,
    singleton: Option<Ptr<BasicBlock>>,
    finish: Option<RowFinish>,
}

#[derive(Clone)]
struct RowFinish {
    body: Ptr<BasicBlock>,
    axes: Vec<Option<usize>>,
}

impl RowFinish {
    fn infer(fold: &Loops, map: &Loops) -> Option<Self> {
        let [out] = map.inits.as_slice() else {
            return None;
        };
        if fold.singleton.is_none()
            || !map.reduced.is_empty()
            || map.range_guard.is_some()
            || out.source != Source::Empty
            || out.dtype != burn_std::DType::F32
            || !out
                .axes
                .iter()
                .copied()
                .eq((0..map.extents.len()).map(Some))
            || map.inputs.len() != fold.inits.len()
        {
            return None;
        }
        // Read the whole state tuple at a single row, allowing keepdim axes.
        let access = &map.inputs.first()?.axes;
        if access.len() != fold.parallel.len()
            || map
                .inputs
                .iter()
                .enumerate()
                .any(|(i, v)| v.axes != *access || v.source != Source::Buffer(i))
        {
            return None;
        }
        let mut axes = vec![None; map.extents.len()];
        for (&axis, &index) in fold.parallel.iter().zip(access) {
            let i = index?;
            if axes[i].replace(axis).is_some() || map.extents[i] != fold.extents[axis] {
                return None;
            }
        }
        if axes
            .iter()
            .zip(&map.extents)
            .any(|(a, &n)| a.is_none() && n != 1)
        {
            return None;
        }
        Some(Self {
            body: map.body?,
            axes,
        })
    }
}

impl super::Dispatch {
    /// Only called for the final output, with no subsequent state users.
    pub(super) fn fuse_row_finish(&mut self, next: &Self) -> bool {
        if self.outputs != next.inputs
            || self.reuse_input.is_some()
            || next.reuse_input.is_some()
            || !matches!(self.schedule, super::Schedule::Scalar)
            || !matches!(next.schedule, super::Schedule::Scalar)
        {
            return false;
        }
        let Some(finish) = RowFinish::infer(&self.loops, &next.loops) else {
            return false;
        };
        std::sync::Arc::make_mut(&mut self.loops).finish = Some(finish);
        self.outputs.clone_from(&next.outputs);
        self.types.truncate(self.inputs.len());
        self.types.push(next.types[next.inputs.len()]);
        self.id = self
            .id
            .clone()
            .with_info(("row-finish", self.id.clone(), next.id.clone()));
        true
    }
}

pub(super) fn tensor_shape(p: &LinalgIr, value: Value) -> Option<Vec<usize>> {
    let (dims, element) = tensor_parts(&p.ctx, value.get_type(&p.ctx))?;
    let dtype = dtype(element)?;
    let dims: Vec<_> = dims
        .into_iter()
        .map(|n| usize::try_from(n).ok())
        .collect::<Option<_>>()?;
    let n = dims.iter().try_fold(1usize, |s, n| s.checked_mul(*n))?;
    (n > 0 && n <= u32::MAX as usize / dtype.size()).then_some(dims)
}

fn projection(map: &AffineMap, rank: usize) -> Option<Vec<Option<usize>>> {
    if map.dimensions != rank || map.symbols != 0 {
        return None;
    }
    map.results
        .iter()
        .map(|expr| {
            if *expr == AffineExpr::constant(0) {
                Some(None)
            } else {
                (0..rank)
                    .find(|&d| *expr == AffineExpr::dimension(d))
                    .map(Some)
            }
        })
        .collect()
}

impl Loops {
    pub(super) fn copy(shape: &[usize], source: Source, dtype: burn_std::DType) -> Self {
        let parallel: Vec<_> = (0..shape.len()).collect();
        Self {
            range_guard: None,
            singleton: None,
            finish: None,
            extents: shape.to_vec(),
            inits: vec![Operand {
                source,
                axes: parallel.iter().copied().map(Some).collect(),
                dtype,
            }],
            parallel,
            reduced: vec![],
            inputs: vec![],
            body: None,
        }
    }

    pub(super) fn inline_singleton(&mut self, lift: Self, slots: &[usize]) -> Option<()> {
        if !lift.reduced.is_empty()
            || self.reduced.is_empty()
            || self.extents != lift.extents
            || lift.inits.iter().any(|op| op.source != Source::Empty)
            || slots.len() != self.inits.len()
            || !self
                .inputs
                .iter()
                .map(|v| v.source)
                .eq(slots.iter().copied().map(Source::Buffer))
        {
            return None;
        }
        self.singleton = Some(lift.body?);
        self.inputs = lift.inputs;
        Some(())
    }

    pub(super) fn work(&self) -> u128 {
        self.parallel_count() as u128 * self.count(&self.reduced) as u128
    }
    pub(super) fn parallel_count(&self) -> usize {
        self.count(&self.parallel)
    }

    pub(super) fn from_op(
        p: &LinalgIr,
        ptr: Ptr<Operation>,
        values: &FxHashMap<Value, Source>,
    ) -> Option<Self> {
        let ctx = &p.ctx;
        if let Some(op) = Operation::get_op::<GenericOp>(ptr, ctx) {
            let inputs = op.inputs(ctx).ok()?;
            let inits = op.outputs(ctx).ok()?;
            let iters = op.iterator_types(ctx);
            let rank = iters.len();
            let maps = op.indexing_maps(ctx);
            let parallel: Vec<_> = iters
                .iter()
                .enumerate()
                .filter_map(|(i, k)| (*k == IteratorType::Parallel).then_some(i))
                .collect();
            let reduced: Vec<_> = iters
                .iter()
                .enumerate()
                .filter_map(|(i, k)| (*k == IteratorType::Reduction).then_some(i))
                .collect();
            if parallel.len() + reduced.len() != rank || maps.len() != inputs.len() + inits.len() {
                return None;
            }
            let mut extents = vec![None; rank];
            let mut operands = Vec::new();
            for (i, (v, map)) in inputs.iter().chain(&inits).zip(&maps).enumerate() {
                let dims = tensor_shape(p, *v)?;
                let axes = projection(map, rank)?;
                if axes.len() != dims.len() {
                    return None;
                }
                for (&axis, dim) in axes.iter().zip(dims) {
                    let Some(axis) = axis else {
                        if dim != 1 || i >= inputs.len() {
                            return None;
                        }
                        continue;
                    };
                    if extents[axis].replace(dim).is_some_and(|old| old != dim) {
                        return None;
                    }
                }
                if i >= inputs.len() {
                    let mut ordered = axes.iter().copied().collect::<Option<Vec<_>>>()?;
                    ordered.sort_unstable();
                    if ordered != parallel {
                        return None;
                    }
                }
                operands.push(Operand {
                    source: *values.get(v)?,
                    dtype: dtype(tensor_parts(ctx, v.get_type(ctx))?.1)?,
                    axes,
                });
            }
            let bound = op.body(ctx).ok()?;
            let extents = extents.into_iter().collect::<Option<Vec<_>>>()?;
            let outs = operands.split_off(inputs.len());
            return Self::finish(p, bound, extents, parallel, reduced, operands, outs);
        }
        let op = Operation::get_op::<ReduceOp>(ptr, ctx)?;
        let inputs = op.inputs(ctx);
        let inits = op.inits(ctx);
        let extents = tensor_shape(p, *inputs.first()?)?;
        let rank = extents.len();
        let reduced: Vec<_> = op
            .dimensions(ctx)
            .into_iter()
            .map(|d| usize::try_from(d).ok())
            .collect::<Option<_>>()?;
        if reduced.windows(2).any(|w| w[0] >= w[1]) || reduced.iter().any(|&d| d >= rank) {
            return None;
        }
        let parallel: Vec<_> = (0..rank).filter(|d| !reduced.contains(d)).collect();
        let out_shape: Vec<_> = parallel.iter().map(|&d| extents[d]).collect();
        let bind = |vals: Vec<Value>, shape: &[usize], axes: Vec<usize>| -> Option<Vec<Operand>> {
            vals.into_iter()
                .map(|v| {
                    if tensor_shape(p, v)?.as_slice() != shape {
                        return None;
                    }
                    Some(Operand {
                        source: *values.get(&v)?,
                        axes: axes.iter().copied().map(Some).collect(),
                        dtype: dtype(tensor_parts(ctx, v.get_type(ctx))?.1)?,
                    })
                })
                .collect()
        };
        let ins = bind(inputs, &extents, (0..rank).collect())?;
        let outs = bind(inits, &out_shape, parallel.clone())?;
        Self::finish(p, op.body(ctx).ok()?, extents, parallel, reduced, ins, outs)
    }
    fn finish(
        p: &LinalgIr,
        block: Ptr<BasicBlock>,
        extents: Vec<usize>,
        parallel: Vec<usize>,
        reduced: Vec<usize>,
        inputs: Vec<Operand>,
        inits: Vec<Operand>,
    ) -> Option<Self> {
        let n = inputs.len() + inits.len();
        let b = block.deref(&p.ctx);
        if b.arguments().count() != n
            || b.get_terminator(&p.ctx)?.deref(&p.ctx).get_num_operands() != inits.len()
        {
            return None;
        }
        for (arg, operand) in b.arguments().zip(inputs.iter().chain(&inits)) {
            if operand.source == Source::Empty && arg.is_used(&p.ctx) {
                return None;
            }
        }
        // A projected domain can exceed the size of every individual operand.
        // Both linear coordinate spaces must fit device index arithmetic.
        for axes in [&parallel, &reduced] {
            let count = axes
                .iter()
                .try_fold(1usize, |s, &d| s.checked_mul(extents[d]))?;
            if count > u32::MAX as usize / 4 {
                return None;
            }
        }
        Some(Self {
            range_guard: None,
            singleton: None,
            finish: None,
            extents,
            parallel,
            reduced,
            inputs,
            inits,
            body: Some(block),
        })
    }
    fn count(&self, axes: &[usize]) -> usize {
        axes.iter().map(|&d| self.extents[d]).product()
    }

    fn coordinates(
        &self,
        c: &mut Cursor<'_>,
        mut linear: GpuValue,
        axes: &[usize],
        coords: &mut [GpuValue],
    ) {
        for (i, &d) in axes.iter().enumerate().rev() {
            if i == 0 {
                coords[d] = linear;
            } else {
                let n = c.index(self.extents[d]);
                coords[d] = c.rem(linear, n);
                linear = c.div(linear, n);
            }
        }
    }
    fn offset(
        c: &mut Cursor<'_>,
        coords: &[GpuValue],
        axes: &[Option<usize>],
        slot: usize,
    ) -> GpuValue {
        let mut offset = c.index(0);
        for (physical_axis, axis) in axes.iter().enumerate() {
            if let Some(axis) = axis {
                let stride = c.stride(slot, physical_axis);
                let delta = c.mul(coords[*axis], stride);
                offset = c.add(offset, delta);
            }
        }
        offset
    }
    fn read(
        &self,
        c: &mut Cursor<'_>,
        op: &Operand,
        coords: &[GpuValue],
        buffers: &[GpuValue],
    ) -> GpuValue {
        match op.source {
            Source::Buffer(i) => {
                let off = Self::offset(c, coords, &op.axes, i);
                c.load_at(buffers[i], off)
            }
            Source::Splat(bits) => c.literal(bits),
            Source::Empty => c.literal(Literal {
                dtype: op.dtype,
                bits: 0,
            }), // Only admitted for unused destination arguments.
        }
    }
    fn guard_axes(&self, access: &[Option<usize>]) -> (Vec<usize>, Vec<usize>) {
        self.parallel
            .iter()
            .copied()
            .partition(|axis| access.contains(&Some(*axis)))
    }

    pub(super) fn worker_count(&self) -> usize {
        self.range_guard.as_ref().map_or_else(
            || self.parallel_count(),
            |g| {
                g.axes
                    .iter()
                    .map(|map| self.count(&self.guard_axes(map).0))
                    .max()
                    .unwrap()
            },
        )
    }

    // Hoist the range check out of the output dimensions on which its bound
    // is invariant. Each point belongs to the first unsafe projected range.
    pub(super) fn emit_guard(
        &self,
        p: &LinalgIr,
        c: &mut Cursor<'_>,
        first: GpuValue,
        stride: GpuValue,
        ins: &[GpuValue],
        outs: &[(GpuValue, usize)],
    ) -> Option<()> {
        let guard = self.range_guard.as_ref()?;
        let zero = c.index(0);
        let one = c.index(1);
        let limit = c.literal(guard.limit);
        let safe = |c: &mut Cursor<'_>, coords: &[GpuValue], side: usize| {
            let slot = ins.len() - guard.axes.len() + side;
            let off = Self::offset(c, coords, &guard.axes[side], slot);
            let stored = c.load_at(ins[slot], off);
            let max_abs = c.cast(stored, burn_std::DType::F32);
            c.lt_f(max_abs, limit)
        };
        for (side, access) in guard.axes.iter().enumerate() {
            let (fixed, remaining) = self.guard_axes(access);
            let end = c.index(self.count(&fixed));
            let span = c.index(self.count(&remaining));
            c.range(first, end, stride, |c, index| {
                let mut coords = vec![zero; self.extents.len()];
                self.coordinates(c, index, &fixed, &mut coords);
                let ok = safe(c, &coords, side);
                let repair = c.not(ok);
                c.if_then(repair, |c| {
                    c.range(zero, span, one, |c, other| {
                        self.coordinates(c, other, &remaining, &mut coords);
                        if side == 0 {
                            self.emit_point(p, c, &mut coords, ins, outs)
                        } else {
                            let first_side_safe = safe(c, &coords, 0);
                            c.if_then(first_side_safe, |c| {
                                self.emit_point(p, c, &mut coords, ins, outs)
                            })
                        }
                    })
                })
            })?;
        }
        Some(())
    }

    pub(super) fn emit_at(
        &self,
        p: &LinalgIr,
        c: &mut Cursor<'_>,
        point: GpuValue,
        ins: &[GpuValue],
        outs: &[(GpuValue, usize)],
    ) -> Option<()> {
        let zero = c.index(0);
        let mut coords = vec![zero; self.extents.len()];
        self.coordinates(c, point, &self.parallel, &mut coords);
        self.emit_point(p, c, &mut coords, ins, outs)
    }

    fn emit_point(
        &self,
        p: &LinalgIr,
        c: &mut Cursor<'_>,
        coords: &mut [GpuValue],
        ins: &[GpuValue],
        outs: &[(GpuValue, usize)],
    ) -> Option<()> {
        let mut values = self.evaluate_point(p, c, coords, ins)?;
        if let Some(finish) = &self.finish {
            let &[(out, binding)] = outs else { return None };
            values.push(c.literal(Literal {
                dtype: burn_std::DType::F32,
                bits: 0,
            }));
            let result = scalar::emit(&p.ctx, finish.body, &values, c)?;
            let off = Self::offset(c, coords, &finish.axes, binding);
            c.store_at(out, off, result[0]);
            return Some(());
        }
        for ((&(out, binding), init), val) in outs.iter().zip(&self.inits).zip(values) {
            let off = Self::offset(c, coords, &init.axes, binding);
            c.store_at(out, off, val);
        }
        Some(())
    }

    fn evaluate_point(
        &self,
        p: &LinalgIr,
        c: &mut Cursor<'_>,
        coords: &mut [GpuValue],
        ins: &[GpuValue],
    ) -> Option<Vec<GpuValue>> {
        let zero = c.index(0);
        let initial: Vec<_> = self
            .inits
            .iter()
            .map(|op| self.read(c, op, coords, ins))
            .collect();
        let values = match &self.body {
            None => initial,
            Some(body) if self.reduced.is_empty() => {
                let mut args: Vec<_> = self
                    .inputs
                    .iter()
                    .map(|op| self.read(c, op, coords, ins))
                    .collect();
                args.extend(initial);
                scalar::emit(&p.ctx, *body, &args, c)?
            }
            Some(body) => {
                let vars: Vec<_> = initial
                    .into_iter()
                    .zip(&self.inits)
                    .map(|(val, init)| {
                        let var = c.local(init.dtype);
                        c.store(var, val);
                        var
                    })
                    .collect();
                let count = c.index(self.count(&self.reduced));
                let one = c.index(1);
                c.range(zero, count, one, |b, k| {
                    self.coordinates(b, k, &self.reduced, coords);
                    let mut args: Vec<_> = self
                        .inputs
                        .iter()
                        .map(|op| self.read(b, op, coords, ins))
                        .collect();
                    if let Some(lift) = self.singleton {
                        // The singleton map has unused tensor.empty destinations.
                        args.extend(self.inits.iter().map(|v| {
                            b.literal(Literal {
                                dtype: v.dtype,
                                bits: 0,
                            })
                        }));
                        args = scalar::emit(&p.ctx, lift, &args, b)?;
                    }
                    args.extend(vars.iter().map(|&v| b.load(v)));
                    let next = scalar::emit_with_rounding(&p.ctx, *body, &args, b, true)?;
                    for (&v, w) in vars.iter().zip(next) {
                        b.store(v, w);
                    }
                    Some(())
                })?;
                vars.into_iter().map(|v| c.load(v)).collect()
            }
        };
        Some(values)
    }
}
