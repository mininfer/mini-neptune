//! Distribute a scalar reduction whose accumulator has a known combining operation.
//! MLIR matchReduction uses the same single-use accumulator test. Preserve the
//! original scalar loop when reassociation is not licensed.
use super::*;
use burn_std::DType;
use cubecl_ir::{Builtin, DeviceProperties, features::Plane};
use pliron_linalg::pliron_arith::{
    attributes::FastMathFlags,
    ops::{AddFOp, MaximumFOp, MinimumFOp},
};

#[derive(Clone, Copy)]
pub(super) enum Combine {
    Add,
    Max,
    Min,
}

impl Combine {
    pub(super) fn identity(&self) -> f32 {
        match self {
            Self::Add => -0.0,
            Self::Max => f32::NEG_INFINITY,
            Self::Min => f32::INFINITY,
        }
    }
    pub(super) fn emit(&self, c: &mut Cursor<'_>, a: GpuValue, b: GpuValue) -> GpuValue {
        match self {
            Self::Add => c.add_f(a, b),
            Self::Max => c.max_f(a, b),
            Self::Min => c.min_f(a, b),
        }
    }
    pub(super) fn across_plane(
        self,
        c: &mut Cursor<'_>,
        mut value: GpuValue,
        width: usize,
    ) -> GpuValue {
        for bit in 0..width.trailing_zeros() {
            let peer = c.shuffle_xor(value, 1 << bit);
            value = self.emit(c, value, peer);
        }
        value
    }
}

#[derive(Clone)]
pub(in crate::lower) struct PlaneReduction {
    pub(super) epilogue: Option<super::group::FoldEpilogue>,
    pub(super) store_state: bool,
    pub(in crate::lower) width: usize,
    pub(super) combiners: Vec<Combine>,
}

impl PlaneReduction {
    pub(in crate::lower) fn infer(
        loops: &Loops,
        ctx: &pliron_linalg::pliron::context::Context,
        props: &DeviceProperties,
    ) -> Option<Self> {
        let width = props.hardware.plane_size_min as usize;
        if width <= 1
            || !width.is_power_of_two()
            || width != props.hardware.plane_size_max as usize
            || !props.features.plane.contains(Plane::Ops)
            || loops.reduced.is_empty()
            || loops.count(&loops.reduced) < width
            || loops.inits.iter().any(|o| o.dtype != DType::F32)
        {
            return None;
        }
        if loops.range_guard.is_some() {
            return None;
        }
        let block = loops.body?.deref(ctx);
        let end = block.get_terminator(ctx)?;
        let yields: Vec<_> = end.deref(ctx).operands().collect();
        let comb = block
            .arguments()
            .skip(loops.inputs.len())
            .zip(yields)
            .map(|(acc, v)| {
                let op = v.defining_op()?;
                let uses = acc.uses(ctx);
                if uses.len() != 1
                    || uses[0].user_op() != op
                    || !op.deref(ctx).operands().any(|a| a == acc)
                    || v.uses(ctx).iter().any(|u| u.user_op() != end)
                {
                    return None;
                }
                if Operation::is_op::<MaximumFOp>(op, ctx) {
                    Some(Combine::Max)
                } else if Operation::is_op::<MinimumFOp>(op, ctx) {
                    Some(Combine::Min)
                } else if Operation::get_op::<AddFOp>(op, ctx)
                    .is_some_and(|a| a.fastmath(ctx).contains(FastMathFlags::REASSOC))
                {
                    Some(Combine::Add)
                } else {
                    None
                }
            })
            .collect::<Option<Vec<_>>>()?;
        (comb.len() == loops.inits.len()).then_some(Self {
            width,
            combiners: comb,
            store_state: true,
            epilogue: None,
        })
    }

    pub(in crate::lower) fn emit(
        &self,
        loops: &Loops,
        p: &LinalgIr,
        c: &mut Cursor<'_>,
        point: GpuValue,
        ins: &[GpuValue],
        outs: &[(GpuValue, usize)],
    ) -> Option<()> {
        let zero = c.index(0);
        let lane = c.builtin(Builtin::UnitPosPlane);
        let mut coords = vec![zero; loops.extents.len()];
        loops.coordinates(c, point, &loops.parallel, &mut coords);
        let identity: Vec<_> = self
            .combiners
            .iter()
            .map(|comb| {
                c.literal(Literal {
                    dtype: DType::F32,
                    bits: u64::from(comb.identity().to_bits()),
                })
            })
            .collect();
        let extent = loops.count(&loops.reduced);
        let end = c.index(extent);
        let step = c.index(self.width);
        let partials: Vec<_> = identity
            .iter()
            .map(|&id| {
                let v = c.local(DType::F32);
                c.store(v, id);
                v
            })
            .collect();
        // Reduction matching proved the yielded values carry independent,
        // reassociable accumulators. Each lane folds its slice locally.
        c.range(lane, end, step, |b, j| {
            loops.coordinates(b, j, &loops.reduced, &mut coords);
            let mut args: Vec<_> = loops
                .inputs
                .iter()
                .map(|v| loops.read(b, v, &coords, ins))
                .collect();
            args.extend(partials.iter().map(|&v| b.load(v)));
            let values = scalar::emit_with_rounding(&p.ctx, loops.body?, &args, b, true)?;
            for (&dst, value) in partials.iter().zip(values) {
                b.store(dst, value);
            }
            Some(())
        })?;
        let totals: Vec<_> = partials
            .iter()
            .zip(&self.combiners)
            .map(|(&var, comb)| {
                let v = c.load(var);
                comb.across_plane(c, v, self.width)
            })
            .collect();
        let leader = c.eq_index(lane, zero);
        let mut states = Vec::with_capacity(totals.len());
        for (i, partial) in totals.into_iter().enumerate() {
            let op = &loops.inits[i];
            let initial = loops.read(c, op, &coords, ins);
            let result = self.combiners[i].emit(c, initial, partial);
            if self.store_state {
                let (out, binding) = outs[i];
                c.if_then(leader, |b| {
                    let offset = Loops::offset(b, &coords, &op.axes, binding);
                    b.store_at(out, offset, result);
                    Some(())
                })?;
            }
            states.push(result);
        }
        if let Some(ep) = &self.epilogue {
            let (out, slot) = *outs.last()?;
            c.range(lane, end, step, |b, k| {
                loops.coordinates(b, k, &loops.reduced, &mut coords);
                let value = ep.apply(
                    p,
                    b,
                    &states,
                    |b, i| loops.read(b, &loops.inputs[i], &coords, ins),
                    |b, arg| loops.read(b, arg, &coords, ins),
                )?;
                let offset = Loops::offset(b, &coords, &ep.axes, slot);
                b.store_at(out, offset, value);
                Some(())
            })?;
        }
        Some(())
    }
}

/// Write a single-result pointwise payload and reduce that same SSA scalar
/// across a projected dimension. One plane owns a complete range.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub(in crate::lower) struct MapMaxAbs {
    pub(in crate::lower) width: usize,
    axis: usize,
    rows: Vec<usize>,
    result_map: Vec<Option<usize>>,
}

impl MapMaxAbs {
    pub(in crate::lower) fn infer(
        lp: &Loops,
        props: &DeviceProperties,
        view: &[Option<usize>],
        dim: usize,
    ) -> Option<Self> {
        let [out] = lp.inits.as_slice() else {
            return None;
        };
        let width = props.hardware.plane_size_min as usize;
        let physical = view.get(dim).copied().flatten()?;
        let axis = out.axes.get(physical).copied().flatten()?;
        if !lp.reduced.is_empty()
            || lp.range_guard.is_some()
            || out.dtype != DType::F32
            || physical + 1 != out.axes.len()
            || lp.extents[axis] < width
            || width < 2
            || !width.is_power_of_two()
            || width != props.hardware.plane_size_max as usize
            || !props.features.plane.contains(Plane::Ops)
        {
            return None;
        }
        let mut result_map = Vec::with_capacity(view.len());
        for (i, entry) in view.iter().enumerate() {
            let d = match entry {
                Some(d) => out.axes.get(*d).copied()?,
                None => None,
            };
            result_map.push(if i == dim { None } else { d });
        }
        let rows: Vec<_> = lp.parallel.iter().copied().filter(|&d| d != axis).collect();
        // Broadcast batch dimensions can be absent. Every varying row coordinate
        // must address a distinct output and hence have exactly one owner.
        if rows.iter().any(|d| {
            lp.extents[*d] > 1 && result_map.iter().filter(|a| **a == Some(*d)).count() != 1
        }) {
            return None;
        }
        Some(Self {
            width,
            axis,
            rows,
            result_map,
        })
    }

    pub(in crate::lower) fn row_count(&self, lp: &Loops) -> usize {
        lp.count(&self.rows)
    }

    pub(in crate::lower) fn emit(
        &self,
        lp: &Loops,
        p: &LinalgIr,
        c: &mut Cursor<'_>,
        row: GpuValue,
        ins: &[GpuValue],
        outs: &[(GpuValue, usize)],
    ) -> Option<()> {
        let &[(out, out_slot), (range, range_slot)] = outs else {
            return None;
        };
        let zero = c.index(0);
        let lane = c.builtin(Builtin::UnitPosPlane);
        let mut coords = vec![zero; lp.extents.len()];
        lp.coordinates(c, row, &self.rows, &mut coords);
        let maximum = c.local(DType::F32);
        let initial = c.literal(Literal {
            dtype: DType::F32,
            bits: 0,
        });
        c.store(maximum, initial);
        let bound = c.index(lp.extents[self.axis]);
        let stride = c.index(self.width);
        c.range(lane, bound, stride, |b, k| {
            coords[self.axis] = k;
            let value = *lp.evaluate_point(p, b, &mut coords, ins)?.first()?;
            let offset = Loops::offset(b, &coords, &lp.inits[0].axes, out_slot);
            b.store_at(out, offset, value);
            let mag = b.abs(value);
            let prev = b.load(maximum);
            let next = b.max_f(prev, mag);
            b.store(maximum, next);
            Some(())
        })?;
        let value = c.load(maximum);
        let value = Combine::Max.across_plane(c, value, self.width);
        let first = c.eq_index(lane, zero);
        c.if_then(first, |b| {
            let offset = Loops::offset(b, &coords, &self.result_map, range_slot);
            b.store_at(range, offset, value);
            Some(())
        })
    }
}
