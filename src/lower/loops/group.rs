//! Fuse same-domain reductions and pointwise broadcast consumers. The Linalg
//! maps determine row ownership and which SSA operands each stage can reuse.
use super::plane::Combine;
use super::*;
use crate::lower::{Dispatch, Schedule, contraction, element};
use burn_std::DType;
use cubecl_ir::Builtin;
use std::sync::Arc;

#[derive(Clone)]
enum FoldInput {
    Sample(usize),
    Buffer(Operand),
    Prior(usize),
    Splat(Literal),
}

#[derive(Clone)]
pub(in crate::lower) struct FoldEpilogue {
    operands: Vec<FoldInput>,
    body: Ptr<BasicBlock>,
    init: Literal,
    pub(in crate::lower) axes: Vec<Option<usize>>,
    pub(in crate::lower) range: Option<Vec<Option<usize>>>,
}
impl FoldEpilogue {
    pub(in crate::lower) fn infer(
        head: &Dispatch,
        next: &Dispatch,
        bindings: &[usize],
    ) -> Option<Self> {
        let lp = &next.loops;
        if !lp.reduced.is_empty() || lp.extents != head.loops.extents {
            return None;
        }
        let operands: Vec<_> = lp
            .inputs
            .iter()
            .map(|op| {
                FoldInput::operand(head, next, op).or_else(|| {
                    let Source::Buffer(i) = op.source else {
                        return None;
                    };
                    let slot = next.inputs[i];
                    if head.outputs.contains(&slot) {
                        return None;
                    }
                    let binding = bindings.iter().position(|s| *s == slot)?;
                    Some(FoldInput::Buffer(Operand {
                        source: Source::Buffer(binding),
                        ..op.clone()
                    }))
                })
            })
            .collect::<Option<_>>()?;
        if !operands.iter().any(|a| matches!(a, FoldInput::Prior(_))) {
            return None;
        }
        let init = match lp.inits[0].source {
            Source::Splat(lit) => lit,
            Source::Empty => Literal {
                dtype: lp.inits[0].dtype,
                bits: 0,
            },
            Source::Buffer(_) => return None,
        };
        Some(Self {
            operands,
            body: lp.body?,
            init,
            axes: lp.inits[0].axes.clone(),
            range: None,
        })
    }
    pub(super) fn apply(
        &self,
        p: &LinalgIr,
        c: &mut Cursor<'_>,
        states: &[GpuValue],
        sample: impl Fn(&mut Cursor<'_>, usize) -> GpuValue,
        read: impl Fn(&mut Cursor<'_>, &Operand) -> GpuValue,
    ) -> Option<GpuValue> {
        let mut args: Vec<_> = self
            .operands
            .iter()
            .map(|arg| arg.value(c, states, &sample, &read))
            .collect();
        args.push(c.literal(self.init));
        Some(scalar::emit_with_rounding(&p.ctx, self.body, &args, c, true)?[0])
    }
}

impl FoldInput {
    fn operand(head: &Dispatch, next: &Dispatch, op: &Operand) -> Option<Self> {
        match op.source {
            Source::Buffer(i) => {
                let slot = next.inputs[i];
                if let Some(state) = head.outputs.iter().position(|&s| s == slot) {
                    return (op.axes == head.loops.inits[0].axes).then_some(Self::Prior(state));
                }
                head.loops
                    .inputs
                    .iter()
                    .position(|raw| match raw.source {
                        Source::Buffer(j) => head.inputs[j] == slot && raw.axes == op.axes,
                        _ => false,
                    })
                    .map(Self::Sample)
            }
            Source::Splat(lit) => Some(Self::Splat(lit)),
            Source::Empty => None,
        }
    }

    fn value(
        &self,
        c: &mut Cursor<'_>,
        states: &[GpuValue],
        sample: impl FnOnce(&mut Cursor<'_>, usize) -> GpuValue,
        read: impl FnOnce(&mut Cursor<'_>, &Operand) -> GpuValue,
    ) -> GpuValue {
        match self {
            Self::Sample(i) => sample(c, *i),
            Self::Buffer(op) => read(c, op),
            Self::Prior(i) => states[*i],
            Self::Splat(lit) => c.literal(*lit),
        }
    }
}

/// Two parallel reductions over the same samples. Keep the first result on
/// every lane and retain each lane's samples for the second scalar region.
#[derive(Clone)]
pub(in crate::lower) struct DependentReduction {
    pub(in crate::lower) epilogue: Option<FoldEpilogue>,
    pub(in crate::lower) store_states: [bool; 2],
    operands: Vec<FoldInput>,
    body: Ptr<BasicBlock>,
    combine: [Combine; 2],
    initial: [Literal; 2],
    width: usize,
    pub(in crate::lower) workers: usize,
}

impl DependentReduction {
    pub(in crate::lower) fn infer(first: &Dispatch, next: &Dispatch) -> Option<Self> {
        let (a, b) = (&first.loops, &next.loops);

        let (Schedule::Plane(pa), Schedule::Plane(pb)) = (&first.schedule, &next.schedule) else {
            return None;
        };
        let [_] = first.outputs.as_slice() else {
            return None;
        };
        if next.outputs.len() != 1
            || pa.width != pb.width
            || a.extents != b.extents
            || a.reduced != b.reduced
            || a.parallel != b.parallel
            || a.inits[0].axes != b.inits[0].axes
        {
            return None;
        }
        let extent = a.count(&a.reduced);
        let workers = if extent.div_ceil(pa.width) * a.inputs.len() <= 8 {
            pa.width
        } else {
            first.threads
        };
        if extent.div_ceil(workers) * a.inputs.len() > 32
            || workers / pa.width > pa.width
            || (workers > pa.width
                && 3 * (workers / pa.width) * 4 > first.props.hardware.max_shared_memory_size)
        {
            return None;
        }
        let (Source::Splat(init_a), Source::Splat(init_b)) = (a.inits[0].source, b.inits[0].source)
        else {
            return None;
        };
        if first.inputs.iter().any(|s| !next.inputs.contains(s)) {
            return None;
        }
        let operands: Vec<_> = b
            .inputs
            .iter()
            .map(|op| FoldInput::operand(first, next, op))
            .collect::<Option<_>>()?;
        if !operands.iter().any(|a| matches!(a, FoldInput::Prior(_))) {
            return None;
        }
        Some(Self {
            operands,
            epilogue: None,
            store_states: [true, true],
            body: b.body?,
            combine: [pa.combiners[0], pb.combiners[0]],
            initial: [init_a, init_b],
            width: pa.width,
            workers,
        })
    }

    /// All lanes receive the combined state. With multiple planes the leaders
    /// publish their partials and every plane folds the same shared values.
    fn finish(
        &self,
        c: &mut Cursor<'_>,
        value: GpuValue,
        comb: Combine,
        init: Literal,
    ) -> Option<GpuValue> {
        let mut value = comb.across_plane(c, value, self.width);
        let planes = self.workers / self.width;
        if planes > 1 {
            let scratch = c.shared_f32(planes);
            let lane = c.builtin(Builtin::UnitPosPlane);
            let plane = c.builtin(Builtin::PlanePos);
            let zero = c.index(0);
            let leader = c.eq_index(lane, zero);
            c.if_then(leader, |b| {
                b.store_at(scratch, plane, value);
                Some(())
            })?;
            c.sync_cube();
            let count = c.index(planes);
            let valid = c.lt_index(lane, count);
            let index = c.select(valid, lane, zero);
            let partial = c.load_at(scratch, index);
            let identity = c.literal(Literal {
                dtype: DType::F32,
                bits: comb.identity().to_bits().into(),
            });
            let partial = c.select(valid, partial, identity);
            value = comb.across_plane(c, partial, self.width);
            c.sync_cube();
        }
        let init = c.literal(init);
        Some(comb.emit(c, init, value))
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
        let zero = c.index(0);
        let lane = c.builtin(Builtin::UnitPosPlane);
        let unit = if self.workers == self.width {
            lane
        } else {
            c.builtin(Builtin::UnitPosX)
        };
        let mut coords = vec![zero; lp.extents.len()];
        lp.coordinates(c, row, &lp.parallel, &mut coords);
        let id = self.combine.map(|comb| {
            c.literal(Literal {
                dtype: DType::F32,
                bits: comb.identity().to_bits().into(),
            })
        });
        let mut samples = Vec::new();
        let mut first = id[0];
        let n = lp.count(&lp.reduced);
        for start in (0..n).step_by(self.workers) {
            let off = c.index(start);
            let pos = c.add(off, unit);
            let (pos, valid) = if n - start < self.workers {
                let end = c.index(n);
                let ok = c.lt_index(pos, end);
                (c.select(ok, pos, zero), Some(ok))
            } else {
                (pos, None)
            };
            lp.coordinates(c, pos, &lp.reduced, &mut coords);
            let mut args: Vec<_> = lp
                .inputs
                .iter()
                .map(|arg| lp.read(c, arg, &coords, ins))
                .collect();
            args.push(id[0]);
            let term = scalar::emit_with_rounding(&p.ctx, lp.body?, &args, c, true)?[0];
            let term = valid.map_or(term, |ok| c.select(ok, term, id[0]));
            first = self.combine[0].emit(c, first, term);
            args.pop();
            samples.push((pos, valid, args));
        }
        let first = self.finish(c, first, self.combine[0], self.initial[0])?;
        let mut next = id[1];
        for (_, valid, values) in &samples {
            let mut args: Vec<_> = self
                .operands
                .iter()
                .map(|arg| {
                    arg.value(
                        c,
                        &[first],
                        |_, i| values[i],
                        |c, op| lp.read(c, op, &coords, ins),
                    )
                })
                .collect();
            args.push(id[1]);
            let term = scalar::emit_with_rounding(&p.ctx, self.body, &args, c, true)?[0];
            let term = valid.map_or(term, |ok| c.select(ok, term, id[1]));
            next = self.combine[1].emit(c, next, term);
        }
        let next = self.finish(c, next, self.combine[1], self.initial[1])?;
        let mut states = vec![first, next];
        let kept = self.store_states.iter().filter(|&&k| k).count();
        if let Some(ep) = &self.epilogue {
            let (out, slot) = outs[kept];
            let init = Literal {
                dtype: DType::F32,
                bits: 0,
            };
            let ident = c.literal(init);
            let mut max_abs = ident;
            for (pos, valid, raw) in samples {
                lp.coordinates(c, pos, &lp.reduced, &mut coords);
                let val = ep.apply(
                    p,
                    c,
                    &states,
                    |_, i| raw[i],
                    |c, op| lp.read(c, op, &coords, ins),
                )?;
                let offset = Loops::offset(c, &coords, &ep.axes, slot);
                if let Some(ok) = valid {
                    c.if_then(ok, |b| {
                        b.store_at(out, offset, val);
                        Some(())
                    })?;
                } else {
                    c.store_at(out, offset, val);
                }
                if ep.range.is_some() {
                    let mag = c.abs(val);
                    let mag = valid.map_or(mag, |ok| c.select(ok, mag, ident));
                    max_abs = c.max_f(max_abs, mag);
                }
            }
            if ep.range.is_some() {
                states.push(self.finish(c, max_abs, Combine::Max, init)?);
            }
        }
        let leader = c.eq_index(unit, zero);
        c.if_then(leader, |b| {
            for (&(out, binding), &value) in outs.iter().zip(
                states[..2]
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| self.store_states[*i])
                    .map(|(_, v)| v),
            ) {
                let offset = Loops::offset(b, &coords, &lp.inits[0].axes, binding);
                b.store_at(out, offset, value);
            }
            if let Some(axes) = self.epilogue.as_ref().and_then(|ep| ep.range.as_ref()) {
                let (out, binding) = outs[kept + 1];
                let off = Loops::offset(b, &coords, axes, binding);
                b.store_at(out, off, states[2]);
            }
            Some(())
        })
    }
}

impl Dispatch {
    pub(in crate::lower) fn fuse_reduction(&mut self, next: &Self) -> bool {
        if self.inputs.len() + 2 > self.props.hardware.max_bindings as usize {
            return false;
        }
        let Some(group) = DependentReduction::infer(self, next) else {
            return false;
        };
        self.threads = self.threads.max(group.workers);
        self.groups = self
            .loops
            .parallel_count()
            .div_ceil(self.threads / group.workers)
            .min(self.props.hardware.max_cube_count.0 as usize)
            .min(u32::MAX as usize / self.threads);
        self.id = self
            .id
            .clone()
            .with_info((self.id.clone(), next.id.clone(), group.workers))
            .with_cube_dim(cubecl_ir::settings::Dim3::new_3d(self.threads as u32, 1, 1));
        self.schedule = Schedule::Group(Arc::new(group));
        self.outputs.push(next.outputs[0]);
        self.types.push(element(DType::F32));
        true
    }

    pub(in crate::lower) fn fuse_epilogue(&mut self, next: &Self) -> bool {
        let states = self.outputs.len();
        let accepts = match &self.schedule {
            Schedule::Plane(r) => states == 1 && r.epilogue.is_none(),
            Schedule::Group(r) => states == 2 && r.epilogue.is_none(),
            _ => false,
        };
        if !accepts || next.outputs.len() != 1 || next.loops.range_guard.is_some() {
            return false;
        }
        let mut bindings = self.inputs.clone();
        let mut extra_types = Vec::new();
        for (i, slot) in next.inputs.iter().enumerate() {
            if !self.outputs.contains(slot) && !bindings.contains(slot) {
                bindings.push(*slot);
                extra_types.push(next.types[i]);
            }
        }
        if bindings.len() + states + 1 - usize::from(next.reuse_input.is_some())
            > self.props.hardware.max_bindings as usize
        {
            return false;
        }
        let mut tie = None;
        if let Some((_, rhs)) = next.reuse_input {
            let src = next.inputs[rhs];
            let Some(slot) = bindings.iter().position(|s| *s == src) else {
                return false;
            };
            let writer = &next.loops.inits[0].axes;
            if self.loops.inputs.iter().any(|arg|matches!(arg.source,Source::Buffer(i) if self.inputs[i]==src && arg.axes!=*writer)){return false;}
            tie = Some((states, slot));
        }
        let Some(ep) = FoldEpilogue::infer(self, next, &bindings) else {
            return false;
        };
        match &mut self.schedule {
            Schedule::Plane(plan) => Arc::make_mut(plan).epilogue = Some(ep),
            Schedule::Group(plan) => Arc::make_mut(plan).epilogue = Some(ep),
            _ => unreachable!(),
        }
        self.types
            .splice(self.inputs.len()..self.inputs.len(), extra_types);
        self.inputs = bindings;
        self.reuse_input = tie;
        self.outputs.push(next.outputs[0]);
        self.types.push(next.types[next.inputs.len()]);
        self.id = self
            .id
            .clone()
            .with_info((self.id.clone(), next.id.clone(), tie));
        true
    }

    pub(in crate::lower) fn fuse_max_abs(&mut self, summary: &contraction::MaxAbs) -> bool {
        if let Schedule::Group(chain) = &mut self.schedule {
            let Some(ep) = &mut Arc::make_mut(chain).epilogue else {
                return false;
            };
            let (axes, dim) = summary.projection();
            let Some(&Some(d)) = axes.get(dim) else {
                return false;
            };
            if self.types.last() != Some(&element(DType::F32))
                || self.outputs.len() != 3
                || self.inputs.len() + 4 - usize::from(self.reuse_input.is_some())
                    > self.props.hardware.max_bindings as usize
                || self.loops.reduced.len() != 1
                || ep.axes[d] != Some(self.loops.reduced[0])
            {
                return false;
            }
            let map: Vec<_> = axes
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    if i == dim {
                        None
                    } else {
                        a.and_then(|d| ep.axes[d])
                    }
                })
                .collect();
            if self
                .loops
                .extents
                .iter()
                .enumerate()
                .any(|(d, &n)| n > 1 && !self.loops.reduced.contains(&d) && !map.contains(&Some(d)))
            {
                return false;
            }
            self.id = self.id.clone().with_info((self.id.clone(), map.clone()));
            ep.range = Some(map);
            self.outputs.push(summary.out);
            self.types.push(element(DType::F32));
            return true;
        }
        let (axes, dim) = summary.projection();
        let Some(plan) = super::MapMaxAbs::infer(&self.loops, &self.props, axes, dim) else {
            return false;
        };
        if !self.threads.is_multiple_of(plan.width)
            || self.inputs.len() + self.outputs.len() + 1 - usize::from(self.reuse_input.is_some())
                > self.props.hardware.max_bindings as usize
        {
            return false;
        }
        self.groups = plan
            .row_count(&self.loops)
            .div_ceil(self.threads / plan.width)
            .min(self.props.hardware.max_cube_count.0 as usize)
            .min(u32::MAX as usize / self.threads);
        self.outputs.push(summary.out);
        self.types.push(element(DType::F32));
        self.id = self
            .id
            .clone()
            .with_info((self.id.clone(), plan.clone(), self.groups));
        self.schedule = Schedule::MapMaxAbs(plan);
        true
    }

    pub(in crate::lower) fn drop_unused_states(
        &mut self,
        step: usize,
        target: usize,
        last_use: &[Option<usize>],
    ) {
        if let Schedule::Plane(plan) = &mut self.schedule {
            if plan.epilogue.is_some()
                && self.outputs[0] != target
                && last_use[self.outputs[0]] == Some(step)
            {
                Arc::make_mut(plan).store_state = false;
                self.outputs.remove(0);
                self.types.remove(self.inputs.len());
                if let Some((out, _)) = &mut self.reuse_input {
                    *out -= 1;
                }
                self.id = self.id.clone().with_info((self.id.clone(), false));
            }
            return;
        }
        let Schedule::Group(group) = &mut self.schedule else {
            return;
        };
        let keep =
            [0, 1].map(|r| self.outputs[r] == target || last_use[self.outputs[r]] != Some(step));
        Arc::make_mut(group).store_states = keep;
        for r in (0..2).rev().filter(|&r| !keep[r]) {
            self.outputs.remove(r);
            self.types.remove(self.inputs.len() + r);
        }
        if let Some((out, _)) = &mut self.reuse_input {
            *out -= keep.iter().filter(|&&v| !v).count();
        }
        self.id = self.id.clone().with_info((self.id.clone(), keep));
    }
}
