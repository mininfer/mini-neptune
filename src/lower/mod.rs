//! Lower the verified tensor function in SSA order and validate its dispatches
//! before Burn relinquishes inputs.
mod builder;
mod contraction;
mod loops;
mod scalar;
mod tiling;

use self::{
    builder::Cursor,
    loops::{Loops, tensor_shape},
};
use crate::linalg::LinalgIr;
use burn_cubecl::{
    CubeDevice, fusion::CubeFusionHandle, ops::numeric::empty_device_contiguous_dtype,
};
use burn_std::{DType, Shape};
use contraction::Contraction;
use cubecl::{
    compute::{KernelBuilder, KernelLauncher},
    prelude::{CubeCount, CubeKernel, KernelDefinition, KernelId, KernelMetadata},
};
use cubecl_ir::features::TypeUsage;
use cubecl_ir::{
    AddressType, Builtin, ContextExt, DeviceProperties, ElemType, FloatKind, GlobalState,
    attributes::BufferIOAttr,
    pliron::{op::Op, operation::verify_operation},
    settings::{Dim3, ExecutionMode, FloatContraction, KernelSettings},
};
use pliron_linalg::pliron::r#type::Typed;
use pliron_linalg::pliron_mlir_builtin::types::{ElementType, tensor_parts};
use pliron_linalg::{
    ops::FillOp,
    pliron::{
        builtin::attributes::UnitAttr, ident, linked_list::ContainsLinkedList,
        operation::Operation, value::Value,
    },
    pliron_arith::ops::ConstantOp,
};
use pliron_tensor::ops::EmptyOp;
use rustc_hash::FxHashMap;
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Literal {
    dtype: DType,
    bits: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Buffer(usize),
    Splat(Literal),
    Empty,
}

fn element(dtype: DType) -> ElemType {
    ElemType::Float(match dtype {
        DType::F64 => FloatKind::F64,
        DType::F32 => FloatKind::F32,
        DType::BF16 => FloatKind::BF16,
        DType::F16 => FloatKind::F16,
        _ => unreachable!("unsupported type rejected at tensor import"),
    })
}
fn dtype(ty: ElementType) -> Option<DType> {
    Some(match ty {
        ElementType::F64 => DType::F64,
        ElementType::F32 => DType::F32,
        ElementType::Bf16 => DType::BF16,
        ElementType::F16 => DType::F16,
        _ => return None,
    })
}

#[derive(Clone)]
struct TensorSpec {
    shape: Shape,
    dtype: DType,
}
impl TensorSpec {
    fn read(p: &LinalgIr, v: Value) -> Option<Self> {
        let (_, elem) = tensor_parts(&p.ctx, v.get_type(&p.ctx))?;
        Some(Self {
            shape: Shape::from(tensor_shape(p, v)?),
            dtype: dtype(elem)?,
        })
    }
    fn bytes(&self) -> usize {
        self.shape.num_elements() * self.dtype.size()
    }
    fn accepts(&self, t: &CubeFusionHandle, device: &CubeDevice) -> bool {
        let client = device.client();
        if &t.device != device
            || t.handle.service != client.service_id()
            || t.dtype != self.dtype
            || t.tiles.is_some()
            || t.qparams.is_some()
            || self.shape.rank() != t.strides.len()
            || t.required_address_type() != AddressType::U32
            || t.strides.iter().any(|&s| s > u32::MAX as usize)
        {
            return false;
        }
        let span = self
            .shape
            .iter()
            .zip(t.strides.iter())
            .try_fold(1usize, |a, (&n, &s)| a.checked_add((n - 1).checked_mul(s)?));
        let start = t.handle.offset_start.unwrap_or(0);
        let bytes = t
            .handle
            .size()
            .checked_sub(start)
            .and_then(|b| b.checked_sub(t.handle.offset_end.unwrap_or(0)));
        start.is_multiple_of(client.properties().memory.alignment.max(1))
            && span
                .and_then(|s| s.checked_mul(self.dtype.size()))
                .zip(bytes)
                .is_some_and(|(n, b)| n as u64 <= b && n <= u32::MAX as usize)
    }
}

enum Step {
    Loops(Box<Dispatch>),
    MaxAbs(contraction::MaxAbs),
    Matmul(Contraction),
}
impl Step {
    fn inputs(&self) -> Vec<usize> {
        match self {
            Self::Loops(s) => s.inputs.clone(),
            Self::Matmul(m) => m.inputs().to_vec(),
            Self::MaxAbs(r) => vec![r.input()],
        }
    }
}

struct Node {
    padding: Option<contraction::ColumnPadding>,
    loops: Loops,
    outputs: Vec<usize>,
    ordinal: usize,
}

pub(crate) struct Executable {
    device: CubeDevice,
    input_count: usize,
    tensors: Vec<TensorSpec>,
    output: usize,
    tiling: Option<tiling::Tiling>,
    main: Program,
    tail: Option<Program>,
}

struct Program {
    tensors: Vec<TensorSpec>,
    steps: Vec<Step>,
    release_after: Vec<Vec<usize>>,
    output: usize,
}

impl Executable {
    pub(crate) fn compile(ir: LinalgIr, device: &CubeDevice) -> Option<Self> {
        Self::compile_with_budget(ir, device, None)
    }

    /// Count groups that keep both states private through the broadcast writer,
    /// including the separately compiled tail tile.
    pub(crate) fn fused_broadcast_groups(&self) -> usize {
        let count = |p: &Program| {
            p.steps
                .iter()
                .filter(|step| match step {
                    Step::Loops(d) => {
                        matches!(&d.schedule,Schedule::Group(g) if g.epilogue.is_some() && g.store_states == [false,false])
                    }
                    _ => false,
                })
                .count()
        };
        self.tail
            .iter()
            .chain(std::iter::once(&self.main))
            .map(count)
            .min()
            .unwrap_or(0)
    }

    fn compile_with_budget(
        mut ir: LinalgIr,
        device: &CubeDevice,
        scratch: Option<usize>,
    ) -> Option<Self> {
        ir.verify().ok()?;
        crate::linalg::fuse_for_dispatch(&mut ir).ok()?;
        let source_key: Arc<str> = ir.to_string().into();
        let owner = Arc::new(Mutex::new(ir));
        let guard = owner.lock().expect("new IR lock");
        let p = &*guard;
        let arguments = p.inputs();
        let mut tensors = Vec::new();
        let mut defs = FxHashMap::default();
        for (i, v) in arguments.iter().copied().enumerate() {
            tensors.push(TensorSpec::read(p, v)?);
            defs.insert(v, Source::Buffer(i));
        }
        let mut nodes: Vec<Node> = Vec::new();
        let ctx = &p.ctx;
        let term = p.block.deref(ctx).get_terminator(ctx)?;
        for (ordinal, op) in p.block.deref(ctx).iter(ctx).enumerate() {
            if op == term {
                break;
            }
            if Operation::is_op::<ConstantOp>(op, ctx) {
                continue;
            }
            let node = op.deref(ctx);
            let results: Vec<_> = node.results().collect();
            if Operation::is_op::<EmptyOp>(op, ctx) {
                let [val] = results.as_slice() else {
                    return None;
                };
                defs.insert(*val, Source::Empty);
                continue;
            }
            if let Some(fill) = Operation::get_op::<FillOp>(op, ctx) {
                let [v]: [Value; 1] = fill.inputs(ctx).try_into().ok()?;
                let [val] = results.as_slice() else {
                    return None;
                };
                defs.insert(*val, Source::Splat(scalar::literal(ctx, v)?));
                continue;
            }
            let mut loops = Loops::from_op(p, op, &defs)?;
            if node
                .attributes
                .get::<UnitAttr>(&ident!("neptune_block_merge"))
                .is_some()
            {
                // Inline the single-use singleton map without materializing
                // its state vectors. Its SSA outputs are private to this merge.
                let lift = nodes.pop()?;
                for v in node.operands().take(lift.outputs.len()) {
                    if v.uses(ctx).len() != 1 {
                        return None;
                    }
                    defs.remove(&v);
                }
                loops.inline_singleton(lift.loops, &lift.outputs)?;
                tensors.truncate(tensors.len() - lift.outputs.len());
            }
            let mut outputs = Vec::new();
            for v in results {
                let id = tensors.len();
                tensors.push(TensorSpec::read(p, v)?);
                defs.insert(v, Source::Buffer(id));
                outputs.push(id);
            }
            nodes.push(Node {
                padding: None,
                loops,
                outputs,
                ordinal,
            });
        }
        let output = match defs.get(&p.output())? {
            Source::Buffer(s) => *s,
            Source::Empty => return None,
            Source::Splat(lit) => {
                let t = TensorSpec::read(p, p.output())?;
                let loops = Loops::copy(t.shape.as_slice(), Source::Splat(*lit), t.dtype);
                let slot = tensors.len();
                tensors.push(t);
                nodes.push(Node {
                    padding: None,
                    loops,
                    outputs: vec![slot],
                    ordinal: usize::MAX - 1,
                });
                slot
            }
        };
        let props = device.client().properties_shared();
        if tensors.iter().any(|s| {
            !props
                .type_usage(element(s.dtype))
                .contains(TypeUsage::Buffer)
        }) {
            return None;
        }
        if tensors[output].bytes() as u64 > props.memory.max_page_size {
            return None;
        }
        let boundary = tensors[..arguments.len()]
            .iter()
            .map(TensorSpec::bytes)
            .try_fold(tensors[output].bytes(), usize::checked_add)?;
        // Small slices can turn a few library calls into dozens. On a target
        // reporting its working-set capacity, spend a bounded share to reduce
        // submissions. The budget covers live Linalg temporaries, not library
        // internals or allocations owned by the application.
        let capacity_share = props
            .memory
            .max_memory()
            .and_then(|n| usize::try_from(n / 32).ok())
            .unwrap_or(0);
        let default_budget = boundary
            .max(64 << 20)
            .max(props.hardware.last_level_cache_size.unwrap_or(0))
            .max(capacity_share);
        let page_limit = usize::try_from(props.memory.max_page_size).unwrap_or(usize::MAX);
        let budget = scratch.unwrap_or(default_budget).min(page_limit);
        // TODO: Include the lifetimes and sizes of the matmul guard's MaxAbs buffers
        // in the scratch estimate before choosing a tile size.
        let last_uses = tiling::last_uses(&nodes, &tensors, arguments.len(), output);
        let reuse = tiling::reuse(&nodes, &tensors, &last_uses, output);
        let plan = |nodes: &[Node]| {
            tiling::plan(
                nodes,
                &tensors,
                &last_uses,
                &reuse,
                output,
                budget,
                props.memory.alignment as usize,
            )
        };
        let dense = plan(&nodes).ok()?;
        let tile_count =
            |plan: &Option<tiling::Tiling>| plan.as_ref().map_or(1, |t| t.extent.div_ceil(t.chunk));
        let tiling = if contraction::request_column_padding(&mut nodes, &tensors, ctx, &props) {
            match plan(&nodes) {
                Ok(padded) if tile_count(&padded) <= tile_count(&dense) => padded,
                _ => {
                    for n in &mut nodes {
                        n.padding = None;
                    }
                    dense
                }
            }
        } else {
            dense
        };
        let prepare = |len| {
            let mut specs = tensors.clone();
            if let Some(tile) = &tiling {
                for (s, axis) in specs.iter_mut().zip(&tile.tensors) {
                    if let Some(a) = axis {
                        s.shape[*a] = len;
                    }
                }
            }
            let mut steps = Vec::new();
            let mut direct_output = false;
            for (i, n) in nodes.iter().enumerate() {
                let mut loops = n.loops.clone();
                if let Some(a) = tiling.as_ref().and_then(|t| t.loops[i]) {
                    loops.extents[a] = len;
                }
                if let [slot] = n.outputs.as_slice()
                    && let Some(mut matmul) = Contraction::infer(&loops, ctx, *slot, &specs)
                {
                    if let Some(pad) = n.padding
                        && tiling.as_ref().and_then(|t| t.tensors[*slot]) != Some(pad.axis)
                        && pad.fits(
                            &specs[*slot],
                            &specs[pad.rhs],
                            page_limit.min(u32::MAX as usize),
                        )
                    {
                        matmul.padding = Some(pad);
                    }
                    let guard = matmul.guard(&mut specs);
                    steps.push(Step::Matmul(matmul));
                    if let Some((summaries, condition)) = guard {
                        let slots: Vec<_> = summaries.iter().map(|r| r.out).collect();
                        for summary in summaries {
                            let fused = steps.iter_mut().rev().any(|step| match step {
                                Step::Loops(d) if d.outputs.last() == Some(&summary.input()) => {
                                    d.fuse_max_abs(&summary)
                                }
                                _ => false,
                            });
                            if !fused {
                                steps.push(Step::MaxAbs(summary));
                            }
                        }
                        loops.range_guard = Some(condition);
                        let mut repair = Dispatch::prepare(
                            loops,
                            n.outputs.clone(),
                            &specs,
                            &props,
                            &p.ctx,
                            &owner,
                            (&source_key, n.ordinal),
                        )?;
                        let count = repair.inputs.len();
                        if count + slots.len() + repair.outputs.len()
                            > props.hardware.max_bindings as usize
                        {
                            return None;
                        }
                        repair
                            .types
                            .splice(count..count, slots.iter().map(|&s| element(specs[s].dtype)));
                        repair.inputs.extend(slots);
                        repair.id = repair.id.with_info((
                            "range-check",
                            repair.types.clone(),
                            Arc::clone(&source_key),
                            n.ordinal,
                            repair.loops.extents.clone(),
                            repair.groups,
                        ));
                        steps.push(Step::Loops(Box::new(repair)));
                    }
                } else {
                    direct_output |= n.outputs.contains(&output);
                    let mut dispatch = Dispatch::prepare(
                        loops,
                        n.outputs.clone(),
                        &specs,
                        &props,
                        &p.ctx,
                        &owner,
                        (&source_key, n.ordinal),
                    )?;
                    if let Some(slot) = reuse[i] {
                        let binding = dispatch.inputs.iter().position(|&s| s == slot)?;
                        dispatch.reuse_input = Some((0, binding));
                        dispatch.id = dispatch.id.with_info((
                            "inplace",
                            Arc::clone(&source_key),
                            n.ordinal,
                            dispatch.loops.extents.clone(),
                            binding,
                            dispatch.groups,
                        ));
                    }
                    if let Some(Step::Loops(prev)) = steps.last_mut()
                        && ((i + 1 == nodes.len()
                            && n.outputs == [output]
                            && prev.fuse_row_finish(&dispatch))
                            || prev.fuse_reduction(&dispatch)
                            || prev.fuse_epilogue(&dispatch))
                    {
                        continue;
                    }
                    steps.push(Step::Loops(Box::new(dispatch)));
                }
            }
            // Library results may be permuted views, so copy the final tile
            // into the user's full, contiguous result through the same loops.
            let target = if tiling.is_some() && !direct_output {
                let spec = specs[output].clone();
                let loops = Loops::copy(spec.shape.as_slice(), Source::Buffer(output), spec.dtype);
                let dst = specs.len();
                specs.push(spec);
                steps.push(Step::Loops(Box::new(Dispatch::prepare(
                    loops,
                    vec![dst],
                    &specs,
                    &props,
                    &p.ctx,
                    &owner,
                    (&source_key, usize::MAX),
                )?)));
                dst
            } else {
                output
            };
            let mut last_use = vec![None; specs.len()];
            for (i, s) in steps.iter().enumerate() {
                match s {
                    Step::Matmul(m) => last_use[m.out] = Some(i),
                    Step::MaxAbs(r) => last_use[r.out] = Some(i),
                    Step::Loops(d) => {
                        for &slot in &d.outputs {
                            last_use[slot] = Some(i);
                        }
                    }
                }
                for slot in s.inputs() {
                    last_use[slot] = Some(i);
                }
            }
            for (i, step) in steps.iter_mut().enumerate() {
                if let Step::Loops(d) = step {
                    d.drop_unused_states(i, target, &last_use);
                }
            }
            let mut release_after = vec![Vec::new(); steps.len()];
            for (s, i) in last_use.into_iter().enumerate() {
                if s != target
                    && let Some(i) = i
                {
                    release_after[i].push(s);
                }
            }
            for step in &steps {
                if let Step::Loops(d) = step {
                    d.populate(p, &mut KernelBuilder::new(d.settings())).ok()?;
                }
            }
            Some(Program {
                tensors: specs,
                steps,
                release_after,
                output: target,
            })
        };
        let main = prepare(tiling.as_ref().map_or(0, |t| t.chunk))?;
        let tail = match &tiling {
            Some(t) if t.extent % t.chunk != 0 => Some(prepare(t.extent % t.chunk)?),
            _ => None,
        };
        Some(Self {
            device: device.clone(),
            input_count: arguments.len(),
            tensors,
            output,
            tiling,
            main,
            tail,
        })
    }
    fn programs(&self) -> impl Iterator<Item = (usize, &Program)> {
        let (extent, chunk) = self.tiling.as_ref().map_or((1, 1), |t| (t.extent, t.chunk));
        (0..extent).step_by(chunk).map(move |start| {
            (
                start,
                if extent - start < chunk {
                    self.tail.as_ref().expect("tail compiled")
                } else {
                    &self.main
                },
            )
        })
    }
    #[cfg(test)]
    pub(crate) fn dispatches(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.programs().flat_map(|(_, p)| {
            p.steps.iter().map(|s| match s {
                Step::Matmul(m) => m.name(),
                Step::MaxAbs(_) => "cubek.reduce.maxabs",
                Step::Loops(d) => d.name(),
            })
        })
    }
    pub(crate) fn launch(&self, inputs: Vec<CubeFusionHandle>) -> Option<CubeFusionHandle> {
        if inputs.len() != self.input_count
            || inputs
                .iter()
                .zip(&self.tensors)
                .any(|(t, s)| !s.accepts(t, &self.device))
        {
            return None;
        }
        let Some(tile) = &self.tiling else {
            return self.main.launch(&self.device, inputs, None);
        };
        let client = self.device.client();
        let alignment = client.properties().memory.alignment.max(1);
        let check_view = |t: &CubeFusionHandle, axis: Option<usize>| {
            axis.is_none_or(|a| {
                t.strides[a]
                    .checked_mul(t.dtype.size())
                    .and_then(|b| b.checked_mul(tile.chunk))
                    .is_some_and(|b| (b as u64).is_multiple_of(alignment))
            })
        };
        if inputs
            .iter()
            .enumerate()
            .any(|(i, t)| !check_view(t, tile.tensors[i]))
        {
            return None;
        }
        let out = &self.tensors[self.output];
        let full: CubeFusionHandle = empty_device_contiguous_dtype(
            client,
            self.device.clone(),
            out.shape.clone(),
            out.dtype,
        )
        .into();
        if !check_view(&full, tile.tensors[self.output]) {
            return None;
        }
        for (start, program) in self.programs() {
            let view = |s: usize, t: &CubeFusionHandle| {
                let mut h = t.clone();
                if let Some(a) = tile.tensors[s] {
                    h.handle = h
                        .handle
                        .offset_start((start * t.strides[a] * t.dtype.size()) as u64);
                }
                h
            };
            program.launch(
                &self.device,
                inputs.iter().enumerate().map(|(s, t)| view(s, t)).collect(),
                Some(view(self.output, &full)),
            )?;
        }
        Some(full)
    }
}

impl Program {
    fn launch(
        &self,
        device: &CubeDevice,
        inputs: Vec<CubeFusionHandle>,
        destination: Option<CubeFusionHandle>,
    ) -> Option<CubeFusionHandle> {
        let client = device.client();
        let mut buffers: Vec<_> = inputs.into_iter().map(Some).collect();
        buffers.resize(self.tensors.len(), None);
        for (i, step) in self.steps.iter().enumerate() {
            match step {
                Step::MaxAbs(r) => {
                    buffers[r.out] = Some(r.launch(&buffers)?);
                    crate::record_dispatch("cubek.reduce.maxabs");
                }
                Step::Matmul(c) => {
                    buffers[c.out] = Some(c.launch(&buffers)?);
                    crate::record_dispatch(c.name());
                }
                Step::Loops(d) => {
                    let mut launch = KernelLauncher::new(d.settings());
                    for (i, &s) in d.outputs.iter().enumerate() {
                        // A guarded correction updates the library result in its actual layout.
                        if d.loops.range_guard.is_some() {
                            debug_assert!(buffers[s].is_some());
                            continue;
                        }
                        let spec = &self.tensors[s];
                        buffers[s] = Some(
                            if let Some((tied, binding)) = d.reuse_input
                                && i == tied
                            {
                                buffers[d.inputs[binding]].as_ref()?.clone()
                            } else if s == self.output
                                && let Some(dst) = &destination
                            {
                                dst.clone()
                            } else {
                                empty_device_contiguous_dtype(
                                    client.clone(),
                                    device.clone(),
                                    spec.shape.clone(),
                                    spec.dtype,
                                )
                                .into()
                            },
                        );
                    }
                    for (&slot, io) in d
                        .inputs
                        .iter()
                        .enumerate()
                        .map(|(i, x)| {
                            (
                                x,
                                if d.reuse_input.is_some_and(|(_, arg)| arg == i) {
                                    BufferIOAttr::ReadWrite
                                } else {
                                    BufferIOAttr::ReadOnly
                                },
                            )
                        })
                        .chain(
                            d.outputs
                                .iter()
                                .enumerate()
                                .filter(|(i, _)| d.reuse_input.is_none_or(|(tied, _)| *i != tied))
                                .map(|(_, x)| (x, BufferIOAttr::ReadWrite)),
                        )
                    {
                        let t = buffers[slot].as_ref()?;
                        launch.declare_io(io);
                        launch.register_tensor(
                            t.clone().into_tensor_arg(self.tensors[slot].shape.clone()),
                            self.tensors[slot].dtype.size(),
                        );
                    }
                    launch.launch(
                        CubeCount::Static(d.groups as u32, 1, 1),
                        (**d).clone(),
                        &client,
                    );
                    crate::record_dispatch(d.name());
                }
            }
            for &s in &self.release_after[i] {
                buffers[s] = None;
            }
        }
        buffers[self.output].take()
    }
}

#[derive(Clone)]
enum Schedule {
    Scalar,
    Plane(Arc<loops::PlaneReduction>),
    MapMaxAbs(loops::MapMaxAbs),
    Group(Arc<loops::DependentReduction>),
}
impl Schedule {
    fn workers(&self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::Plane(p) => p.width,
            Self::MapMaxAbs(p) => p.width,
            Self::Group(p) => p.workers,
        }
    }
}

#[derive(Clone)]
struct Dispatch {
    loops: Arc<Loops>,
    schedule: Schedule,
    // CubeCL may call define() again on another thread. Keep the source region
    // in its owning context and translate its SSA directly into each target builder.
    ir: Arc<Mutex<LinalgIr>>,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    types: Vec<ElemType>,
    reuse_input: Option<(usize, usize)>,
    threads: usize,
    groups: usize,
    props: Arc<DeviceProperties>,
    id: KernelId,
}

impl Dispatch {
    fn prepare(
        mut loops: Loops,
        outputs: Vec<usize>,
        tensors: &[TensorSpec],
        props: &Arc<DeviceProperties>,
        ctx: &pliron_linalg::pliron::context::Context,
        ir: &Arc<Mutex<LinalgIr>>,
        source: (&Arc<str>, usize),
    ) -> Option<Self> {
        let (source_key, ordinal) = source;
        if loops.inits.len() != outputs.len() || outputs.is_empty() {
            return None;
        }
        let mut inputs = Vec::new();
        for arg in loops.inputs.iter_mut().chain(&mut loops.inits) {
            if let Source::Buffer(global) = arg.source {
                let local = inputs.iter().position(|&v| v == global).unwrap_or_else(|| {
                    inputs.push(global);
                    inputs.len() - 1
                });
                arg.source = Source::Buffer(local);
            }
        }
        let hw = &props.hardware;
        if inputs.len() + outputs.len() > hw.max_bindings as usize {
            return None;
        }
        let threads = 128.min(hw.max_units_per_cube as usize);
        let max_groups = hw.max_cube_count.0 as usize;
        if threads == 0 || max_groups == 0 {
            return None;
        }
        let plane = {
            loops::PlaneReduction::infer(&loops, ctx, props)
                .filter(|r| threads.is_multiple_of(r.width))
                .map(Arc::new)
        };
        let width = plane.as_ref().map_or(1, |p| p.width);
        let groups = loops
            .worker_count()
            .div_ceil(threads / width)
            .min(max_groups)
            .min(u32::MAX as usize / threads);
        let id = KernelId::new::<Self>()
            .with_info((
                Arc::clone(source_key),
                ordinal,
                loops.extents.clone(),
                (groups, width),
            ))
            .with_cube_dim(Dim3::new_3d(threads as u32, 1, 1))
            .with_mode(ExecutionMode::Checked)
            .with_address_type(AddressType::U32)
            .with_float_contraction(FloatContraction::Off);
        let types = inputs
            .iter()
            .chain(&outputs)
            .map(|&slot| element(tensors[slot].dtype))
            .collect();
        let d = Self {
            types,
            reuse_input: None,
            loops: Arc::new(loops),
            schedule: plane.map_or(Schedule::Scalar, Schedule::Plane),
            ir: Arc::clone(ir),
            inputs,
            outputs,
            threads,
            groups,
            props: props.clone(),
            id,
        };
        Some(d)
    }
    fn settings(&self) -> KernelSettings {
        KernelSettings::new(
            Dim3::new_3d(self.threads as u32, 1, 1),
            ExecutionMode::Checked,
            AddressType::U32,
        )
        // The scalar Linalg ops round independently unless they explicitly request FMA.
        .no_contraction()
        .kernel_name(self.name())
    }
    fn populate(&self, p: &LinalgIr, b: &mut KernelBuilder) -> Result<(), String> {
        b.device_properties(Arc::clone(&self.props));
        let (ins, outs) = self.types.split_at(self.inputs.len());
        let mut bind = |ty: &ElemType| {
            let t = ty.to_type(b.scope.ctx());
            b.tensor(t)
        };
        let ins: Vec<_> = ins.iter().map(&mut bind).collect();
        let outs: Vec<_> = outs
            .iter()
            .enumerate()
            .map(|(i, ty)| match self.reuse_input {
                Some((out, slot)) if i == out => (ins[slot], slot),
                _ => (
                    bind(ty),
                    ins.len() + i - usize::from(self.reuse_input.is_some_and(|(tied, _)| tied < i)),
                ),
            })
            .collect();
        let ctx = b.scope.ctx_mut();
        let block = ctx.aux_ty::<GlobalState>().entry_func.get_entry_block(ctx);
        let mut c = Cursor { ctx, block };
        let absolute = c.builtin(Builtin::AbsolutePosX);
        let width = self.schedule.workers();
        let first = if matches!(&self.schedule,Schedule::Group(g) if g.workers==self.threads) {
            c.builtin(Builtin::CubePosX)
        } else if width == 1 {
            absolute
        } else {
            let w = c.index(width);
            c.div(absolute, w)
        };
        let bound = c.index(match &self.schedule {
            Schedule::MapMaxAbs(p) => p.row_count(&self.loops),
            _ => self.loops.parallel_count(),
        });
        let stride = c.index(self.threads * self.groups / width);
        if self.loops.range_guard.is_some() {
            self.loops.emit_guard(p, &mut c, first, stride, &ins, &outs)
        } else {
            c.range(first, bound, stride, |c, point| match &self.schedule {
                Schedule::Scalar => self.loops.emit_at(p, c, point, &ins, &outs),
                Schedule::MapMaxAbs(plan) => plan.emit(&self.loops, p, c, point, &ins, &outs),
                Schedule::Plane(plan) => plan.emit(&self.loops, p, c, point, &ins, &outs),
                Schedule::Group(plan) => plan.emit(&self.loops, p, c, point, &ins, &outs),
            })
        }
        .ok_or_else(|| "unsupported Linalg scalar payload".to_owned())?;
        c.finish();
        let module = c.ctx.aux_ty::<GlobalState>().module.get_operation();
        verify_operation(module, c.ctx).map_err(|e| e.to_string())
    }
}

impl KernelMetadata for Dispatch {
    fn name(&self) -> &'static str {
        match self.schedule {
            Schedule::Scalar => "neptune_linalg_loops",
            Schedule::MapMaxAbs(_) => "neptune_linalg_map_maxabs",
            Schedule::Plane(_) => "neptune_linalg_plane_reduce",
            Schedule::Group(_) => "neptune_linalg_group_reduce",
        }
    }
    fn id(&self) -> KernelId {
        self.id.clone()
    }
    fn address_type(&self) -> ElemType {
        AddressType::U32.unsigned_type()
    }
}
impl CubeKernel for Dispatch {
    fn define(&self) -> KernelDefinition {
        let mut b = KernelBuilder::new(self.settings());
        if let Err(e) = self.populate(&self.ir.lock().expect("Linalg IR lock poisoned"), &mut b) {
            b.scope.push_error(e)
        }
        b.build()
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::run_on_device;

#[cfg(test)]
mod attention_tests {
    use super::*;
    use crate::linalg::{attention, neptune_optimize};
    use burn_std::bf16;
    use pliron_linalg::pliron_mlir_builtin::types::ElementType;
    const D: usize = 128;
    fn function(dims: [usize; 4]) -> LinalgIr {
        let shape = dims.map(|n| n as i64);
        let sig = [(shape.as_slice(), ElementType::Bf16); 3];
        let mut ir = LinalgIr::new_signature(&sig, (shape.as_slice(), ElementType::Bf16)).unwrap();
        let [q, k, v] = ir.inputs().try_into().unwrap();
        let y = attention(&mut ir, q, k, v, None).unwrap();
        ir.finish(y).unwrap();
        ir
    }
    fn plan(dims: [usize; 4], dev: &CubeDevice) -> Executable {
        let mut ir = function(dims);
        neptune_optimize(&mut ir).unwrap();
        Executable::compile(ir, dev).unwrap()
    }
    fn supports_bf16(dev: &CubeDevice) -> bool {
        dev.client()
            .properties()
            .type_usage(element(DType::BF16))
            .contains(TypeUsage::Buffer)
    }
    use burn_backend::{TensorData, ops::FloatTensorOps};
    use burn_cubecl::{CubeBackend as B, ops::into_data_sync};

    fn bfloat(x: f32) -> f32 {
        bf16::from_f32(x).to_f32()
    }

    fn execute(q: &[f32], k: &[f32], v: &[f32], dims: [usize; 4], dev: &CubeDevice) -> Vec<f32> {
        run(plan(dims, dev), q, k, v, dims, dev)
    }
    fn run(
        code: Executable,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        dims: [usize; 4],
        dev: &CubeDevice,
    ) -> Vec<f32> {
        let [b, h, s, d] = dims;
        let bind = |logical: &[f32]| {
            let mut storage = vec![0.; logical.len()];
            for batch in 0..b {
                for head in 0..h {
                    for row in 0..s {
                        let src = ((batch * h + head) * s + row) * d;
                        let dest = ((batch * s + row) * h + head) * d;
                        storage[dest..dest + d].copy_from_slice(&logical[src..src + d]);
                    }
                }
            }
            let data = TensorData::new(storage, [b, s, h, d])
                .try_cast(DType::BF16)
                .unwrap();
            CubeFusionHandle::from(B::float_swap_dims(B::float_from_data(data, dev), 1, 2))
        };
        let (q, k, v) = (bind(q), bind(k), bind(v));
        let mut wrong = q.clone();
        wrong.strides[2] = usize::MAX;
        assert!(code.launch(vec![wrong, k.clone(), v.clone()]).is_none());
        let mut short = q.clone();
        short.handle.offset_end = Some(short.handle.size());
        assert!(code.launch(vec![short, k.clone(), v.clone()]).is_none());
        let out = code.launch(vec![q, k, v]).unwrap();
        assert_eq!(out.dtype, DType::BF16);
        let tensor = <B as burn_ir::BackendIr>::float_tensor(burn_ir::TensorHandle {
            handle: out,
            shape: Shape::from(dims),
        });
        into_data_sync(tensor)
            .try_to_vec::<bf16>()
            .unwrap()
            .iter()
            .map(|x| x.to_f32())
            .collect()
    }

    #[test]
    fn bf16_attention_strided_tail_matches_reference() {
        let dev = crate::utils::cube_device();
        if !supports_bf16(&dev) {
            return;
        }
        let dims = [2, 2, 35, D];
        let len: usize = dims.iter().product();
        let samples = |seed: usize| {
            (0..len)
                .map(|i| bfloat((((i * 37 + i / 5 + seed * (1 + i / 19)) % 71) as f32 - 35.) / 19.))
                .collect::<Vec<_>>()
        };
        let (q, k, v) = (samples(3), samples(11), samples(19));
        let values = execute(&q, &k, &v, dims, &dev);
        let [b, h, s, d] = dims;
        for bh in 0..b * h {
            let base = bh * s * d;
            for i in 0..s {
                let dots: Vec<_> = (0..s)
                    .map(|j| {
                        (0..d)
                            .map(|c| {
                                f64::from(q[base + i * d + c]) * f64::from(k[base + j * d + c])
                            })
                            .sum::<f64>()
                            / (d as f64).sqrt()
                    })
                    .collect();
                let max = dots.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<_> = dots.into_iter().map(|x| (x - max).exp()).collect();
                let mass = w.iter().sum::<f64>();
                for c in 0..d {
                    let expect = (0..s)
                        .map(|j| w[j] * f64::from(v[base + j * d + c]))
                        .sum::<f64>()
                        / mass;
                    let got = f64::from(values[base + i * d + c]);
                    assert!(
                        (expect - got).abs() <= 1e-5 + expect.abs() / 250.,
                        "head {bh} row {i} col {c}: {got} vs {expect}"
                    );
                }
            }
        }
    }

    #[test]
    fn bf16_attention_preserves_nonunit_feature_stride() {
        let dev = crate::utils::cube_device();
        if !supports_bf16(&dev) {
            return;
        }
        let dims = [1, 1, 3, D];
        let bind = |rows: [f32; 3], repeat: bool| {
            let mut raw = vec![83.0; 3 * D * 2];
            for (r, x) in rows.into_iter().enumerate() {
                for col in 0..D {
                    raw[(r * D + col) * 2] = if repeat || col == 0 { x } else { 0.0 };
                }
            }
            let data = TensorData::new(raw, [1, 1, 3, 2 * D])
                .try_cast(DType::BF16)
                .unwrap();
            let mut h = CubeFusionHandle::from(B::float_from_data(data, &dev));
            h.strides[3] = 2;
            h
        };
        let q = bind([0., 1., -1.], false);
        let k = bind([-8., 0., 8.], false);
        let v = bind([1., 2., 4.], true);
        let code = plan(dims, &dev);
        let out = code.launch(vec![q, k, v]).unwrap();
        let x = <B as burn_ir::BackendIr>::float_tensor(burn_ir::TensorHandle {
            handle: out,
            shape: Shape::from(dims),
        });
        let got = into_data_sync(x).try_to_vec::<bf16>().unwrap();
        for (r, q) in [0., 1., -1.].into_iter().enumerate() {
            let w = [-8., 0., 8.].map(|k| (q * k / (D as f64).sqrt()).exp());
            let mean = (w[0] + 2. * w[1] + 4. * w[2]) / w.iter().sum::<f64>();
            assert!(
                got[r * D..(r + 1) * D]
                    .iter()
                    .all(|x| x.to_f32() == bfloat(mean as f32))
            );
        }
    }

    #[test]
    fn opposite_finite_product_overflows_in_qk() {
        let dev = crate::utils::cube_device();
        if !supports_bf16(&dev) {
            return;
        }
        let dims = [1, 1, 2, D];
        let hi = bf16::MAX.to_f32();
        let mut q = vec![0.; 2 * D];
        let mut k = q.clone();
        for row in q.as_chunks_mut::<D>().0 {
            row[..2].copy_from_slice(&[hi, hi]);
        }
        k[..2].copy_from_slice(&[-hi, hi]);
        // Separate FP32 products overflow to opposite infinities in the source reduction.
        assert!((q[0] * k[0] + q[1] * k[1]).is_nan());
        assert!(
            execute(&q, &k, &vec![1.; 2 * D], dims, &dev)
                .iter()
                .all(|v| v.is_nan())
        );
    }

    #[test]
    fn bf16_attention_extremes_preserve_softmax_and_pv_order() {
        let dev = crate::utils::cube_device();
        if !supports_bf16(&dev) {
            return;
        }
        let s = 35;
        let dims = [1, 4, s, D];
        let mut q = vec![0.; 4 * s * D];
        let mut k = q.clone();
        let mut v = vec![1.; q.len()];
        for h in 0..4 {
            for j in 0..s {
                let first = (h * s + j) * D;
                q[first] = 1.;
                k[first] = match h {
                    0 => f32::NEG_INFINITY,
                    1 if j == s - 1 => f32::INFINITY,
                    2 if j == 0 => f32::NAN,
                    3 if j == 0 => -1e6,
                    _ => 0.,
                };
                if h == 3 {
                    v[first] = bf16::MAX.to_f32();
                    if j == 0 {
                        v[first + 1] = f32::INFINITY;
                    }
                    if j == 1 {
                        v[first + 2] = f32::NEG_INFINITY;
                        v[first + 3] = f32::INFINITY;
                        v[first + 4] = f32::NAN;
                    }
                }
            }
        }
        let mut plans = vec![plan(dims, &dev)];
        let mut raw = function(dims);
        if crate::linalg::reassociate_materialized_sums(&mut raw).unwrap() > 0 {
            let raw = Executable::compile(raw, &dev).unwrap();
            let props = dev.client().properties().clone();
            let width = props.hardware.plane_size_min as usize;
            if width > 1
                && width <= s
                && width == props.hardware.plane_size_max as usize
                && width.is_power_of_two()
                && props
                    .features
                    .plane
                    .contains(cubecl_ir::features::Plane::Ops)
                && 128
                    .min(props.hardware.max_units_per_cube as usize)
                    .is_multiple_of(width)
            {
                assert_eq!(raw.fused_broadcast_groups(), 1);
            }
            plans.push(raw);
        }
        for code in plans {
            let vals = run(code, &q, &k, &v, dims, &dev);
            for row in 0..s {
                assert_eq!(vals[row * D], 0.0);
                assert!(vals[(s + row) * D].is_nan());
                assert!(vals[(2 * s + row) * D].is_nan());
                let out = &vals[(3 * s + row) * D..];
                assert_eq!(out[0], bf16::MAX.to_f32());
                assert!(out[1].is_nan());
                assert_eq!(out[2], f32::NEG_INFINITY);
                assert_eq!(out[3], f32::INFINITY);
                assert!(out[4].is_nan());
            }
        }
    }
}
