//! Admit Burn operation regions, compile them on a cache miss, and dispatch the resulting kernels.

use crate::{lower::Executable, operation_ir_to_linalg};
use burn_cubecl::{
    CubeDevice,
    fusion::{
        CubeFuser, CubeFusionHandle, CubeOptimization, FallbackOperation, FusedOperation,
        OptimizationProvider, RegistryError, register,
    },
};
use burn_fusion::{
    FuserProperties, FuserStatus, OperationFuser,
    stream::{Context, ScalarId},
};
use burn_ir::{IrVisitorMut, OperationIr, ScalarIr, TensorId, TensorIr, TensorStatus};
use burn_std::Shape;
use rustc_hash::FxHashMap;
use std::{
    collections::BTreeMap,
    sync::{Mutex, atomic::Ordering},
};

static INSTALLED: Mutex<bool> = Mutex::new(false);

pub(crate) fn install() -> Result<(), RegistryError> {
    let mut installed = INSTALLED.lock().unwrap();
    if !*installed {
        register(Provider)?;
        *installed = true;
    }
    Ok(())
}

struct Provider;

impl OptimizationProvider for Provider {
    type Operation = FusionRegion;

    fn fuser(&self, _device: &CubeDevice) -> CubeFuser {
        CubeFuser::new(MiniNeptuneFuser::default())
    }
}

/// External values whose handles Burn must bind or commit for this stream segment.
#[derive(Clone)]
struct Bindings {
    inputs: Vec<TensorIr>,
    output: TensorIr,
}

#[derive(Clone)]
struct Produced {
    tensor: TensorIr,
    live: bool,
    pointwise: bool,
    widening: bool,
    previously_read: bool,
    dependencies: operation_ir_to_linalg::Dependencies,
}

#[derive(Clone, Default)]
struct Boundary {
    inputs: Vec<TensorIr>,
    produced: FxHashMap<TensorId, Produced>,
    output: Option<TensorId>,
    live: usize,
    internal_reads: usize,
    inlineable_maps: u64,
    write_only_savings: u64,
}

impl Boundary {
    fn push(&mut self, op: &OperationIr) -> Option<()> {
        let out = op.outputs().next()?;
        if self.produced.contains_key(&out.id) {
            return None;
        }
        let mut inputs = Vec::new();
        let mut internal_reads = 0;
        let pointwise = operation_ir_to_linalg::pointwise(op);

        for arg in op.inputs() {
            if arg.status == TensorStatus::NotInit || out.id == arg.id {
                return None;
            }
            let consumed = arg.status == TensorStatus::ReadWrite;
            if let Some(v) = self.produced.get_mut(&arg.id) {
                if !v.live || v.tensor.shape != arg.shape || v.tensor.dtype != arg.dtype {
                    return None;
                }
                if consumed {
                    if pointwise
                        && v.pointwise
                        && arg.shape == out.shape
                        && (!v.previously_read || v.widening)
                    {
                        // Equal iteration domains allow direct substitution. A
                        // widening can also be duplicated into its other readers.
                        // TODO: Count only maps that Linalg fusion can inline. For example,
                        // a log followed by an add still materializes the log result.
                        self.inlineable_maps += 1;
                    } else if v.widening {
                        // A final use in a reduction can still fold the cast
                        // into the load even when the output domain is smaller.
                        self.write_only_savings += 1;
                    }
                }
                v.previously_read = true;
                if consumed {
                    v.live = false;
                    self.live -= 1;
                }
                inputs.push(v.dependencies);
                internal_reads += 1;
            } else if let Some(input) = self.inputs.iter_mut().find(|t| t.id == arg.id) {
                if input.shape != arg.shape
                    || input.dtype != arg.dtype
                    || input.status == TensorStatus::ReadWrite
                {
                    return None;
                }
                input.status = arg.status;
                inputs.push(Default::default());
            } else {
                operation_ir_to_linalg::element(arg.dtype)?;
                self.inputs.push(arg.clone());
                inputs.push(Default::default());
            }
        }
        if self.inputs.iter().any(|t| t.id == out.id) {
            return None;
        }
        let dependencies = operation_ir_to_linalg::dependencies(op, &inputs)?;
        self.internal_reads += internal_reads;
        self.produced.insert(
            out.id,
            Produced {
                tensor: out.clone(),
                live: true,
                previously_read: false,
                pointwise,
                widening: matches!(op, OperationIr::BaseFloat(burn_ir::BaseOperationIr::Cast(c)) if c.input.dtype.size() < c.out.dtype.size()),
                dependencies,
            },
        );
        self.output = Some(out.id);
        self.live += 1;
        Some(())
    }

    fn ready(&self) -> bool {
        self.live == 1
            && self
                .output
                .and_then(|id| self.produced.get(&id))
                .is_some_and(|o| {
                    operation_ir_to_linalg::element(o.tensor.dtype).is_some()
                        && (o.dependencies.coupled
                            || (self.internal_reads > 0 && o.dependencies.adjacent))
                })
    }

    fn bindings(&self) -> Option<Bindings> {
        self.ready().then(|| Bindings {
            inputs: self.inputs.clone(),
            output: self.produced[&self.output.expect("ready region has a result")]
                .tensor
                .clone(),
        })
    }
}

fn bindings(ops: &[OperationIr]) -> Option<Bindings> {
    let mut b = Boundary::default();
    for op in ops {
        b.push(op)?;
    }
    b.bindings()
}

#[derive(Clone, Default)]
struct MiniNeptuneFuser {
    ops: Vec<OperationIr>,
    boundary: Boundary,
    best: usize,
    score: u64,
    closed: bool,
}

impl OperationFuser<CubeOptimization> for MiniNeptuneFuser {
    fn fuse(&mut self, op: &OperationIr) {
        if self.closed {
            return;
        }
        if self.boundary.push(op).is_none() {
            self.closed = true;
            return;
        }
        self.ops.push(op.clone());
        if self.boundary.ready() {
            self.best = self.ops.len();
            // Use Burn's fusion score units: folding a materialized map
            // eliminates one read, one write and one dispatch (100+100+10).
            self.score = 1
                + self.boundary.internal_reads as u64
                + 210 * self.boundary.inlineable_maps
                + 100 * self.boundary.write_only_savings;
        }
    }
    fn properties(&self) -> FuserProperties {
        FuserProperties {
            ready: self.best != 0,
            score: self.score,
        }
    }
    fn status(&self) -> FuserStatus {
        if self.closed {
            FuserStatus::Closed
        } else {
            FuserStatus::Open
        }
    }
    fn finish(&mut self) -> CubeOptimization {
        assert!(self.best > 0, "Burn finishes only ready fusers");
        let mut selected = std::mem::take(&mut self.ops);
        selected.truncate(self.best);
        self.reset();
        CubeOptimization::new(FusionRegion::new(selected))
    }
    fn len(&self) -> usize {
        if self.best > 0 {
            self.best
        } else {
            self.ops.len()
        }
    }
    fn reset(&mut self) {
        *self = Self::default();
    }
    fn clone_dyn(&self) -> Box<dyn OperationFuser<CubeOptimization>> {
        Box::new(self.clone())
    }
}

/// Runtime dimensions and scalar values used when specializing a relative Burn graph.
/// The numeric dimension IDs and ScalarIr::UInt placeholders carry no concrete extents or values.
#[derive(Default, Clone, Eq, PartialEq)]
struct Parameters {
    dimensions: BTreeMap<usize, usize>,
    scalars: BTreeMap<u64, u64>,
}
impl Parameters {
    fn insert_shape(&mut self, relative: &TensorIr, actual: &TensorIr) -> Option<()> {
        if relative.dtype != actual.dtype || relative.shape.rank() != actual.shape.rank() {
            return None;
        }
        for (&id, &n) in relative.shape.iter().zip(actual.shape.iter()) {
            if n == 0
                || (id == 0 && n != 1)
                || self.dimensions.insert(id, n).is_some_and(|old| old != n)
            {
                return None;
            }
        }
        Some(())
    }
    fn tensor(&self, v: &TensorIr) -> Option<TensorIr> {
        let shape: Option<Vec<_>> = v
            .shape
            .iter()
            .map(|i| self.dimensions.get(i).copied())
            .collect();
        Some(TensorIr {
            shape: Shape::from(shape?),
            ..v.clone()
        })
    }
    fn resolve(&self, ops: &[OperationIr]) -> Option<Vec<OperationIr>> {
        struct Visitor<'a> {
            params: &'a Parameters,
            valid: bool,
        }
        impl IrVisitorMut for Visitor<'_> {
            fn visit_tensor_mut(&mut self, t: &mut TensorIr) {
                if let Some(x) = self.params.tensor(t) {
                    *t = x;
                } else {
                    self.valid = false;
                }
            }
            fn visit_scalar_mut(&mut self, s: &mut ScalarIr) {
                if let ScalarIr::UInt(i) = s {
                    if let Some(bits) = self.params.scalars.get(i) {
                        *s = ScalarIr::Float(f64::from_bits(*bits));
                    } else {
                        self.valid = false;
                    }
                }
            }
        }
        let mut v = Visitor {
            params: self,
            valid: true,
        };
        let mut concrete = ops.to_vec();
        for op in &mut concrete {
            op.visit_mut(&mut v);
        }
        v.valid.then_some(concrete)
    }
}
struct CachedExecutable {
    device: CubeDevice,
    parameters: Parameters,
    executable: Option<Executable>,
}

struct FusionRegion {
    source: Vec<OperationIr>,
    bindings: Option<Bindings>,
    cached: Option<CachedExecutable>,
    dimension_ids: Vec<usize>,
    scalar_ids: Vec<u64>,
}

impl FusionRegion {
    fn new(source: Vec<OperationIr>) -> Self {
        let bindings = bindings(&source);
        let mut dimension_ids = Vec::new();
        let mut scalar_ids = Vec::new();
        struct Gather<'a>(&'a mut Vec<u64>);
        impl IrVisitorMut for Gather<'_> {
            fn visit_scalar_mut(&mut self, s: &mut ScalarIr) {
                if let ScalarIr::UInt(id) = s {
                    self.0.push(*id);
                }
            }
        }
        for op in &source {
            for tensor in op.nodes() {
                dimension_ids.extend_from_slice(tensor.shape.as_slice());
            }
            op.clone().visit_mut(&mut Gather(&mut scalar_ids));
        }
        dimension_ids.sort_unstable();
        dimension_ids.dedup();
        scalar_ids.sort_unstable();
        scalar_ids.dedup();
        Self {
            source,
            bindings,
            cached: None,
            dimension_ids,
            scalar_ids,
        }
    }
}

impl FusedOperation for FusionRegion {
    // Burn restores persisted Vec<OperationIr> plans by this historical registry key.
    const NAME: &'static str = "mini-neptune.linalg.softmax.v1";
    type State = Vec<OperationIr>;

    fn num_ops_fused(&self) -> usize {
        self.source.len()
    }

    fn max_relative_shape_id(&self) -> Option<usize> {
        self.source
            .iter()
            .flat_map(|op| op.nodes().into_iter())
            .flat_map(|node| node.shape.iter().copied())
            .max()
    }

    fn run(
        &mut self,
        context: &mut Context<CubeFusionHandle>,
        fallback: &dyn Fn(usize) -> Box<dyn FallbackOperation>,
    ) {
        let launched = self.bindings.as_ref().and_then(|io| {
            let output = context.tensors.get(&io.output.id)?;
            let mut parameters = Parameters::default();
            parameters.insert_shape(&io.output, output)?;

            let mut inputs = Vec::with_capacity(io.inputs.len());
            let mut consumed = Vec::new();
            for arg in &io.inputs {
                let tensor = context.tensors.get(&arg.id)?;
                let handle = context.handles.get_handle_ref(&tensor.id)?;
                parameters.insert_shape(arg, tensor)?;
                if tensor.dtype != arg.dtype || tensor.id == output.id || handle.dtype != arg.dtype
                {
                    return None;
                }
                inputs.push(handle.clone());
                if arg.status == TensorStatus::ReadWrite && !consumed.contains(&tensor.id) {
                    consumed.push(tensor.id);
                }
            }
            let device = &inputs.first()?.device;
            if inputs.iter().any(|h| &h.device != device) {
                return None;
            }

            for &id in &self.dimension_ids {
                if let std::collections::btree_map::Entry::Vacant(entry) =
                    parameters.dimensions.entry(id)
                {
                    entry.insert(if id == 0 {
                        1
                    } else {
                        *context.shapes_relative2global.get(&id)?
                    });
                }
            }
            for &id in &self.scalar_ids {
                // Burn preserves the caller's ScalarIr variant in a relative
                // binding. All supported consumers here bind floating values.
                let value = context.scalars.get(&ScalarId { value: id })?;
                parameters.scalars.insert(id, value.elem::<f64>().to_bits());
            }
            if self
                .cached
                .as_ref()
                .is_none_or(|c| &c.device != device || c.parameters != parameters)
            {
                let source = parameters.resolve(&self.source)?;
                let args = io
                    .inputs
                    .iter()
                    .map(|v| parameters.tensor(v))
                    .collect::<Option<Vec<_>>>()?;
                let result = parameters.tensor(&io.output)?;
                let import = || operation_ir_to_linalg::translate(&source, &args, &result);
                let executable = import().and_then(|mut module| {
                    crate::record_ir("input", &module);
                    match crate::linalg::reassociate_materialized_sums(&mut module) {
                        Ok(0) => {}
                        Ok(reducers) => {
                            let snapshot = crate::dump_ir_enabled().then(|| module.to_string());
                            if let Some(code) = Executable::compile(module, device)
                                .filter(|code| code.fused_broadcast_groups() >= reducers)
                            {
                                if let Some(text) = snapshot {
                                    crate::write_ir("optimized", &text);
                                }
                                return Some(code);
                            }
                            module = import()?;
                        }
                        Err(_) => module = import()?,
                    }
                    crate::linalg::neptune_optimize(&mut module).ok()?;
                    crate::record_ir("optimized", &module);
                    Executable::compile(module, device)
                });
                self.cached = Some(CachedExecutable {
                    device: device.clone(),
                    parameters,
                    executable,
                });
            }

            let executable = self.cached.as_ref()?.executable.as_ref()?;
            let result = executable.launch(inputs)?;
            Some((output.id, result, consumed))
        });

        let Some((output_id, result, consumed)) = launched else {
            crate::FALLBACK_CALLS.fetch_add(1, Ordering::Relaxed);
            for index in 0..self.source.len() {
                fallback(index).run(context);
            }
            return;
        };

        for id in consumed {
            context.handles.remove_handle(id);
        }
        context.handles.register_handle(output_id, result);
        crate::FUSED_CALLS.fetch_add(1, Ordering::Relaxed);
    }

    fn to_state(&self) -> Self::State {
        self.source.clone()
    }

    fn from_state(_device: &CubeDevice, source: Self::State) -> Self {
        Self::new(source)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ir::{
        BinaryOpIr, FloatOperationIr, NumericOperationIr, ReduceDimOpIr, TensorId, TensorIr,
        UnaryOpIr,
    };
    use burn_std::{DType, Shape, tensor::is_contiguous};

    // Relative shape IDs are symbolic. Global 1 is represented by ID 0.
    fn tensor(id: u64, shape: [usize; 2], status: TensorStatus) -> TensorIr {
        TensorIr {
            id: TensorId::new(id),
            shape: Shape::new(shape),
            dtype: DType::F32,
            status,
        }
    }

    #[test]
    fn native_attention_selection_checks_options_and_survives_reset() {
        use burn_ir::{AttentionOpIr, AttentionOptionsIr, ModuleOperationIr};
        let arg = |id, status| TensorIr {
            id: TensorId::new(id),
            shape: Shape::new([0, 1, 2, 3]),
            dtype: DType::BF16,
            status,
        };
        let desc = AttentionOpIr {
            query: arg(1, TensorStatus::ReadOnly),
            key: arg(1, TensorStatus::ReadOnly),
            value: arg(2, TensorStatus::ReadWrite),
            out: arg(3, TensorStatus::NotInit),
            mask: None,
            attn_bias: None,
            lengths: None,
            pages: None,
            depth: None,
            options: AttentionOptionsIr {
                scale: None,
                softcap: None,
                is_causal: false,
                causal_alignment: Default::default(),
                sliding_window: None,
            },
        };
        let op = |desc| OperationIr::Module(ModuleOperationIr::Attention(Box::new(desc)));
        let mut f = MiniNeptuneFuser::default();
        for _ in 0..2 {
            f.fuse(&op(desc.clone()));
            assert!(f.properties().ready);
            let io = bindings(&f.ops).unwrap();
            assert_eq!(
                io.inputs.iter().map(|t| t.id).collect::<Vec<_>>(),
                [desc.query.id, desc.value.id]
            );
            let _ = f.finish();
        }
        for bad in [
            AttentionOpIr {
                lengths: Some(arg(4, TensorStatus::ReadOnly)),
                depth: Some(16),
                ..desc.clone()
            },
            AttentionOpIr {
                pages: Some(arg(4, TensorStatus::ReadOnly)),
                ..desc.clone()
            },
            AttentionOpIr {
                options: AttentionOptionsIr {
                    sliding_window: Some(2),
                    ..desc.options.clone()
                },
                ..desc.clone()
            },
            AttentionOpIr {
                mask: Some(arg(4, TensorStatus::ReadOnly)),
                ..desc.clone()
            },
            AttentionOpIr {
                attn_bias: Some(arg(4, TensorStatus::ReadOnly)),
                ..desc.clone()
            },
            AttentionOpIr {
                options: AttentionOptionsIr {
                    is_causal: true,
                    ..desc.options.clone()
                },
                ..desc.clone()
            },
            AttentionOpIr {
                options: AttentionOptionsIr {
                    softcap: Some(burn_ir::ScalarIr::Float(2.)),
                    ..desc.options.clone()
                },
                ..desc.clone()
            },
        ] {
            f.reset();
            f.fuse(&op(bad));
            assert!(!f.properties().ready);
        }
    }

    pub(super) fn source() -> Vec<OperationIr> {
        use TensorStatus::{NotInit, ReadOnly, ReadWrite};
        let elem = |id, status| tensor(id, [4, 9], status);
        let row = |id, status| tensor(id, [4, 0], status);
        vec![
            OperationIr::NumericFloat(
                DType::F32,
                NumericOperationIr::MaxDim(ReduceDimOpIr {
                    input: elem(1, ReadOnly),
                    axis: 1,
                    accumulator_len: 1,
                    out: row(2, NotInit),
                }),
            ),
            OperationIr::NumericFloat(
                DType::F32,
                NumericOperationIr::Sub(BinaryOpIr {
                    lhs: elem(1, ReadWrite),
                    rhs: row(2, ReadWrite),
                    out: elem(3, NotInit),
                }),
            ),
            OperationIr::Float(
                DType::F32,
                FloatOperationIr::Exp(UnaryOpIr {
                    input: elem(3, ReadWrite),
                    out: elem(4, NotInit),
                }),
            ),
            OperationIr::NumericFloat(
                DType::F32,
                NumericOperationIr::SumDim(ReduceDimOpIr {
                    input: elem(4, ReadOnly),
                    axis: 1,
                    accumulator_len: 1,
                    out: row(5, NotInit),
                }),
            ),
            OperationIr::NumericFloat(
                DType::F32,
                NumericOperationIr::Div(BinaryOpIr {
                    lhs: elem(4, ReadWrite),
                    rhs: row(5, ReadWrite),
                    out: elem(6, NotInit),
                }),
            ),
        ]
    }

    #[test]
    fn checkpoints_single_and_coupled_reductions_and_restores_lifetimes() {
        let ops = source();
        let mut fuser = MiniNeptuneFuser::default();
        for (i, op) in ops.iter().enumerate() {
            fuser.fuse(op);
            assert_eq!(fuser.properties().ready, i >= 1);
            if i == 3 {
                // The sum still shares its input with a later consumer.
                assert_eq!(fuser.len(), 3);
            }
        }
        let first = FusionRegion::new(ops);
        let restored = FusionRegion::from_state(&crate::utils::cube_device(), first.to_state());
        assert_eq!(restored.num_ops_fused(), 5);
        assert_eq!(restored.max_relative_shape_id(), Some(9));
        assert_eq!(
            restored.bindings.unwrap().inputs[0].status,
            TensorStatus::ReadWrite
        );
    }

    #[test]
    fn rejects_an_escaping_intermediate_or_wrong_reduction_axis() {
        let mut escaped = source();
        let OperationIr::NumericFloat(_, NumericOperationIr::Div(div)) = &mut escaped[4] else {
            unreachable!()
        };
        div.lhs.status = TensorStatus::ReadOnly;
        assert!(bindings(&escaped).is_none());

        let mut other_axis = source();
        let OperationIr::NumericFloat(_, NumericOperationIr::SumDim(sum)) = &mut other_axis[3]
        else {
            unreachable!()
        };
        sum.axis = 0;
        assert!(bindings(&other_axis).is_none());
    }

    fn mean_op(axis: usize) -> OperationIr {
        let mut result = [4, 9];
        result[axis] = 0;
        OperationIr::NumericFloat(
            DType::F32,
            NumericOperationIr::MeanDim(ReduceDimOpIr {
                input: tensor(1, [4, 9], TensorStatus::ReadOnly),
                axis,
                accumulator_len: 1,
                out: tensor(2, result, TensorStatus::NotInit),
            }),
        )
    }

    #[test]
    fn imported_mean_uses_the_reduced_input_extent_and_burn_keepdim_shape() {
        use burn_backend::{TensorData, ops::FloatTensorOps, read_sync};
        use burn_cubecl::CubeBackend;
        use burn_ir::{BackendIr, TensorHandle};

        let dev = crate::utils::cube_device();
        for (axis, dims, values, shape) in [
            (0, [2, 3], vec![1f32, 2., 9., 7., 8., 3.], [1, 3]),
            (1, [2, 3], vec![1f32, 2., 9., 7., 8., 3.], [2, 1]),
            (1, [1, 23], vec![f32::MAX; 23], [1, 1]),
        ] {
            let mut op = mean_op(axis);
            let OperationIr::NumericFloat(_, NumericOperationIr::MeanDim(r)) = &mut op else {
                unreachable!()
            };
            r.input.shape = Shape::new(dims);
            r.out.shape = Shape::new(shape);
            let input = r.input.clone();
            let output = r.out.clone();
            let ir = operation_ir_to_linalg::translate(&[op], &[input], &output).unwrap();
            let exec = Executable::compile(ir, &dev).unwrap();
            let x = CubeBackend::float_from_data(TensorData::new(values, dims), &dev);
            let expected = read_sync(CubeBackend::float_into_data(CubeBackend::float_mean_dim(
                x.clone(),
                axis,
            )))
            .unwrap();
            let handle = exec.launch(vec![x.into()]).unwrap();
            assert_eq!(handle.strides.len(), 2);
            assert!(is_contiguous(&Shape::new(shape), &handle.strides));
            let result = CubeBackend::float_tensor(TensorHandle {
                handle,
                shape: Shape::new(shape),
            });
            let actual = read_sync(CubeBackend::float_into_data(result)).unwrap();
            assert_eq!(expected.shape().as_slice(), shape);
            assert_eq!(
                actual.try_to_vec::<f32>().unwrap(),
                expected.try_to_vec::<f32>().unwrap()
            );
            if dims == [1, 23] {
                assert_eq!(actual.try_to_vec::<f32>().unwrap(), [f32::INFINITY]);
            }
        }
    }

    #[test]
    fn keepdim_region_rebinds_different_widths_with_the_same_output_shape() {
        use TensorStatus::{NotInit, ReadWrite};
        use burn_backend::{TensorData, ops::FloatTensorOps, read_sync};
        use burn_cubecl::CubeBackend;
        use burn_ir::{BackendIr, TensorHandle};

        // sum_dim(x + mean_dim(x)): changing C changes both the sum and mean extent.
        let ops = vec![
            mean_op(1),
            OperationIr::NumericFloat(
                DType::F32,
                NumericOperationIr::Add(BinaryOpIr {
                    lhs: tensor(1, [4, 9], ReadWrite),
                    rhs: tensor(2, [4, 0], ReadWrite),
                    out: tensor(3, [4, 9], NotInit),
                }),
            ),
            OperationIr::NumericFloat(
                DType::F32,
                NumericOperationIr::SumDim(ReduceDimOpIr {
                    input: tensor(3, [4, 9], ReadWrite),
                    axis: 1,
                    accumulator_len: 1,
                    out: tensor(4, [4, 0], NotInit),
                }),
            ),
        ];
        let device = crate::utils::cube_device();
        let mut region = FusionRegion::new(ops);
        assert!(region.bindings.is_some());
        for cols in [3, 2, 2] {
            let input = tensor(101, [2, cols], ReadWrite);
            let output = tensor(104, [2, 1], NotInit);
            let data: Vec<_> = (1..=2 * cols).map(|v| v as f32).collect();
            let expected: Vec<_> = data
                .chunks_exact(cols)
                .map(|row| 2. * row.iter().sum::<f32>())
                .collect();
            let x = CubeBackend::float_from_data(TensorData::new(data, [2, cols]), &device);
            let mut context = Context {
                tensors: Default::default(),
                handles: Default::default(),
                scalars: Default::default(),
                shapes_relative2global: Default::default(),
                ranges: Default::default(),
            };
            context.tensors.insert(TensorId::new(1), input.clone());
            context.tensors.insert(TensorId::new(4), output.clone());
            context.handles.register_handle(input.id, x.into());
            region.run(&mut context, &|i| panic!("keepdim region declined at {i}"));
            assert!(!context.handles.has_handle(&input.id));
            let handle = context.handles.get_handle(&output.id, &ReadWrite);
            let result = CubeBackend::float_tensor(TensorHandle {
                handle,
                shape: output.shape,
            });
            let result = read_sync(CubeBackend::float_into_data(result)).unwrap();
            assert_eq!(result.shape().as_slice(), [2, 1]);
            assert_eq!(result.try_to_vec::<f32>().unwrap(), expected);
        }
    }

    #[test]
    fn internal_mask_broadcasts_and_rebinds_the_fill() {
        use TensorStatus::{NotInit, ReadOnly, ReadWrite};
        use burn_backend::{TensorData, ops::FloatTensorOps, read_sync};
        use burn_cubecl::CubeBackend;
        use burn_ir::{BackendIr, BaseOperationIr, MaskFillOpIr, TensorHandle};
        use burn_std::DType;

        let pred = |status| TensorIr {
            dtype: DType::Bool(burn_std::BoolStore::U32),
            ..tensor(4, [0, 5], status)
        };
        let ops = vec![
            OperationIr::NumericFloat(
                DType::F32,
                NumericOperationIr::LowerEqual(BinaryOpIr {
                    lhs: tensor(1, [0, 5], ReadOnly),
                    rhs: tensor(2, [0, 5], ReadOnly),
                    out: pred(NotInit),
                }),
            ),
            OperationIr::NumericFloat(
                DType::F32,
                NumericOperationIr::SumDim(ReduceDimOpIr {
                    input: tensor(3, [2, 0], ReadOnly),
                    axis: 1,
                    accumulator_len: 1,
                    out: tensor(5, [2, 0], NotInit),
                }),
            ),
            OperationIr::BaseFloat(BaseOperationIr::MaskFill(MaskFillOpIr {
                tensor: tensor(5, [2, 0], ReadWrite),
                mask: pred(ReadWrite),
                value: ScalarIr::UInt(7),
                out: tensor(6, [2, 5], NotInit),
            })),
        ];
        let mut region = FusionRegion::new(ops);
        let device = crate::utils::cube_device();
        let mut context = Context {
            tensors: Default::default(),
            handles: Default::default(),
            scalars: Default::default(),
            shapes_relative2global: Default::default(),
            ranges: Default::default(),
        };
        for (id, shape, data) in [
            (1, [1, 5], vec![f32::NAN, 2., -1., 2., 4.]),
            (2, [1, 5], vec![1., f32::NAN, 0., 2., -3.]),
            (3, [2, 1], vec![4., 8.]),
        ] {
            let t = tensor(id, shape, ReadOnly);
            let input = CubeBackend::float_from_data(TensorData::new(data, shape), &device);
            context.handles.register_handle(t.id, input.into());
            context.tensors.insert(t.id, t);
        }
        let out = tensor(6, [2, 5], NotInit);
        context.tensors.insert(out.id, out.clone());
        for (scalar, fill) in [(ScalarIr::Float(-1.25), -1.25), (ScalarIr::Int(7), 7.)] {
            context.scalars.insert(ScalarId { value: 7 }, scalar);
            region.run(&mut context, &|i| panic!("masked region declined at {i}"));
            let handle = context.handles.get_handle(&out.id, &ReadWrite);
            let result = CubeBackend::float_tensor(TensorHandle {
                handle,
                shape: out.shape.clone(),
            });
            let actual = read_sync(CubeBackend::float_into_data(result)).unwrap();
            assert_eq!(
                actual.try_to_vec::<f32>().unwrap(),
                [4., 4., fill, fill, 4., 8., 8., fill, fill, 8.]
            );
        }
    }

    #[test]
    fn invalid_continuation_preserves_the_last_ready_prefix() {
        let ops = source();
        let mut fuser = MiniNeptuneFuser::default();
        for op in &ops {
            fuser.fuse(op);
        }
        let mut next = ops[0].clone();
        let OperationIr::NumericFloat(_, NumericOperationIr::MaxDim(r)) = &mut next else {
            unreachable!()
        };
        r.out.id = TensorId::new(99);
        fuser.fuse(&next); // A previous ReadWrite already consumed this input.
        assert!(matches!(fuser.status(), FuserStatus::Closed));
        assert!(fuser.properties().ready);
        assert_eq!(fuser.len(), ops.len());
        assert_eq!(fuser.finish().to_state().decode::<Vec<OperationIr>>(), ops);
    }

    #[test]
    fn serialized_plan_runs_on_fresh_global_handles_and_honors_read_status() {
        use burn_backend::{TensorData, ops::FloatTensorOps, read_sync};
        use burn_cubecl::CubeBackend;
        use burn_ir::{BackendIr, TensorHandle};

        let device = crate::utils::cube_device();
        for status in [TensorStatus::ReadOnly, TensorStatus::ReadWrite] {
            let mut ops = source();
            let OperationIr::NumericFloat(_, NumericOperationIr::Sub(sub)) = &mut ops[1] else {
                unreachable!()
            };
            sub.lhs.status = status;
            let state = CubeOptimization::new(FusionRegion::new(ops)).to_state();
            let mut restored = Provider.restore(&device, &state);
            let global_x = tensor(101, [1, 3], status);
            let global_y = tensor(106, [1, 3], TensorStatus::NotInit);
            let x = CubeBackend::float_from_data(
                TensorData::new(vec![0.0f32, 1.0, 2.0], [1, 3]),
                &device,
            );
            let mut context = Context {
                tensors: Default::default(),
                handles: Default::default(),
                scalars: Default::default(),
                shapes_relative2global: Default::default(),
                ranges: Default::default(),
            };
            context.tensors.insert(TensorId::new(1), global_x.clone());
            context.tensors.insert(TensorId::new(6), global_y.clone());
            context.handles.register_handle(global_x.id, x.into());
            restored.run(&mut context, &|i| panic!("unexpected fallback at op {i}"));
            assert_eq!(
                context.handles.has_handle(&global_x.id),
                status == TensorStatus::ReadOnly
            );
            let handle = context
                .handles
                .get_handle(&global_y.id, &TensorStatus::ReadWrite);
            let out = CubeBackend::float_tensor(TensorHandle {
                handle,
                shape: global_y.shape,
            });
            let actual = read_sync(CubeBackend::float_into_data(out))
                .unwrap()
                .try_to_vec::<f32>()
                .unwrap();
            let sum = 1.0f32 + 1.0f32.exp() + 2.0f32.exp();
            for (i, y) in actual.into_iter().enumerate() {
                assert!((y - (i as f32).exp() / sum).abs() < 2e-6);
            }
        }
    }
}

#[cfg(test)]
mod stages {
    //! Compiled only into the library test binary to exercise the real private compiler boundaries.
    use crate::utils::Tol;
    use crate::{linalg::neptune_optimize, lower::Executable, operation_ir_to_linalg::translate};
    use burn::tensor::{Device, Tensor, TensorData};
    use burn_backend::{ops::FloatTensorOps, read_sync};
    use burn_cubecl::CubeBackend;
    use burn_ir::{BackendIr, NumericOperationIr, OperationIr, TensorHandle, TensorId};
    use burn_std::Shape;
    use pliron_linalg::{
        ops::ReduceOp,
        pliron::{linked_list::ContainsLinkedList, operation::Operation, r#type::Typed},
        pliron_mlir_builtin::types::{ElementType, tensor_parts},
    };

    #[derive(Clone, Copy, Debug)]
    enum Shift {
        SameSource,
        WrongSign,
        IndependentSource,
    }

    fn compare(
        case: &str,
        stage: &str,
        dims: [usize; 2],
        output: &[f32],
        expected: &[f32],
        tol: Tol,
    ) {
        assert_eq!(output.len(), expected.len(), "{case}/{stage}: output size");
        for (i, (&value, &reference)) in output.iter().zip(expected).enumerate() {
            assert!(
                tol.accepts(value, f64::from(reference)),
                "{case}/{stage} at {:?}: {value:?} vs {reference:?}",
                [i / dims[1], i % dims[1]]
            );
        }
    }

    #[test]
    fn finite_softmax() {
        check_stages(
            "finite_softmax",
            Shift::SameSource,
            [0., 1., 2., 1000., 1001., 999.],
            [0.; 6],
        );
    }
    #[test]
    fn masked_softmax() {
        check_stages(
            "masked_softmax",
            Shift::SameSource,
            [f32::NEG_INFINITY; 6],
            [0.; 6],
        );
    }
    #[test]
    fn adding_maximum_rejects_subtraction_rule() {
        check_stages(
            "adding_maximum_rejects_subtraction_rule",
            Shift::WrongSign,
            [100., 101., 102., 1., 2., 3.],
            [0.; 6],
        );
    }
    #[test]
    fn maximum_from_another_input_rejects_repair() {
        check_stages(
            "maximum_from_another_input_rejects_repair",
            Shift::IndependentSource,
            [120., 121., 122., 0., 0., 0.],
            [0., 1., 2., 2., -1., 0.],
        );
    }

    fn check_stages(label: &str, shift: Shift, x: [f32; 6], y: [f32; 6]) {
        // Isolate the oracle from every other library test's process-wide Burn registry.
        const WORKER: &str = "MINI_NEPTUNE_STAGES_WORKER";
        if std::env::var(WORKER).as_deref() != Ok(label) {
            let exact = format!("fuser::stages::{label}");
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", &exact, "--nocapture"])
                .env(WORKER, label)
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains(&format!("STAGES_COMPLETE {label}")),
                "{exact}: {stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        let device = crate::utils::cube_device();
        let burn_device: Device = burn_dispatch::DispatchDevice::Cube(device.clone()).into();
        let shape = [2, 3];
        // Same source OperationIr as the fuser checkpoint test, with one deliberate perturbation.
        let mut ops = super::tests::source();
        let OperationIr::NumericFloat(_, NumericOperationIr::Sub(sub)) = &ops[1] else {
            unreachable!()
        };
        let mut sub = sub.clone();
        let mut ids = vec![TensorId::new(1)];
        let mut inputs = vec![TensorData::new(x.to_vec(), shape)];
        if matches!(shift, Shift::IndependentSource) {
            ids.push(TensorId::new(7));
            sub.lhs.id = ids[1];
            inputs.push(TensorData::new(y.to_vec(), shape));
        }
        let plus = matches!(shift, Shift::WrongSign);
        ops[1] = OperationIr::NumericFloat(
            burn_std::DType::F32,
            if plus {
                NumericOperationIr::Add(sub)
            } else {
                NumericOperationIr::Sub(sub)
            },
        );
        let x = Tensor::<2>::from_data(inputs[0].clone(), &burn_device);
        let sample = if inputs.len() == 2 {
            Tensor::from_data(inputs[1].clone(), &burn_device)
        } else {
            x.clone()
        };
        let max = x.max_dim(1);
        let e = if plus { sample + max } else { sample - max }.exp();
        let sum = e.clone().sum_dim(1);
        let oracle = (e / sum).into_data();
        assert_eq!(oracle.shape().as_slice(), shape);
        let oracle = oracle.try_to_vec::<f32>().unwrap();

        let mut parameters = super::Parameters::default();
        parameters.dimensions.insert(0, 1);
        let mut args = vec![];
        for id in ids {
            let t = ops
                .iter()
                .flat_map(|op| op.inputs())
                .find(|t| t.id == id)
                .unwrap();
            let arg = burn_ir::TensorIr {
                shape: burn_std::Shape::new(shape),
                ..t.clone()
            };
            parameters.insert_shape(t, &arg).unwrap();
            args.push(arg);
        }
        let concrete = parameters.resolve(&ops).unwrap();
        let output = concrete.last().unwrap().outputs().next().unwrap();
        let mut raw_values = None::<Vec<f32>>;
        for optimized in [false, true] {
            let stage = if optimized { "rewritten" } else { "raw" };
            let mut ir = translate(&concrete, &args, output)
                .unwrap_or_else(|| panic!("{label}/{stage}: import declined"));
            if optimized {
                neptune_optimize(&mut ir).unwrap();
            }
            let n = ir
                .block
                .deref(&ir.ctx)
                .iter(&ir.ctx)
                .filter(|&op| Operation::is_op::<ReduceOp>(op, &ir.ctx))
                .count();
            assert_eq!(
                n,
                if optimized && matches!(shift, Shift::SameSource) {
                    1
                } else {
                    2
                },
                "{label}/{stage}: unexpected reduction rewrite"
            );
            let (dims, dtype) = tensor_parts(&ir.ctx, ir.output().get_type(&ir.ctx)).unwrap();
            assert_eq!(dims, shape.map(|d| d as i64), "{label}/{stage}: shape");
            assert_eq!(dtype, ElementType::F32, "{label}/{stage}: dtype");
            let exec = Executable::compile(ir, &device)
                .unwrap_or_else(|| panic!("{label}/{stage}: lowering declined"));
            let handles = inputs
                .iter()
                .map(|d| CubeBackend::float_from_data(d.clone(), &device).into())
                .collect();
            let handle = exec
                .launch(handles)
                .unwrap_or_else(|| panic!("{label}/{stage}: binding or launch declined"));
            let result = CubeBackend::float_tensor(TensorHandle {
                handle,
                shape: Shape::new(shape),
            });
            let actual = read_sync(CubeBackend::float_into_data(result))
                .unwrap()
                .try_to_vec::<f32>()
                .unwrap();
            compare(label, stage, shape, &actual, &oracle, Tol::new(2e-7, 3e-5));
            if let Some(raw) = &raw_values {
                compare(
                    label,
                    "raw vs rewritten",
                    shape,
                    &actual,
                    raw,
                    if matches!(shift, Shift::SameSource) {
                        Tol::new(2e-7, 3e-5)
                    } else {
                        Tol::EXACT
                    },
                );
            } else {
                raw_values = Some(actual);
            }
        }
        println!("STAGES_COMPLETE {label}");
    }
}

#[cfg(test)]
mod operation_regions {
    //! Exercise the same source import and SSA/liveness analysis as Burn dispatch,
    //! without creating a runtime device.
    use super::*;
    use crate::operation_ir_to_linalg::translate;
    use burn_ir::{
        BaseOperationIr, BinaryOpIr, CastOpIr, FloatOperationIr, MatmulOpIr, NumericOperationIr,
        ReduceDimOpIr, ScalarOpIr,
    };
    use burn_std::DType;
    use pliron_linalg::{
        pliron::r#type::Typed,
        pliron_mlir_builtin::types::{ElementType, tensor_parts},
    };

    fn tensor(id: u64, dims: &[usize], dtype: DType, status: TensorStatus) -> TensorIr {
        TensorIr {
            id: TensorId::new(id),
            shape: Shape::from(dims.to_vec()),
            dtype,
            status,
        }
    }

    #[test]
    fn rank_three_fuse_on_read_preserves_mixed_types_and_broadcast_axis() {
        use TensorStatus::{NotInit, ReadOnly, ReadWrite};
        let (f16, f32) = (DType::F16, DType::F32);
        let x = tensor(1, &[2, 3, 5], f16, ReadOnly);
        let gain = tensor(2, &[5], f32, ReadOnly);
        let w = tensor(3, &[2, 3, 5], f32, NotInit);
        let product = tensor(4, &[2, 3, 5], f32, NotInit);
        let output = tensor(5, &[2, 0, 5], f32, NotInit);
        let read = |v: &TensorIr| TensorIr {
            status: ReadWrite,
            ..v.clone()
        };
        let ops = vec![
            OperationIr::BaseFloat(BaseOperationIr::Cast(CastOpIr {
                input: x.clone(),
                out: w.clone(),
            })),
            OperationIr::NumericFloat(
                f32,
                NumericOperationIr::Mul(BinaryOpIr {
                    lhs: read(&w),
                    rhs: gain.clone(),
                    out: product.clone(),
                }),
            ),
            OperationIr::NumericFloat(
                f32,
                NumericOperationIr::SumDim(ReduceDimOpIr {
                    input: read(&product),
                    out: output.clone(),
                    axis: 1,
                    accumulator_len: 1,
                }),
            ),
        ];
        let io = bindings(&ops).unwrap();
        assert_eq!(
            io.inputs.iter().map(|t| t.id).collect::<Vec<_>>(),
            [x.id, gain.id]
        );
        assert_eq!(io.output.id, output.id);
        let mut params = Parameters::default();
        for (id, n) in [(0, 1), (2, 11), (3, 7), (5, 13)] {
            params.dimensions.insert(id, n);
        }
        let input = io
            .inputs
            .iter()
            .map(|t| params.tensor(t).unwrap())
            .collect::<Vec<_>>();
        let ret = params.tensor(&io.output).unwrap();
        let ir = translate(&params.resolve(&ops).unwrap(), &input, &ret).unwrap();
        let signature = ir
            .inputs()
            .iter()
            .map(|t| tensor_parts(&ir.ctx, t.get_type(&ir.ctx)).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            signature,
            [
                (vec![11, 7, 13], ElementType::F16),
                (vec![13], ElementType::F32)
            ]
        );
        assert_eq!(
            tensor_parts(&ir.ctx, ir.output().get_type(&ir.ctx)).unwrap(),
            (vec![11, 1, 13], ElementType::F32)
        );
        assert_eq!(ir.to_string().matches(" = linalg.reduce ").count(), 1);
        assert!(ir.to_string().contains("arith.extf"));
        assert!(bindings(&ops[2..]).is_none(), "a plain Sum alone was bid");
    }

    #[test]
    fn ordinary_matmul_keeps_rectangular_dimensions_and_independent_batch_sizes() {
        use TensorStatus::{NotInit, ReadOnly, ReadWrite};
        let f = DType::BF16;
        let a = tensor(1, &[2, 3, 5], f, ReadOnly);
        let b = tensor(2, &[1, 5, 7], f, ReadOnly);
        let out = tensor(3, &[2, 3, 7], f, NotInit);
        let mm = OperationIr::Float(
            f,
            FloatOperationIr::Matmul(MatmulOpIr {
                lhs: a.clone(),
                rhs: b.clone(),
                out: out.clone(),
            }),
        );
        let ret = tensor(4, &[2, 3, 1], f, NotInit);
        let sum = OperationIr::NumericFloat(
            f,
            NumericOperationIr::SumDim(ReduceDimOpIr {
                input: TensorIr {
                    status: ReadWrite,
                    ..out.clone()
                },
                out: ret.clone(),
                axis: 2,
                accumulator_len: 1,
            }),
        );
        let ir = translate(&[mm, sum], &[a, b], &ret).unwrap();
        assert_eq!(
            tensor_parts(&ir.ctx, ir.output().get_type(&ir.ctx)).unwrap(),
            (vec![2, 3, 1], ElementType::Bf16)
        );
        assert!(ir.to_string().contains("arith.truncf"));
    }

    #[test]
    fn relative_scalar_rebinding_changes_the_concrete_module() {
        use TensorStatus::{NotInit, ReadOnly, ReadWrite};
        let x = tensor(1, &[2, 3], DType::F32, ReadOnly);
        let s = tensor(2, &[2, 3], DType::F32, NotInit);
        let y = tensor(3, &[2, 0], DType::F32, NotInit);
        let ops = vec![
            OperationIr::NumericFloat(
                DType::F32,
                NumericOperationIr::AddScalar(ScalarOpIr {
                    lhs: x.clone(),
                    rhs: ScalarIr::UInt(4),
                    out: s.clone(),
                }),
            ),
            OperationIr::NumericFloat(
                DType::F32,
                NumericOperationIr::SumDim(ReduceDimOpIr {
                    input: TensorIr {
                        status: ReadWrite,
                        ..s
                    },
                    out: y.clone(),
                    axis: 1,
                    accumulator_len: 1,
                }),
            ),
        ];
        let mut params = Parameters::default();
        params.dimensions.extend([(0, 1), (2, 11), (3, 5)]);
        let mut modules = vec![];
        for v in [2.0_f64, -3.25] {
            params.scalars.insert(4, v.to_bits());
            let ir = translate(
                &params.resolve(&ops).unwrap(),
                &[params.tensor(&x).unwrap()],
                &params.tensor(&y).unwrap(),
            )
            .unwrap();
            assert!(ir.to_string().contains(&(v as f32).to_bits().to_string()));
            modules.push(ir.to_string());
        }
        assert_ne!(modules[0], modules[1]);
    }

    #[test]
    fn a_standard_composite_joins_an_ordinary_epilogue_at_any_feature_width() {
        use TensorStatus::{NotInit, ReadOnly, ReadWrite};
        use burn_ir::{AttentionOpIr, AttentionOptionsIr, ModuleOperationIr};
        let dtype = DType::F32;
        // Shape IDs are symbolic, so the 7/11 here are names, not actual extents.
        let q = tensor(1, &[0, 2, 3, 7], dtype, ReadOnly);
        let k = tensor(2, &[0, 2, 5, 7], dtype, ReadOnly);
        let v = tensor(3, &[0, 2, 5, 11], dtype, ReadOnly);
        let result = tensor(4, &[0, 2, 3, 11], dtype, NotInit);
        let a = OperationIr::Module(ModuleOperationIr::Attention(Box::new(AttentionOpIr {
            query: q,
            key: k,
            value: v,
            out: result.clone(),
            mask: None,
            attn_bias: None,
            lengths: None,
            pages: None,
            depth: None,
            options: AttentionOptionsIr {
                scale: Some(ScalarIr::UInt(12)),
                softcap: None,
                is_causal: false,
                causal_alignment: Default::default(),
                sliding_window: None,
            },
        })));
        let y = tensor(5, &[0, 2, 3, 11], dtype, NotInit);
        let add = OperationIr::NumericFloat(
            dtype,
            NumericOperationIr::AddScalar(ScalarOpIr {
                lhs: TensorIr {
                    status: ReadWrite,
                    ..result
                },
                rhs: ScalarIr::UInt(13),
                out: y,
            }),
        );
        let ops = [a, add];
        let mut f = MiniNeptuneFuser::default();
        for op in &ops {
            f.fuse(op);
        }
        assert_eq!(f.len(), 2);
        assert!(f.properties().ready);
        let io = bindings(&ops).unwrap();
        let mut params = Parameters::default();
        params
            .dimensions
            .extend([(0, 1), (2, 4), (3, 6), (5, 8), (7, 16), (11, 24)]);
        params
            .scalars
            .extend([(12, 0.25_f64.to_bits()), (13, 0.5_f64.to_bits())]);
        let inputs = io
            .inputs
            .iter()
            .map(|t| params.tensor(t).unwrap())
            .collect::<Vec<_>>();
        let out = params.tensor(&io.output).unwrap();
        let ir = translate(&params.resolve(&ops).unwrap(), &inputs, &out).unwrap();
        assert_eq!(
            tensor_parts(&ir.ctx, ir.output().get_type(&ir.ctx)).unwrap(),
            (vec![1, 4, 6, 24], ElementType::F32)
        );
        assert_eq!(ir.to_string().matches(" = linalg.reduce ").count(), 2);
        assert!(ir.to_string().contains(&0.25_f32.to_bits().to_string()));
    }

    #[test]
    fn discovers_connected_reductions_on_different_axes_from_operands() {
        use TensorStatus::{NotInit, ReadOnly, ReadWrite};
        let tf = |id, shape: &[usize], status| tensor(id, shape, DType::F32, status);
        let x = tf(1, &[2, 3, 5, 7], ReadOnly);
        let s = tf(2, &[2, 3, 0, 7], NotInit);
        let diff = tf(3, &[2, 3, 5, 7], NotInit);
        let result = tf(4, &[2, 0, 5, 7], NotInit);
        let read = |t: &TensorIr| TensorIr {
            status: ReadWrite,
            ..t.clone()
        };
        let src = [
            OperationIr::NumericFloat(
                DType::F32,
                NumericOperationIr::SumDim(ReduceDimOpIr {
                    input: x.clone(),
                    out: s.clone(),
                    axis: 2,
                    accumulator_len: 1,
                }),
            ),
            OperationIr::NumericFloat(
                DType::F32,
                NumericOperationIr::Sub(BinaryOpIr {
                    lhs: x.clone(),
                    rhs: read(&s),
                    out: diff.clone(),
                }),
            ),
            OperationIr::NumericFloat(
                DType::F32,
                NumericOperationIr::MaxDim(ReduceDimOpIr {
                    input: read(&diff),
                    out: result.clone(),
                    axis: 1,
                    accumulator_len: 1,
                }),
            ),
        ];
        let mut boundary = Boundary::default();
        boundary.push(&src[0]).unwrap();
        assert!(!boundary.ready());
        boundary.push(&src[1]).unwrap();
        assert!(boundary.ready());
        boundary.push(&src[2]).unwrap();
        assert!(boundary.produced[&result.id].dependencies.coupled);
        let mut params = Parameters::default();
        params
            .dimensions
            .extend([(0, 1), (2, 2), (3, 3), (5, 5), (7, 7)]);
        let ir = translate(
            &params.resolve(&src).unwrap(),
            &[params.tensor(&x).unwrap()],
            &params.tensor(&result).unwrap(),
        )
        .unwrap();
        assert_eq!(ir.to_string().matches(" = linalg.reduce ").count(), 2);
        assert_eq!(
            tensor_parts(&ir.ctx, ir.output().get_type(&ir.ctx)).unwrap(),
            (vec![2, 1, 5, 7], ElementType::F32)
        );
    }
}
