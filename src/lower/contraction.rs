//! Recognize a multiply/add reduction by its scalar body and projected operand maps.
//! The library ABI is [...batch, M, K] × [...batch, K, N]. Views carry the
//! permutations and broadcasts; the original Linalg result keeps its own order.
use super::{Literal, Source, TensorSpec, loops::Loops};
use burn_backend::ops::FloatTensorOps;
use burn_cubecl::kernel::reduce::{KernelReduceStrategy, reduce_dim};
use burn_cubecl::{
    fusion::CubeFusionHandle,
    kernel::{
        cast,
        matmul::{MatmulStrategy, matmul},
        untile,
    },
    tensor::CubeTensor,
};
use burn_std::{DType, Metadata, Shape, Slice, Strides};
use cubek_reduce::ReduceOperation;
use pliron_linalg::{
    ops::YieldOp,
    pliron::{
        context::Context, linked_list::ContainsLinkedList, operation::Operation, r#type::Typed,
        value::Value,
    },
    pliron_arith::ops::{AddFOp, ExtFOp, MulFOp},
    pliron_mlir_builtin::types::ElementType,
};

#[derive(Clone)]
struct MatrixView {
    slot: usize,
    shape: Shape,
    /// The original physical axis; None denotes a broadcast batch dimension.
    axes: Vec<Option<usize>>,
}

impl MatrixView {
    fn tensor(&self, handles: &[Option<CubeFusionHandle>]) -> Option<CubeTensor> {
        let handle = handles.get(self.slot)?.as_ref()?;
        let strides: Strides = self
            .axes
            .iter()
            .map(|i| i.map_or(0, |a| handle.strides[a]))
            .collect();
        let metadata = Metadata::new(self.shape.clone(), strides);
        let t = CubeTensor::new(
            handle.client.clone(),
            handle.handle.clone(),
            metadata,
            handle.device.clone(),
            handle.dtype,
        );
        Some(t)
    }
}

/// Device-side lower bound on safety: each row/column pair below this range
/// has finite separate products and a finite absolute sum, in any order.
#[derive(Clone, Debug)]
pub(super) struct RangeGuard {
    pub axes: Vec<Vec<Option<usize>>>,
    pub limit: Literal,
}
pub(super) struct MaxAbs {
    view: MatrixView,
    axis: usize,
    pub out: usize,
}
impl MaxAbs {
    pub fn input(&self) -> usize {
        self.view.slot
    }
    pub fn projection(&self) -> (&[Option<usize>], usize) {
        (&self.view.axes, self.axis)
    }
    pub fn launch(&self, buffers: &[Option<CubeFusionHandle>]) -> Option<CubeFusionHandle> {
        let ranges = reduce_dim(
            self.view.tensor(buffers)?,
            None,
            self.axis,
            KernelReduceStrategy::default(),
            ReduceOperation::MaxAbs,
        )
        .ok()?;
        Some(untile(ranges).into())
    }
}

/// Align the leading dimension of an intermediate matrix read by a reduction.
/// Extending N adds independent columns; the contracted extent is unchanged.
#[derive(Clone, Copy)]
pub(super) struct ColumnPadding {
    pub axis: usize,
    pub rhs: usize,
    extra: usize,
    columns: usize,
    rhs_element_bytes: usize,
}
impl ColumnPadding {
    pub fn fits(&self, out: &TensorSpec, rhs: &TensorSpec, limit: usize) -> bool {
        self.storage(out.bytes(), rhs.shape.num_elements())
            .is_some_and(|(border, packed)| {
                out.bytes().checked_add(border).is_some_and(|n| n <= limit)
                    && packed <= limit
                    && packed
                        .checked_mul(3)
                        .and_then(|n| n.checked_add(border))
                        .is_some_and(|n| n <= out.bytes())
            })
    }
    /// The additional output storage persists through any in-place consumers.
    /// The packed right operand only needs to live during the library call.
    pub fn storage(&self, output_bytes: usize, rhs_elements: usize) -> Option<(usize, usize)> {
        let extra_output = (output_bytes / self.columns).checked_mul(self.extra)?;
        let packed_rhs = (rhs_elements / self.columns)
            .checked_mul(self.columns + self.extra)?
            .checked_mul(self.rhs_element_bytes)?;
        Some((extra_output, packed_rhs))
    }
}

pub(super) fn request_column_padding(
    nodes: &mut [super::Node],
    tensors: &[TensorSpec],
    ctx: &Context,
    props: &cubecl_ir::DeviceProperties,
) -> bool {
    // Use the consumer's indexing map to find the matrix dimension a plane
    // walks. A free dimension with no such reader has no layout request.
    let mut reductions: Vec<Vec<bool>> = tensors
        .iter()
        .map(|t| vec![false; t.shape.rank()])
        .collect();
    for n in nodes.iter() {
        for arg in &n.loops.inputs {
            if let Source::Buffer(s) = arg.source {
                for (i, axis) in arg.axes.iter().enumerate() {
                    reductions[s][i] |= axis.is_some_and(|d| n.loops.reduced.contains(&d));
                }
            }
        }
    }
    if props.hardware.plane_size_min == props.hardware.plane_size_max {
        for n in nodes.iter_mut() {
            if let [out] = n.outputs.as_slice()
                && reductions[*out].contains(&true)
            {
                n.padding = Contraction::infer(&n.loops, ctx, *out, tensors)
                    .and_then(|c| c.column_padding(tensors, props.hardware.plane_size_min as usize))
                    .filter(|pad| reductions[*out][pad.axis]);
            }
        }
    }
    nodes.iter().any(|n| n.padding.is_some())
}

pub(super) struct Contraction {
    pub padding: Option<ColumnPadding>,
    a: MatrixView,
    b: MatrixView,
    result_order: Vec<usize>,
    pub(super) out: usize,
    axis_order: Vec<usize>,
}

impl Contraction {
    pub(super) fn name(&self) -> &'static str {
        if self.padding.is_some() {
            "cubecl.matmul.aligned_columns"
        } else {
            "cubecl.matmul"
        }
    }

    pub(super) fn inputs(&self) -> [usize; 2] {
        [self.a.slot, self.b.slot]
    }
    pub(super) fn infer(
        loops: &Loops,
        ctx: &Context,
        out: usize,
        specs: &[TensorSpec],
    ) -> Option<Self> {
        let [a, b] = loops.inputs.as_slice() else {
            return None;
        };
        let [c] = loops.inits.as_slice() else {
            return None;
        };
        let [k] = loops.reduced.as_slice() else {
            return None;
        };
        let Source::Splat(init) = c.source else {
            return None;
        };
        if init.bits != 0 || specs[out].dtype != DType::F32 || !multiply_add(ctx, loops.body?) {
            return None;
        }
        let (Source::Buffer(ai), Source::Buffer(bi)) = (a.source, b.source) else {
            return None;
        };
        let result: Vec<_> = c.axes.iter().copied().collect::<Option<_>>()?;
        let axis_in = |axes: &[Option<usize>], d| axes.contains(&Some(d));
        let unique = |axes: &[Option<usize>]| {
            axes.iter()
                .enumerate()
                .all(|(i, d)| d.is_none() || !axes[..i].contains(d))
        };
        if !unique(&a.axes) || !unique(&b.axes) || !axis_in(&a.axes, *k) || !axis_in(&b.axes, *k) {
            return None;
        }
        // Extra free axes are legal batch dimensions: an operand which does
        // not depend on one contributes its single matrix to the broadcast.
        let m = *result
            .iter()
            .rev()
            .find(|&&d| axis_in(&a.axes, d) && !axis_in(&b.axes, d))?;
        let n = *result
            .iter()
            .rev()
            .find(|&&d| !axis_in(&a.axes, d) && axis_in(&b.axes, d))?;
        let batch: Vec<_> = result
            .iter()
            .copied()
            .filter(|d| *d != m && *d != n)
            .collect();
        if batch
            .iter()
            .any(|&d| !axis_in(&a.axes, d) && !axis_in(&b.axes, d))
        {
            return None;
        }
        let view = |slot, axes: &[Option<usize>], row, col| {
            let order = batch.iter().copied().chain([row, col]);
            let axes: Vec<_> = order
                .clone()
                .map(|d| axes.iter().position(|&a| a == Some(d)))
                .collect();
            let shape = Shape::from(
                order
                    .zip(&axes)
                    .map(|(d, axis)| if axis.is_some() { loops.extents[d] } else { 1 })
                    .collect::<Vec<_>>(),
            );
            MatrixView { slot, shape, axes }
        };
        let order: Vec<_> = batch.iter().copied().chain([m, n]).collect();
        let result_order = result
            .iter()
            .map(|d| order.iter().position(|a| a == d))
            .collect::<Option<_>>()?;
        Some(Self {
            padding: None,
            a: view(ai, &a.axes, m, *k),
            b: view(bi, &b.axes, *k, n),
            result_order,
            axis_order: order,
            out,
        })
    }
    pub(super) fn column_padding(
        &self,
        specs: &[TensorSpec],
        width: usize,
    ) -> Option<ColumnPadding> {
        if width < 2 {
            return None;
        }
        let rank = self.result_order.len();
        let n = self.b.shape[rank - 1];
        let extra = n.checked_next_multiple_of(width)? - n;
        let k = self.b.shape[rank - 2];
        // Allow at most one extra MAC per visible output element. The transfer
        // to pack the RHS must also cost less than one pass over the result.
        if extra == 0 || n < width || extra.checked_mul(k)? > n {
            return None;
        }
        let plan = ColumnPadding {
            axis: self.result_order.iter().position(|&a| a == rank - 1)?,
            rhs: self.b.slot,
            columns: n,
            extra,
            rhs_element_bytes: if specs[self.a.slot].dtype == DType::F16
                && specs[self.b.slot].dtype == DType::F16
            {
                2
            } else {
                4
            },
        };
        plan.fits(&specs[self.out], &specs[plan.rhs], usize::MAX)
            .then_some(plan)
    }

    pub(super) fn guard(&self, specs: &mut Vec<TensorSpec>) -> Option<(Vec<MaxAbs>, RangeGuard)> {
        // Even the longest supported sum of finite FP16×FP16 products fits
        // in FP32. Unlike BF16 or FP32, narrowing these arguments to their
        // actual storage domain gives a static range certificate.
        if specs[self.a.slot].dtype == DType::F16 && specs[self.b.slot].dtype == DType::F16 {
            return None;
        }
        let rank = self.axis_order.len();
        let k = self.a.shape[rank - 1];
        let operands = [
            (&self.a, rank - 1, rank - 2, specs[self.a.slot].dtype),
            (&self.b, rank - 2, rank - 1, specs[self.b.slot].dtype),
        ];
        let mut bounds = |view: &MatrixView, axis: usize, output_axis: usize| {
            let mut shape = view.shape.clone();
            shape[axis] = 1;
            let mut map = self
                .axis_order
                .iter()
                .copied()
                .map(Some)
                .collect::<Vec<_>>();
            for (i, slot) in map.iter_mut().enumerate() {
                if i == axis || (i < rank - 2 && view.axes[i].is_none()) {
                    *slot = None;
                }
            }
            map[output_axis] = Some(self.axis_order[output_axis]);
            let slot = specs.len();
            // CubeK MaxAbs stores its result in the input storage format.
            // The consumer explicitly extends each bound for its FP32 comparison.
            specs.push(TensorSpec {
                shape,
                dtype: specs[view.slot].dtype,
            });
            (
                MaxAbs {
                    view: view.clone(),
                    axis,
                    out: slot,
                },
                map,
            )
        };
        // Finite binary16 values fit well below the symmetric safety limit for
        // every supported K. Only operands with a wider exponent need a scan.
        let mut summaries = Vec::new();
        let mut axes = Vec::new();
        for (view, axis, output_axis, dtype) in operands {
            if dtype != DType::F16 {
                let (summary, map) = bounds(view, axis, output_axis);
                summaries.push(summary);
                axes.push(map);
            }
        }
        let limit = ((f64::from(f32::MAX) / (2. * k as f64)).sqrt() as f32).to_bits();
        Some((
            summaries,
            RangeGuard {
                axes,
                limit: Literal {
                    dtype: DType::F32,
                    bits: limit.into(),
                },
            },
        ))
    }
    pub(super) fn launch(&self, buffers: &[Option<CubeFusionHandle>]) -> Option<CubeFusionHandle> {
        // The scalar payload performs this widening before multiplication.
        let widen = |v: CubeTensor| {
            if v.dtype == DType::F32 {
                v
            } else {
                cast(v, DType::F32)
            }
        };
        let a = self.a.tensor(buffers)?;
        let b = self.b.tensor(buffers)?;
        // A binary16 product has at most 22 significant bits, and its
        // finite exponent range fits binary32, including subnormal inputs.
        // CubeK derives the accumulator type from the FP32 destination.
        let (a, b) = if a.dtype == DType::F16 && b.dtype == DType::F16 {
            (a, b)
        } else {
            (widen(a), widen(b))
        };
        // CubeK's matrix leading dimension needs one contiguous inner axis.
        // An ordinary Linalg input may be strided along both matrix axes.
        let packed_if_needed = |v: CubeTensor| {
            let rank = v.meta.num_dims();
            if v.meta.strides[rank - 2] != 1 && v.meta.strides[rank - 1] != 1 {
                burn_cubecl::kernel::into_contiguous(v)
            } else {
                v
            }
        };
        let a = packed_if_needed(a);
        let b = if let Some(pad) = self.padding {
            let rank = b.meta.num_dims();
            let mut shape = b.meta.shape.clone();
            let ranges: Vec<_> = shape.iter().map(|&n| Slice::from(0..n)).collect();
            shape[rank - 1] += pad.extra;
            let packed = burn_cubecl::ops::numeric::zeros_client(
                b.client.clone(),
                b.device.clone(),
                shape,
                b.dtype,
            );
            burn_cubecl::CubeBackend::float_slice_assign(packed, &ranges, b)
        } else {
            packed_if_needed(b)
        };
        let product = untile(matmul(a, b, None, MatmulStrategy::default(), DType::F32).ok()?);
        // The original tensor shape crops the unobserved columns; retain
        // the physical pitch when exposing the result in Linalg axis order.
        let strides: Strides = self
            .result_order
            .iter()
            .map(|&i| product.meta.strides[i])
            .collect();
        let mut out = CubeFusionHandle::from(product);
        out.strides = strides;
        Some(out)
    }
}

/// All and only the participating scalar instructions must be consumed.
/// In particular, truncations, use of a bias or other reducer payloads are
/// left to the ordered loop lowering.
fn multiply_add(
    ctx: &Context,
    block: pliron_linalg::pliron::context::Ptr<pliron_linalg::pliron::basic_block::BasicBlock>,
) -> bool {
    fn matches(
        ctx: &Context,
        block: pliron_linalg::pliron::context::Ptr<pliron_linalg::pliron::basic_block::BasicBlock>,
    ) -> Option<()> {
        let b = block.deref(ctx);
        let [x, y, acc]: [_; 3] = b.arguments().collect::<Vec<_>>().try_into().ok()?;
        let wide = ElementType::F32.native(ctx);
        if acc.get_type(ctx) != wide {
            return None;
        }
        let mut inst = b.iter(ctx).collect::<Vec<_>>();
        let term = inst.pop()?;
        if !Operation::is_op::<YieldOp>(term, ctx) || term.deref(ctx).get_num_operands() != 1 {
            return None;
        }
        let add = inst.pop()?;
        if !Operation::is_op::<AddFOp>(add, ctx)
            || !add.deref(ctx).attributes.0.is_empty()
            || term.deref(ctx).get_operand(0) != add.deref(ctx).get_result(0)
        {
            return None;
        }
        let mul = inst.pop()?;
        if !Operation::is_op::<MulFOp>(mul, ctx) || !mul.deref(ctx).attributes.0.is_empty() {
            return None;
        }
        let operands = |op: pliron_linalg::pliron::context::Ptr<Operation>| -> [Value; 2] {
            [op.deref(ctx).get_operand(0), op.deref(ctx).get_operand(1)]
        };
        let p = mul.deref(ctx).get_result(0);
        let sum = operands(add);
        if sum != [acc, p] && sum != [p, acc] {
            return None;
        }
        let mut xy = [x, y];
        for op in inst {
            if !Operation::is_op::<ExtFOp>(op, ctx) || !op.deref(ctx).attributes.0.is_empty() {
                return None;
            }
            let a = op.deref(ctx).get_operand(0);
            let at = xy.iter().position(|&x| x == a && x.get_type(ctx) != wide)?;
            let t = op.deref(ctx).get_result(0);
            if t.get_type(ctx) != wide {
                return None;
            }
            xy[at] = t;
        }
        let product = operands(mul);
        (xy.iter().all(|x| x.get_type(ctx) == wide) && (product == xy || product == [xy[1], xy[0]]))
            .then_some(())
    }
    matches(ctx, block).is_some()
}
