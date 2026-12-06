//! Burn matrix execution, output comparisons and test device selection.
use burn::tensor::{Device, Tensor, TensorData};
use burn_cubecl::CubeDevice;
use burn_std::DType;
use serde::{Deserialize, Serialize};
use std::{env, process::Command};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tol {
    atol: f64,
    rtol: f64,
}

impl Tol {
    pub const EXACT: Self = Self::new(0., 0.);
    pub const fn new(atol: f64, rtol: f64) -> Self {
        Self { atol, rtol }
    }
    pub fn accepts(self, actual: f32, expected: f64) -> bool {
        if expected.is_nan() {
            return actual.is_nan();
        }
        if expected.is_infinite() {
            return f64::from(actual) == expected;
        }
        actual.is_finite()
            && (f64::from(actual) - expected).abs() <= self.atol + self.rtol * expected.abs()
    }
}

pub(crate) fn cube_device() -> CubeDevice {
    match env::var("MINI_NEPTUNE_TEST_DEVICE").as_deref() {
        Err(env::VarError::NotPresent) | Ok("wgpu") => CubeDevice::Wgpu(Default::default()),
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        Ok("metal") => CubeDevice::Metal(Default::default()),
        value => panic!(
            "unsupported MINI_NEPTUNE_TEST_DEVICE {value:?}; use wgpu or enable native Metal on Apple"
        ),
    }
}

const WORKER: &str = "MINI_NEPTUNE_MATRIX_WORKER";
const RESULT: &str = "NEPTUNE_MATRIX_RESULT=";

pub fn device() -> Device {
    let cube = cube_device();
    let client = cube.client();
    let dev: Device = burn_dispatch::DispatchDevice::Cube(cube).into();
    eprintln!(
        "matrix device: {} on {}, BF16 advertised: {}",
        client.name(),
        client.properties().identity.name,
        dev.supports_dtype(DType::BF16)
    );
    dev
}

/// Matrix profiles for functions taking FP32 tensors. Other dimensions between the
/// first and last are singleton; each operand gets distinct, deterministic data.
pub const DEFAULT_SHAPES: [(&str, [usize; 2]); 3] = [
    ("128x256", [128, 256]),
    ("257x4097", [257, 4097]),
    ("4096x4096", [4096, 4096]),
];

pub fn fixture_tensor<const D: usize>(
    dev: &Device,
    [rows, cols]: [usize; 2],
    operand: usize,
) -> Tensor<D> {
    let dims: [usize; D] = std::array::from_fn(|axis| {
        if axis + 1 == D {
            cols
        } else if axis == 0 {
            rows
        } else {
            1
        }
    });
    let size = dims.iter().product();
    let values: Vec<f32> = (0..size)
        .map(|i| ((13 * i + i / cols + 17 * operand) % 41) as f32 * 0.25 - 5.)
        .collect();
    Tensor::from_data(TensorData::new(values, dims), (dev, DType::F32))
}

pub trait IntoOutputs {
    fn into_outputs(self) -> Vec<Output>;
}

impl<const D: usize> IntoOutputs for Tensor<D> {
    fn into_outputs(self) -> Vec<Output> {
        vec![Output::read("output", self)]
    }
}

impl<const A: usize, const B: usize> IntoOutputs for (Tensor<A>, Tensor<B>) {
    fn into_outputs(self) -> Vec<Output> {
        vec![
            Output::read("output_0", self.0),
            Output::read("output_1", self.1),
        ]
    }
}

impl IntoOutputs for Output {
    fn into_outputs(self) -> Vec<Output> {
        vec![self]
    }
}

impl IntoOutputs for Vec<Output> {
    fn into_outputs(self) -> Vec<Output> {
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Route {
    One,      // The existing contract: exactly one claimed Burn region, zero replays.
    NoRegion, // The region was left to Burn without plugin replay.
    Replay,   // Selected candidate declined at execution; the original ops ran once.
    Target,   // Capability target: at least one Neptune region, zero replays.
    Observe,  // Only numerical semantics specified. Partial hits can be meaningful here.
}

pub struct Output {
    name: String,
    shape: Vec<usize>,
    dtype: DType,
    values: Vec<f32>,
    issues: Vec<String>,
}

pub fn out<const D: usize>(name: &str, tensor: Tensor<D>, expected_shape: [usize; D]) -> Output {
    let mut output = Output::read(name, tensor);
    if output.shape != expected_shape {
        output.issues.push(format!(
            "expected shape {expected_shape:?}, got {:?}",
            output.shape
        ));
    }
    output
}

impl Output {
    fn read<const D: usize>(name: &str, tensor: Tensor<D>) -> Self {
        let data = tensor.into_data();
        let shape = data.shape().as_slice().to_vec();
        let dtype = data.dtype();
        let mut issues = Vec::new();
        if !matches!(dtype, DType::F32 | DType::BF16 | DType::F16) {
            issues.push(format!(
                "unsupported output dtype for FP32 wire comparison: {dtype:?}"
            ));
        }
        let values = data.convert::<f32>().try_to_vec().unwrap();
        Output {
            name: name.to_owned(),
            shape,
            dtype,
            values,
            issues,
        }
    }
    pub fn expect_dtype(mut self, expected: DType) -> Self {
        if self.dtype != expected {
            self.issues
                .push(format!("expected dtype {expected:?}, got {:?}", self.dtype));
        }
        self
    }
    pub fn expect_values(mut self, expected: &[f64], tol: Tol) -> Self {
        if self.values.len() != expected.len() {
            self.issues.push(format!(
                "expected {} reference values, got {}",
                expected.len(),
                self.values.len()
            ));
            return self;
        }
        self.expect_slice(0, expected, tol)
    }
    pub fn expect_slice(mut self, offset: usize, expected: &[f64], tol: Tol) -> Self {
        let Some(actual) = self.values.get(offset..offset + expected.len()) else {
            self.issues.push(format!(
                "reference slice of length {} at {offset} exceeds actual length {}",
                expected.len(),
                self.values.len()
            ));
            return self;
        };
        if let Some((i, (&got, &want))) = actual
            .iter()
            .zip(expected)
            .enumerate()
            .find(|(_, (a, b))| !tol.accepts(**a, **b))
        {
            let mut index = offset + i;
            let mut coord = vec![0; self.shape.len()];
            for (axis, &size) in self.shape.iter().enumerate().rev() {
                coord[axis] = index % size;
                index /= size;
            }
            self.issues.push(format!(
                "reference at {coord:?}: actual={got:?}, expected={want:?} ({tol:?})"
            ));
        }
        self
    }
}

#[derive(Deserialize, Serialize)]
struct WireOutput {
    name: String,
    shape: Vec<usize>,
    dtype: String,
    bits: Vec<u32>,
    issues: Vec<String>,
}

#[derive(Deserialize, Serialize)]
struct Observation {
    variant: String,
    route: Route,
    tolerance: Tol,
    regions: u64,
    replays: u64,
    outputs: Vec<WireOutput>,
}

pub struct Matrix {
    device: Device,
    variant: Option<String>,
    observations: Vec<Observation>,
}

impl Matrix {
    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn selects(&self, variant: &str) -> bool {
        self.variant
            .as_deref()
            .is_none_or(|selected| selected == variant)
    }

    pub fn case(
        &mut self,
        variant: impl AsRef<str>,
        route: Route,
        tolerance: Tol,
        graph: impl FnOnce(&Device) -> Vec<Output>,
    ) {
        let variant = variant.as_ref();
        if !self.selects(variant) {
            return;
        }
        assert!(
            !self.observations.iter().any(|c| c.variant == variant),
            "duplicate variant {variant}"
        );
        self.device.sync().unwrap();
        let before = crate::stats();
        let outputs = graph(&self.device);
        self.device.sync().unwrap();
        let after = crate::stats();
        assert!(
            !outputs.is_empty(),
            "{variant} must return a visible output"
        );
        let outputs = outputs
            .into_iter()
            .map(|o| WireOutput {
                name: o.name,
                shape: o.shape,
                dtype: format!("{:?}", o.dtype),
                bits: o.values.into_iter().map(f32::to_bits).collect(),
                issues: o.issues,
            })
            .collect();
        self.observations.push(Observation {
            variant: variant.into(),
            route,
            tolerance,
            regions: after.fused_regions - before.fused_regions,
            replays: after.fallback - before.fallback,
            outputs,
        });
    }
}

fn worker(test: &str, mode: &str) -> Vec<Observation> {
    let output = Command::new(env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env(WORKER, mode)
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(
        output.status.success(),
        "{test} [{mode}] process {}\n{}\n{}",
        output.status,
        stdout,
        String::from_utf8_lossy(&output.stderr)
    );
    let result = stdout
        .lines()
        .find_map(|s| s.strip_prefix(RESULT))
        .unwrap_or_else(|| panic!("{test} [{mode}] returned no observations\n{stdout}"));
    serde_json::from_str(result).unwrap()
}

fn compare(actual: &Observation, baseline: &Observation, issues: &mut Vec<String>) {
    assert_eq!(actual.variant, baseline.variant);
    assert_eq!(actual.route, baseline.route);
    assert_eq!(actual.tolerance, baseline.tolerance);
    assert_eq!(
        baseline.regions + baseline.replays,
        0,
        "ordinary Burn worker ran the plugin"
    );
    if actual.outputs.len() != baseline.outputs.len() {
        issues.push(format!(
            "{}/output count {} vs {}",
            actual.variant,
            actual.outputs.len(),
            baseline.outputs.len()
        ));
        return;
    }
    for (got, want) in actual.outputs.iter().zip(&baseline.outputs) {
        let label = format!("{}/{}", actual.variant, got.name);
        for (mode, out) in [("Burn", want), ("Neptune", got)] {
            issues.extend(out.issues.iter().map(|e| format!("{label} [{mode}] {e}")));
        }
        if got.name != want.name
            || got.shape != want.shape
            || got.dtype != want.dtype
            || got.bits.len() != want.bits.len()
        {
            issues.push(format!(
                "{label}: output schema {:?}/{:?}/{} vs {}/{:?}/{}",
                got.name, got.shape, got.dtype, want.name, want.shape, want.dtype
            ));
            continue;
        }
        for (i, (&a, &b)) in got.bits.iter().zip(&want.bits).enumerate() {
            let (a, b) = (f32::from_bits(a), f32::from_bits(b));
            if !actual.tolerance.accepts(a, f64::from(b)) {
                let mut index = i;
                let mut coord = vec![0; got.shape.len()];
                for (axis, &size) in got.shape.iter().enumerate().rev() {
                    coord[axis] = index % size;
                    index /= size;
                }
                issues.push(format!(
                    "{label} {:?} {} at {coord:?}: Neptune={a:?}, Burn={b:?}, {:?}",
                    got.shape, got.dtype, actual.tolerance
                ));
                break;
            }
        }
    }
}

pub fn run(test: &str, cases: fn(&mut Matrix), routing: bool) {
    // module_path! begins with the integration crate name, while libtest filters do not.
    let test = test.split_once("::").unwrap().1;
    if let Ok(mode) = env::var(WORKER) {
        match mode.as_str() {
            "burn" => (),
            "neptune" => {
                crate::install().unwrap();
                crate::install().unwrap(); // Registration is idempotent.
            }
            _ => panic!("invalid {WORKER}={mode}"),
        }
        let mut m = Matrix {
            device: device(),
            variant: env::var("MINI_NEPTUNE_TEST_VARIANT").ok(),
            observations: vec![],
        };
        cases(&mut m);
        assert!(
            !m.observations.is_empty(),
            "{test}: no matching variant {:?}",
            m.variant
        );
        if routing {
            for observation in &mut m.observations {
                observation.outputs.clear();
            }
        }
        println!(
            "\n{RESULT}{}",
            serde_json::to_string(&m.observations).unwrap()
        );
        return;
    }
    let mut issues = Vec::new();
    let subject = worker(test, "neptune");
    let baseline = (!routing).then(|| worker(test, "burn"));
    if let Some(ref baseline) = baseline {
        assert_eq!(subject.len(), baseline.len());
    }
    for (i, case) in subject.iter().enumerate() {
        let mark = issues.len();
        if let Some(ref baseline) = baseline {
            compare(case, &baseline[i], &mut issues);
        } else {
            let hit = case.regions;
            let replay = case.replays;
            let ok = match case.route {
                Route::One => hit == 1 && replay == 0,
                Route::NoRegion => hit == 0 && replay == 0,
                Route::Replay => hit == 0 && replay == 1,
                Route::Target => hit > 0 && replay == 0,
                Route::Observe => true,
            };
            if !ok {
                issues.push(format!(
                    "{}: expected {:?}, observed accepted={hit}, replayed={replay}",
                    case.variant, case.route
                ));
            }
        }
        let verdict = if issues.len() > mark {
            "FAIL"
        } else if routing && case.route == Route::Observe {
            "OBSERVE"
        } else {
            "PASS"
        };
        println!(
            "matrix\t{test}\t{}\t{verdict}\t{:?}\tregions={}\treplays={}",
            case.variant, case.route, case.regions, case.replays
        );
    }
    assert!(issues.is_empty(), "{test}:\n{}", issues.join("\n"));
}
