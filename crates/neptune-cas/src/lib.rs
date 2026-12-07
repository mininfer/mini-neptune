//! Fuse a graph of same-domain reductions into a single executable fold.
//! Lean builds a solution with proofs of closure, equivalence, associativity
//! and commutativity. Wire v4 carries only its executable plan.
//!
//! Wire v4 uses little-endian fields and u16 lengths. Each successful reply
//! echoes the request before the program, binding every expression and input fact.

mod define;
pub use define::{CoreExpr, FoldPlan, FoldProblem, RejectReason, ValueDomain, VarRole};
use std::{collections::BTreeSet, ffi::c_void, slice};

const WIDTH: usize = 64;
const BYTE_LIMIT: usize = 1 << 20;
const NODES: usize = 8192; // per request or plan, excluding the byte-for-byte request echo
const DEPTH: usize = 64;

/// Fuse the graph into a single fold whose finish vector computes the requested
/// outputs in order. The returned program no longer references source producers.
pub fn solve(problem: &FoldProblem) -> Result<FoldPlan, RejectReason> {
    let request = encode(problem)?;
    let reply = call_lean(&request.bytes).ok_or(RejectReason::Unavailable)?;
    decode(problem, &request, &reply).inspect_err(|reason| {
        if std::env::var_os("NEPTUNE_TRACE_CAS").is_some() {
            eprintln!("[NeptuneCAS] {reason:?}: {problem:?}");
        }
    })
}

#[derive(Clone, Copy)]
enum Phase {
    Singleton,
    Merge,
    Finish,
    Output,
}

impl Phase {
    fn allows(self, role: VarRole, width: usize, earlier: &[FoldPlan]) -> bool {
        use VarRole::*;
        match role {
            Producer(i, k) => earlier
                .get(usize::from(i))
                .is_some_and(|fold| usize::from(k) < fold.finish.len()),
            Invariant(_) => true,
            ElemInput(_) => matches!(self, Self::Singleton),
            Left(i) => matches!(self, Self::Merge | Self::Finish) && usize::from(i) < width,
            Right(i) => matches!(self, Self::Merge) && usize::from(i) < width,
            LeftCount => matches!(self, Self::Merge | Self::Finish),
            RightCount => matches!(self, Self::Merge),
        }
    }
}

impl FoldPlan {
    fn programs(&self) -> [(Phase, &[CoreExpr]); 3] {
        [
            (Phase::Singleton, &self.singleton),
            (Phase::Merge, &self.merge),
            (Phase::Finish, &self.finish),
        ]
    }
}

fn encode(p: &FoldProblem) -> WireResult<Writer> {
    let mut w = Writer {
        bytes: b"NQ\x04\x00".to_vec(),
        inputs: BTreeSet::new(),
        fuel: NODES,
    };
    w.count(p.domains.len(), WIDTH)?;
    let mut seen = BTreeSet::new();
    for &(role, facts) in &p.domains {
        require(
            matches!(role, VarRole::ElemInput(_) | VarRole::Invariant(_)) && seen.insert(role),
        )?;
        w.role(role)?;
        w.put(&[domain_bits(facts)])?;
    }
    require(!p.folds.is_empty() && !p.outputs.is_empty())?;
    w.count(p.folds.len(), WIDTH)?;
    for (i, fold) in p.folds.iter().enumerate() {
        let n = fold.singleton.len();
        require(n == fold.merge.len())?;
        for (phase, exprs) in fold.programs() {
            require(!exprs.is_empty())?;
            w.count(exprs.len(), WIDTH)?;
            for e in exprs {
                w.expr(e, DEPTH, &|role| phase.allows(role, n, &p.folds[..i]))?;
            }
        }
    }
    w.count(p.outputs.len(), WIDTH)?;
    for e in &p.outputs {
        w.expr(e, DEPTH, &|role| Phase::Output.allows(role, 0, &p.folds))?;
    }
    Ok(w)
}

fn decode(p: &FoldProblem, request: &Writer, reply: &[u8]) -> WireResult<FoldPlan> {
    require(reply.len() <= BYTE_LIMIT)?;
    let mut r = Reader {
        rest: reply,
        fuel: NODES,
    };
    require(&r.take::<3>()? == b"NR\x04")?;
    match r.byte()? {
        0 => {
            let reason = r.reason()?;
            require(r.rest.is_empty())?;
            return Err(reason);
        }
        1 => (),
        _ => return Err(RejectReason::InvalidProblem),
    }
    r.rest = r
        .rest
        .strip_prefix(request.bytes.as_slice())
        .ok_or(RejectReason::InvalidProblem)?;
    let mut program = |phase: Phase, width| {
        r.list(WIDTH, |r| {
            r.expr(DEPTH, &|role| {
                phase.allows(role, width, &[])
                    && match role {
                        VarRole::ElemInput(_) | VarRole::Invariant(_) => {
                            request.inputs.contains(&role)
                        }
                        _ => true,
                    }
            })
        })
    };
    let singleton = program(Phase::Singleton, 0)?;
    let n = singleton.len();
    let merge = program(Phase::Merge, n)?;
    let finish = program(Phase::Finish, n)?;
    require(r.rest.is_empty() && n > 0 && merge.len() == n && finish.len() == p.outputs.len())?;
    Ok(FoldPlan {
        singleton,
        merge,
        finish,
    })
}

unsafe extern "C" {
    fn neptune_cas_call(
        req: *const u8,
        len: usize,
        ctx: *mut c_void,
        copy: unsafe extern "C" fn(*mut c_void, *const u8, usize),
    );
}

unsafe extern "C" fn copy_response(ctx: *mut c_void, data: *const u8, len: usize) {
    let mut bytes = Vec::new();
    if bytes.try_reserve_exact(len).is_err() {
        return;
    }
    // SAFETY: the shim holds a live, size-checked Lean ByteArray through this callback.
    bytes.extend_from_slice(unsafe { slice::from_raw_parts(data, len) });
    // SAFETY: `call_lean` lends this unique output slot to the synchronous shim.
    unsafe { *ctx.cast::<Option<Vec<u8>>>() = Some(bytes) };
}

/// Calls the embedded solver. A rejected transfer is distinct from a valid empty reply.
fn call_lean(req: &[u8]) -> Option<Vec<u8>> {
    let mut response: Option<Vec<u8>> = None;
    // SAFETY: neither pointer is retained; the callback runs on this thread before return.
    unsafe {
        neptune_cas_call(
            req.as_ptr(),
            req.len(),
            (&raw mut response).cast(),
            copy_response,
        );
    }
    response
}

type WireResult<T> = Result<T, RejectReason>;

fn require(ok: bool) -> WireResult<()> {
    ok.then_some(()).ok_or(RejectReason::InvalidProblem)
}

fn domain_bits(d: ValueDomain) -> u8 {
    d.non_negative as u8
        | (d.strictly_positive as u8) << 1
        | (d.fp_provably_nonzero as u8) << 2
        | (d.monotonic_non_decreasing as u8) << 3
}

struct Writer {
    bytes: Vec<u8>,
    // Only expression references bind inputs. A domain declaration alone cannot
    // authorize a read from a slot that the source never used.
    inputs: BTreeSet<VarRole>,
    fuel: usize,
}

impl Writer {
    fn put(&mut self, bytes: &[u8]) -> WireResult<()> {
        require(bytes.len() <= BYTE_LIMIT - self.bytes.len())?;
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }

    fn count(&mut self, len: usize, limit: usize) -> WireResult<()> {
        require(len <= limit)?;
        self.put(
            &u16::try_from(len)
                .map_err(|_| RejectReason::InvalidProblem)?
                .to_le_bytes(),
        )
    }

    fn role(&mut self, r: VarRole) -> WireResult<()> {
        let (tag, i) = match r {
            VarRole::ElemInput(i) => (3, i),
            VarRole::Invariant(i) => (4, i),
            VarRole::Producer(fold, output) => {
                self.put(&[6])?;
                self.put(&fold.to_le_bytes())?;
                return self.put(&output.to_le_bytes());
            }
            VarRole::Left(i) => (7, i),
            VarRole::Right(i) => (8, i),
            VarRole::LeftCount => return self.put(&[9]),
            VarRole::RightCount => return self.put(&[10]),
        };
        self.put(&[tag])?;
        self.put(&i.to_le_bytes())
    }

    fn expr(
        &mut self,
        e: &CoreExpr,
        depth: usize,
        role_ok: &impl Fn(VarRole) -> bool,
    ) -> WireResult<()> {
        use CoreExpr::*;
        if depth == 0 || self.fuel == 0 {
            return Err(RejectReason::UnsupportedExpression);
        }
        self.fuel -= 1;
        let tag = match e {
            Role(_) => 0,
            Lit(..) => 1,
            Neg(_) => 2,
            Recip(_) => 3,
            Exp(_) => 4,
            Ln(_) => 5,
            Sqrt(_) => 6,
            Rsqrt(_) => 7,
            Abs(_) => 8,
            Add(..) => 9,
            Sub(..) => 10,
            Mul(..) => 11,
            Div(..) => 12,
            Max(..) => 13,
            Min(..) => 14,
            Powi(..) => 15,
            Select(..) => 16,
            Opaque(..) => 17,
            Lt(..) => 18,
            Le(..) => 19,
        };
        self.put(&[tag])?;
        let child = |w: &mut Self, e: &CoreExpr| w.expr(e, depth - 1, role_ok);
        match e {
            Role(r) => {
                require(role_ok(*r))?;
                if matches!(r, VarRole::ElemInput(_) | VarRole::Invariant(_)) {
                    self.inputs.insert(*r);
                }
                self.role(*r)
            }
            Lit(m, k) => {
                require(e.literal_f64().is_some())?;
                self.put(&m.to_le_bytes())?;
                self.put(&k.to_le_bytes())
            }
            Neg(a) | Recip(a) | Exp(a) | Ln(a) | Sqrt(a) | Rsqrt(a) | Abs(a) => child(self, a),
            Add(a, b)
            | Sub(a, b)
            | Mul(a, b)
            | Div(a, b)
            | Max(a, b)
            | Min(a, b)
            | Lt(a, b)
            | Le(a, b) => {
                child(self, a)?;
                child(self, b)
            }
            Powi(a, k) => {
                require(k.unsigned_abs() <= 64)?;
                self.put(&k.to_le_bytes())?;
                child(self, a)
            }
            Select(c, t, f) => {
                child(self, c)?;
                child(self, t)?;
                child(self, f)
            }
            Opaque(id, args) => {
                require(matches!(args.len(), 1 | 2))?;
                self.put(&[args.len() as u8])?;
                self.put(&id.to_le_bytes())?;
                args.iter().try_for_each(|a| child(self, a))
            }
        }
    }
}

struct Reader<'a> {
    rest: &'a [u8],
    fuel: usize,
}

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> WireResult<[u8; N]> {
        let (field, rest) = self
            .rest
            .split_first_chunk::<N>()
            .ok_or(RejectReason::InvalidProblem)?;
        self.rest = rest;
        Ok(*field)
    }
    fn byte(&mut self) -> WireResult<u8> {
        Ok(self.take::<1>()?[0])
    }
    fn u16(&mut self) -> WireResult<u16> {
        Ok(u16::from_le_bytes(self.take()?))
    }
    fn list<T>(
        &mut self,
        max: usize,
        mut read: impl FnMut(&mut Self) -> WireResult<T>,
    ) -> WireResult<Vec<T>> {
        let n = usize::from(self.u16()?);
        require(n <= max && n <= self.rest.len())?;
        (0..n).map(|_| read(self)).collect()
    }
    fn role(&mut self) -> WireResult<VarRole> {
        Ok(match self.byte()? {
            3 => VarRole::ElemInput(self.u16()?),
            4 => VarRole::Invariant(self.u16()?),
            7 => VarRole::Left(self.u16()?),
            8 => VarRole::Right(self.u16()?),
            9 => VarRole::LeftCount,
            10 => VarRole::RightCount,
            _ => return Err(RejectReason::InvalidProblem),
        })
    }
    fn expr(&mut self, depth: usize, role_ok: &impl Fn(VarRole) -> bool) -> WireResult<CoreExpr> {
        use CoreExpr::*;
        require(depth != 0 && self.fuel != 0)?;
        self.fuel -= 1;
        let child = |r: &mut Self| r.expr(depth - 1, role_ok).map(Box::new);
        Ok(match self.byte()? {
            0 => {
                let role = self.role()?;
                require(role_ok(role))?;
                Role(role)
            }
            1 => {
                let lit = Lit(
                    i64::from_le_bytes(self.take()?),
                    i32::from_le_bytes(self.take()?),
                );
                require(lit.literal_f64().is_some())?;
                lit
            }
            2 => Neg(child(self)?),
            3 => Recip(child(self)?),
            4 => Exp(child(self)?),
            5 => Ln(child(self)?),
            6 => Sqrt(child(self)?),
            7 => Rsqrt(child(self)?),
            8 => Abs(child(self)?),
            9 => Add(child(self)?, child(self)?),
            10 => Sub(child(self)?, child(self)?),
            11 => Mul(child(self)?, child(self)?),
            12 => Div(child(self)?, child(self)?),
            13 => Max(child(self)?, child(self)?),
            14 => Min(child(self)?, child(self)?),
            15 => {
                let k = i32::from_le_bytes(self.take()?);
                require(k.unsigned_abs() <= 64)?;
                Powi(child(self)?, k)
            }
            16 => Select(child(self)?, child(self)?, child(self)?),
            // Opaque applications and ordered comparisons are source-only.
            _ => return Err(RejectReason::InvalidProblem),
        })
    }
    fn reason(&mut self) -> WireResult<RejectReason> {
        use RejectReason::*;
        Ok(match self.byte()? {
            0 => InvalidProblem,
            2 => UnsupportedExpression,
            5 => NonSeparableExpression,
            7 => DomainViolation,
            8 => HomomorphismCheckFailed,
            _ => return Err(InvalidProblem),
        })
    }
}
