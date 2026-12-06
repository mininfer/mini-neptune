//! Algebraic repair of partially accumulated reductions using the embedded Lean solver.
//! Rust records source operations and evidence without doing symbolic inversion or
//! simplifying away domain obligations. Numerical evaluation is confined to tests.

//!
//! NeptuneCAS wire v1 (the other endpoint is `lean/Define/Wire.lean`). Fixed-width
//! little endian integers, two's-complement signed fields, u16-counted lists, prefix
//! trees with ordered children. The ByteArray length frames exactly one message.
//!
//! `NQ 01 00`: consumer, producers, countExact, domains, source, means, maxs, sums.
//! State roles index the problem's producer list.
//! `NR 01` + reject(0): reason; solved(1): kind, consumer, producers, h, source,
//! guards; needs(2): list of (centered:u16, total:u16, term). The kind tag
//! classifies the returned formula.

pub mod define;

pub use define::{
    AuxBasisExpr, CoreExpr, MonoidKind, RejectReason, RepairPlan, RepairProblem, SafeGuardKind,
    ValueDomain, VarRole, VerifiedRepairKind,
};

use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    ffi::c_void,
    slice,
};

/// Solve a repair from the source expression and the producer facts proved by the importer.
pub fn solve_or_plan_repair(problem: &RepairProblem) -> Result<RepairPlan, RejectReason> {
    let plan = encode(problem).and_then(|request| {
        let reply = call_lean(&request).ok_or(RejectReason::Unavailable)?;
        decode(problem, &reply)
    });
    if let Err(reason) = &plan
        && std::env::var_os("NEPTUNE_TRACE_CAS").is_some()
    {
        eprintln!("[NeptuneCAS] {reason:?}: {problem:?}");
    }
    plan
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

const BYTE_LIMIT: usize = 1 << 20;
const NODES: usize = 8192; // shared by *all* trees in one message
const SOURCE_NODES: usize = 256;
const DEPTH: usize = 64;
const PRODUCERS: usize = 64;
const DOMAINS: usize = 1024;
const AUX_TERMS: usize = 256;

type WireResult<T> = Result<T, RejectReason>;

fn require(ok: bool) -> WireResult<()> {
    ok.then_some(()).ok_or(RejectReason::InvalidProblem)
}

// The wire numbering is independent of Rust discriminants and Lean constructor order.
const REDUCERS: [MonoidKind; 5] = [
    MonoidKind::Sum,
    MonoidKind::Prod,
    MonoidKind::Max,
    MonoidKind::Min,
    MonoidKind::Mean,
];

fn domain_bits(d: ValueDomain) -> u8 {
    d.non_negative as u8
        | (d.strictly_positive as u8) << 1
        | (d.fp_provably_nonzero as u8) << 2
        | (d.monotonic_non_decreasing as u8) << 3
}

// Element and invariant IDs can be sparse. Even an unconstrained input has a
// declaration (an empty domain); a numerical-looking name is never a binding.
fn source_role(old_limit: usize, r: VarRole, declared: impl FnOnce(VarRole) -> bool) -> bool {
    match r {
        VarRole::StateOld(i) => usize::from(i) < old_limit,
        VarRole::ElemInput(_) | VarRole::Invariant(_) => declared(r),
        _ => false,
    }
}

struct Writer {
    bytes: Vec<u8>,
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

    fn reducer(&mut self, m: MonoidKind) -> WireResult<()> {
        self.put(&[match m {
            MonoidKind::Sum => 0,
            MonoidKind::Prod => 1,
            MonoidKind::Max => 2,
            MonoidKind::Min => 3,
            MonoidKind::Mean => 4,
        }])
    }

    fn role(&mut self, r: VarRole) -> WireResult<()> {
        let (tag, i) = match r {
            VarRole::StateOld(i) => (0, i),
            VarRole::StateNew(i) => (1, i),
            VarRole::StateCountOld(i) => (2, i),
            VarRole::ElemInput(i) => (3, i),
            VarRole::Invariant(i) => (4, i),
            VarRole::Accumulator => return self.put(&[5]),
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

    fn source(
        &mut self,
        e: &CoreExpr,
        old_limit: usize,
        domains: &BTreeMap<VarRole, ValueDomain>,
    ) -> WireResult<()> {
        let reserved = self.fuel.saturating_sub(SOURCE_NODES);
        self.fuel -= reserved;
        self.expr(e, DEPTH, &|r| {
            source_role(old_limit, r, |r| domains.contains_key(&r))
        })?;
        self.fuel += reserved;
        Ok(())
    }

    fn problem(&mut self, p: &RepairProblem) -> WireResult<()> {
        let ps = &p.producer_monoids;
        require(
            p.consumer_monoid != MonoidKind::Mean
                && (!p.count_exact_bound_ok || ps.contains(&MonoidKind::Mean)),
        )?;
        self.reducer(p.consumer_monoid)?;
        self.count(ps.len(), PRODUCERS)?;
        for &m in ps {
            self.reducer(m)?;
        }
        self.put(&[p.count_exact_bound_ok as u8])?;
        self.count(p.domains.len(), DOMAINS)?;
        let mut domains = BTreeMap::new();
        for &(r, d) in &p.domains {
            require(
                domains.insert(r, d).is_none()
                    && match r {
                        VarRole::StateOld(i) | VarRole::StateNew(i) => usize::from(i) < ps.len(),
                        VarRole::StateCountOld(i) => {
                            ps.get(usize::from(i)) == Some(&MonoidKind::Mean)
                                && !d.strictly_positive
                                && !d.fp_provably_nonzero
                        }
                        VarRole::ElemInput(_) | VarRole::Invariant(_) => true,
                        VarRole::Accumulator => d == ValueDomain::default(),
                    },
            )?;
            self.role(r)?;
            self.put(&[domain_bits(d)])?;
        }
        for i in 0..ps.len() as u16 {
            // A prefix can occupy either state slot; do not strengthen just the new slot.
            let facts = |r| domains.get(&r).copied().unwrap_or_default();
            require(facts(VarRole::StateOld(i)) == facts(VarRole::StateNew(i)))?;
        }
        self.source(&p.elem_expr, ps.len(), &domains)?;
        let mut seen = BTreeSet::new();
        for (rows, kind) in [
            (&p.verified_mean_samples, MonoidKind::Mean),
            (&p.verified_max_samples, MonoidKind::Max),
        ] {
            self.count(rows.len(), ps.len())?;
            for &(i, q) in rows {
                require(
                    seen.insert(i)
                        && ps.get(usize::from(i)) == Some(&kind)
                        && domains.contains_key(&VarRole::ElemInput(q)),
                )?;
                self.put(&i.to_le_bytes())?;
                self.put(&q.to_le_bytes())?;
            }
        }
        self.count(p.verified_sum_terms.len(), ps.len())?;
        for (i, t) in &p.verified_sum_terms {
            require(seen.insert(*i) && ps.get(usize::from(*i)) == Some(&MonoidKind::Sum))?;
            self.put(&i.to_le_bytes())?;
            // A producer term cannot refer to its own result or a later producer.
            self.source(t, usize::from(*i), &domains)?;
        }
        Ok(())
    }
}

fn encode(problem: &RepairProblem) -> WireResult<Vec<u8>> {
    let mut w = Writer {
        bytes: b"NQ\x01\x00".to_vec(),
        fuel: NODES,
    };
    w.problem(problem)?;
    Ok(w.bytes)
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
    fn reducer(&mut self) -> WireResult<MonoidKind> {
        REDUCERS
            .get(self.byte()? as usize)
            .copied()
            .ok_or(RejectReason::InvalidProblem)
    }
    fn role(&mut self) -> WireResult<VarRole> {
        Ok(match self.byte()? {
            0 => VarRole::StateOld(self.u16()?),
            1 => VarRole::StateNew(self.u16()?),
            2 => VarRole::StateCountOld(self.u16()?),
            3 => VarRole::ElemInput(self.u16()?),
            4 => VarRole::Invariant(self.u16()?),
            5 => VarRole::Accumulator,
            _ => return Err(RejectReason::InvalidProblem),
        })
    }
    fn expr(&mut self, depth: usize) -> WireResult<CoreExpr> {
        use CoreExpr::*;
        require(depth != 0 && self.fuel != 0)?;
        self.fuel -= 1;
        let child = |r: &mut Self| r.expr(depth - 1).map(Box::new);
        Ok(match self.byte()? {
            0 => Role(self.role()?),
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
            17 => {
                let n = self.byte()?;
                require(matches!(n, 1 | 2))?;
                let id = u32::from_le_bytes(self.take()?);
                Opaque(
                    id,
                    (0..n)
                        .map(|_| self.expr(depth - 1))
                        .collect::<WireResult<_>>()?,
                )
            }
            18 => Lt(child(self)?, child(self)?),
            19 => Le(child(self)?, child(self)?),
            _ => return Err(RejectReason::InvalidProblem),
        })
    }
    fn guard(&mut self) -> WireResult<SafeGuardKind> {
        Ok(match self.byte()? {
            0 => SafeGuardKind::ZeroDiffWhenEqual {
                state_idx: self.u16()?,
            },
            1 => SafeGuardKind::ZeroElemAtAbsorbingIdentity {
                state_idx: self.u16()?,
            },
            2 => SafeGuardKind::ZeroExpProducts,
            _ => return Err(RejectReason::InvalidProblem),
        })
    }
    fn reason(&mut self) -> WireResult<RejectReason> {
        use RejectReason::*;
        Ok(match self.byte()? {
            0 => InvalidProblem,
            1 => NoStateDependency,
            2 => UnsupportedExpression,
            3 => AmbiguousRoot,
            4 => NoSolution,
            5 => NonSeparableExpression,
            6 => ImpureRepairCandidate,
            7 => DomainViolation,
            8 => HomomorphismCheckFailed,
            _ => return Err(InvalidProblem),
        })
    }
    fn solved(&mut self, p: &RepairProblem) -> WireResult<RepairPlan> {
        use VerifiedRepairKind::*;
        let kind = match self.byte()? {
            0 => General,
            1 => MultiplicativeAccumulator,
            2 => AuxiliaryBasis,
            _ => return Err(RejectReason::InvalidProblem),
        };
        require(self.reducer()? == p.consumer_monoid)?;
        require(self.list(PRODUCERS, Self::reducer)? == p.producer_monoids)?;
        require(match kind {
            General => matches!(
                p.consumer_monoid,
                MonoidKind::Prod | MonoidKind::Min | MonoidKind::Max
            ),
            MultiplicativeAccumulator | AuxiliaryBasis => p.consumer_monoid == MonoidKind::Sum,
        })?;

        let repair = self.expr(DEPTH)?;
        require(self.expr(DEPTH)? == p.elem_expr)?;
        require(
            repair.is_lowerable()
                && repair.roles().into_iter().all(|role| match role {
                    VarRole::StateOld(i) | VarRole::StateNew(i) => {
                        usize::from(i) < p.producer_monoids.len()
                    }
                    VarRole::StateCountOld(i) => {
                        kind == AuxiliaryBasis
                            && p.count_exact_bound_ok
                            && p.producer_monoids.get(usize::from(i)) == Some(&MonoidKind::Mean)
                    }
                    VarRole::Invariant(_) => p.domains.iter().any(|(r, _)| *r == role),
                    VarRole::Accumulator => true,
                    VarRole::ElemInput(_) => false,
                }),
        )?;

        let safeguards = self.list(2 * p.producer_monoids.len() + 1, Self::guard)?;
        let mut seen = BTreeSet::new();
        for guard in &safeguards {
            require(seen.insert(guard))?;
            require(match *guard {
                SafeGuardKind::ZeroDiffWhenEqual { state_idx } => matches!(
                    p.producer_monoids.get(usize::from(state_idx)),
                    Some(MonoidKind::Max | MonoidKind::Min)
                ),
                SafeGuardKind::ZeroElemAtAbsorbingIdentity { state_idx } => {
                    p.consumer_monoid == MonoidKind::Sum
                        && p.producer_monoids.get(usize::from(state_idx)) == Some(&MonoidKind::Max)
                        && seen.contains(&SafeGuardKind::ZeroDiffWhenEqual { state_idx })
                }
                SafeGuardKind::ZeroExpProducts => {
                    p.consumer_monoid == MonoidKind::Sum
                        && p.producer_monoids.contains(&MonoidKind::Max)
                }
            })?;
        }
        Ok(RepairPlan::Solved {
            repair,
            kind,
            safeguards,
        })
    }
    fn needs(&mut self, p: &RepairProblem) -> WireResult<Vec<AuxBasisExpr>> {
        require(p.consumer_monoid == MonoidKind::Sum)?;
        let rows = self.list(AUX_TERMS, |r| {
            let centered_degree = usize::from(r.u16()?);
            let total_degree = usize::from(r.u16()?);
            require((1..=32).contains(&total_degree) && centered_degree <= total_degree)?;
            let tree = r.expr(DEPTH)?;
            let roles = tree.roles();
            require(
                tree != p.elem_expr
                    && tree.is_lowerable()
                    && roles.iter().any(|r| matches!(r, VarRole::ElemInput(_)))
                    && roles.iter().all(|&r| {
                        source_role(p.producer_monoids.len(), r, |r| {
                            p.domains.iter().any(|(d, _)| *d == r)
                        })
                    }),
            )?;
            Ok(AuxBasisExpr {
                tree,
                centered_degree,
                total_degree,
            })
        })?;
        let degree = |r: &AuxBasisExpr| (r.centered_degree, r.total_degree);
        let mut seen = HashSet::new();
        require(
            !rows.is_empty()
                && rows.windows(2).all(|w| degree(&w[0]) <= degree(&w[1]))
                && rows.iter().all(|r| seen.insert(&r.tree)),
        )?;
        Ok(rows)
    }
}

/// Decode the reply against the request already validated by `encode`.
fn decode(problem: &RepairProblem, reply: &[u8]) -> WireResult<RepairPlan> {
    require(reply.len() <= BYTE_LIMIT && problem.producer_monoids.len() <= PRODUCERS)?;
    let mut r = Reader {
        rest: reply,
        fuel: NODES,
    };
    require(&r.take::<3>()? == b"NR\x01")?;
    let result = match r.byte()? {
        0 => Err(r.reason()?),
        1 => r.solved(problem),
        2 => Ok(RepairPlan::NeedsAuxiliary(r.needs(problem)?)),
        _ => return Err(RejectReason::InvalidProblem),
    };
    require(r.rest.is_empty())?; // applies to semantic rejections too
    result
}

#[cfg(test)]
mod tests;
