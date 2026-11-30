//! hetGPU backend: PTX -> WGSL compute shaders.
//!
//! The output runs on WebGPU directly, and on Vulkan through naga (WGSL ->
//! SPIR-V), which is also how it reaches the unkernel guest's Vulkan driver
//! (kwvk), itself a relay to the page's WebGPU.
//!
//! WebGPU has no physical pointers, no 64-bit integers and only structured
//! control flow, so the translation makes three choices:
//!
//! * Memory model: device memory is one flat storage buffer (`heap`, an
//!   `array<u32>`); a CUDA device pointer is a byte offset into it. `.shared`
//!   variables live in one `var<workgroup>` word array, `.local` ones in a
//!   `var<private>` one. Kernel parameters are in a uniform buffer (`kp`)
//!   behind a 16-byte header holding the grid size.
//! * Integers: registers of 64-bit integer types keep their low 32 bits.
//!   This is exact for add, sub, mul, shl, mul.wide and the bitwise ops, so
//!   address arithmetic on buffers below 4 GiB is exact; 64-bit right shifts,
//!   division and comparisons only see the low word (reported as warnings).
//! * Control flow: the PTX CFG is rebuilt into `loop`/`if` from dominator and
//!   post-dominator trees. Reducible CFGs whose loops have a single exit
//!   (plus any number of exits that return) are supported, which covers
//!   nvcc/clang output for structured CUDA. Barriers stay in the same place,
//!   so a kernel that is valid CUDA (barrier in block-uniform control flow)
//!   passes WGSL's uniformity analysis.

use ptx_parser as ast;
use ast::{ImmediateValue, Instruction, ParsedOperand, ScalarKind, ScalarType, StateSpace};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;

/// Bytes of the kernel-parameter header: `vec4<u32>(nctaid.x, nctaid.y,
/// nctaid.z, fold)`, where `fold != 0` means grid.x was folded into the
/// dispatch's z dimension in rows of `fold` workgroups.
pub const PARAM_HEADER_BYTES: u32 = 16;
/// WebGPU's `maxComputeWorkgroupsPerDimension` default.
pub const MAX_WORKGROUPS_PER_DIM: u32 = 65535;

type Op<'a> = ParsedOperand<&'a str>;
type Inst<'a> = Instruction<Op<'a>>;

#[derive(Debug, Clone)]
pub struct Param {
    pub name: String,
    pub offset: u32,
    pub size: u32,
}

#[derive(Debug, Clone)]
pub struct Kernel {
    pub name: String,
    pub params: Vec<Param>,
    /// Size of the CUDA-ABI parameter block (without the header).
    pub param_bytes: u32,
    pub shared_bytes: u32,
    pub dynamic_shared: bool,
    pub warnings: Vec<String>,
    template: String,
}

impl Kernel {
    /// The WGSL for one block size (`@workgroup_size` must be a constant).
    pub fn wgsl(&self, block: [u32; 3], dynamic_shared_bytes: u32) -> String {
        let words = (self.shared_bytes + dynamic_shared_bytes + 3) / 4;
        self.template
            .replace("__HG_WG__", &format!("{}u, {}u, {}u", block[0], block[1], block[2]))
            .replace("__HG_SMEM_WORDS__", &format!("{}", words.max(1)))
    }

    /// The WGSL with `__HG_WG__` (workgroup size) and `__HG_SMEM_WORDS__`
    /// (shared-memory words) still to fill in; [`Kernel::wgsl`] does that.
    pub fn template(&self) -> &str {
        &self.template
    }

    /// Size of the uniform buffer for this kernel's launches.
    pub fn uniform_bytes(&self) -> u32 {
        (PARAM_HEADER_BYTES + self.param_bytes + 15) / 16 * 16
    }
}

#[derive(Debug, Clone)]
pub struct Module {
    pub kernels: Vec<Kernel>,
}

impl Module {
    pub fn kernel(&self, name: &str) -> Option<&Kernel> {
        self.kernels.iter().find(|k| k.name == name)
    }
}

#[derive(Debug)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

macro_rules! bail {
    ($($t:tt)*) => { return Err(Error(format!($($t)*))) };
}

type Result<T> = std::result::Result<T, Error>;

/// Translates every `.entry` of a PTX module.
pub fn translate(ptx: &str) -> Result<Module> {
    let module = ast::parse_module_checked(ptx).map_err(|errs| {
        Error(format!(
            "PTX parse failed: {}",
            errs.iter()
                .take(5)
                .map(|e| format!("{e:?}"))
                .collect::<Vec<_>>()
                .join("; ")
        ))
    })?;
    let mut module_shared: Vec<&ast::Variable<&str>> = Vec::new();
    for d in &module.directives {
        if let ast::Directive::Variable(_, v) = d {
            match v.info.state_space {
                StateSpace::Shared => module_shared.push(v),
                StateSpace::Global | StateSpace::Const => bail!(
                    "module-level {:?} variable {} is not supported (no initialized device globals yet)",
                    v.info.state_space,
                    v.name
                ),
                _ => {}
            }
        }
    }
    let mut kernels = Vec::new();
    for d in &module.directives {
        if let ast::Directive::Method(_, f) = d {
            let ast::MethodName::Kernel(name) = f.func_directive.name else {
                continue;
            };
            let Some(body) = &f.body else { continue };
            let k = KernelBuilder::new(name, &module_shared)
                .build(&f.func_directive.input_arguments, body)
                .map_err(|e| Error(format!("kernel {name}: {}", e.0)))?;
            kernels.push(k);
        }
    }
    Ok(Module { kernels })
}

// ---------------------------------------------------------------------------
// Types and values

/// WGSL value types used for registers and expressions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ty {
    U,
    I,
    F,
    B,
}

impl Ty {
    fn wgsl(self) -> &'static str {
        match self {
            Ty::U => "u32",
            Ty::I => "i32",
            Ty::F => "f32",
            Ty::B => "bool",
        }
    }
}

fn kind_ty(t: ScalarType) -> Result<Ty> {
    Ok(match t.kind() {
        ScalarKind::Pred => Ty::B,
        ScalarKind::Signed => Ty::I,
        ScalarKind::Unsigned | ScalarKind::Bit => Ty::U,
        ScalarKind::Float => match t {
            ScalarType::F32 => Ty::F,
            // Half precision values are kept as bits in a u32.
            ScalarType::F16 | ScalarType::BF16 => Ty::U,
            _ => bail!("{t:?} arithmetic is not supported by WebGPU"),
        },
    })
}

/// Storage type of a register declared with type `t`.
fn reg_ty(t: ScalarType) -> Result<Ty> {
    Ok(match t.kind() {
        ScalarKind::Pred => Ty::B,
        ScalarKind::Float if t == ScalarType::F32 => Ty::F,
        ScalarKind::Float if t == ScalarType::F64 => bail!("f64 registers are not supported by WebGPU"),
        _ => Ty::U,
    })
}

fn conv(e: String, from: Ty, to: Ty) -> String {
    use Ty::*;
    match (from, to) {
        _ if from == to => e,
        (B, U) => format!("select(0u, 1u, {e})"),
        (B, I) => format!("select(0i, 1i, {e})"),
        (B, F) => format!("select(0.0f, 1.0f, {e})"),
        (U, B) => format!("({e} != 0u)"),
        (I, B) => format!("({e} != 0i)"),
        (F, B) => format!("(bitcast<u32>({e}) != 0u)"),
        (_, t) => format!("bitcast<{}>({e})", t.wgsl()),
    }
}

fn u32_lit(v: u32) -> String {
    format!("{v}u")
}

fn imm_bits(v: ImmediateValue) -> u32 {
    match v {
        ImmediateValue::U64(n) => n as u32,
        ImmediateValue::S64(n) => n as u32,
        ImmediateValue::F32(f) => f.to_bits(),
        ImmediateValue::F64(f) => (f as f32).to_bits(),
    }
}

fn imm(v: ImmediateValue, want: Ty) -> String {
    let bits = imm_bits(v);
    match want {
        Ty::U => u32_lit(bits),
        Ty::I => {
            let i = bits as i32;
            if i >= 0 {
                format!("{i}i")
            } else {
                format!("bitcast<i32>({bits}u)")
            }
        }
        Ty::F => match v {
            ImmediateValue::F32(f) if f.is_finite() && f == 0.0 && !f.is_sign_negative() => "0.0f".into(),
            _ => format!("bitcast<f32>({bits}u)"),
        },
        Ty::B => format!("{}", bits != 0),
    }
}

fn sanitize(name: &str) -> String {
    let mut s = String::from("v_");
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            s.push(c);
        } else {
            s.push('_');
        }
    }
    s
}

// ---------------------------------------------------------------------------
// CFG

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Node {
    B(usize),
    End,
}

enum Term {
    Jump(usize),
    Cond { pred: String, t: usize, f: usize },
    Return,
}

struct Block<'s, 'a> {
    insts: Vec<(Option<&'s ast::PredAt<&'a str>>, &'s Inst<'a>)>,
    term: Term,
}

enum PendTerm<'a> {
    None,
    Jump(&'a str),
    Cond(String, &'a str),
    CondReturn(String),
    Return,
}

struct Loop {
    body: HashSet<usize>,
    parent: Option<usize>,
}

struct Region {
    header: Option<usize>,
    exit: Option<usize>,
    ipdom: HashMap<usize, Option<Node>>,
}

// ---------------------------------------------------------------------------
// Kernel translation

struct Reg {
    var: String,
    ty: Ty,
}

struct KernelBuilder<'s, 'a> {
    name: String,
    regs: HashMap<&'a str, Reg>,
    reg_order: Vec<&'a str>,
    params: HashMap<&'a str, (u32, u32)>,
    shared: HashMap<&'a str, u32>,
    shared_bytes: u32,
    dynamic_shared: Option<&'a str>,
    local: HashMap<&'a str, u32>,
    local_bytes: u32,
    module_shared: &'s [&'s ast::Variable<&'a str>],
    heap_atomic: bool,
    smem_atomic: bool,
    need_mulhi: bool,
    warnings: Vec<String>,
    out: String,
    indent: usize,
    tmp: usize,
    // CFG
    blocks: Vec<Block<'s, 'a>>,
    loops: BTreeMap<usize, Loop>,
    innermost: Vec<Option<usize>>,
    regions: Vec<Region>,
    emitted: usize,
}

enum Flow {
    Next(usize),
    Stop,
}

impl<'s, 'a> KernelBuilder<'s, 'a> {
    fn new(name: &str, module_shared: &'s [&'s ast::Variable<&'a str>]) -> Self {
        KernelBuilder {
            name: name.to_string(),
            regs: HashMap::new(),
            reg_order: Vec::new(),
            params: HashMap::new(),
            shared: HashMap::new(),
            shared_bytes: 0,
            dynamic_shared: None,
            local: HashMap::new(),
            local_bytes: 0,
            module_shared,
            heap_atomic: false,
            smem_atomic: false,
            need_mulhi: false,
            warnings: Vec::new(),
            out: String::new(),
            indent: 1,
            tmp: 0,
            blocks: Vec::new(),
            loops: BTreeMap::new(),
            innermost: Vec::new(),
            regions: Vec::new(),
            emitted: 0,
        }
    }

    fn warn(&mut self, w: String) {
        if !self.warnings.contains(&w) {
            self.warnings.push(w);
        }
    }

    fn line(&mut self, s: &str) {
        for _ in 0..self.indent {
            self.out.push_str("  ");
        }
        self.out.push_str(s);
        self.out.push('\n');
    }

    fn fresh(&mut self) -> String {
        self.tmp += 1;
        format!("t{}", self.tmp)
    }

    fn build(
        mut self,
        args: &'s [ast::Variable<&'a str>],
        body: &'s [ast::Statement<Op<'a>>],
    ) -> Result<Kernel> {
        // Parameters, CUDA ABI layout.
        let mut off = 0u32;
        let mut params = Vec::new();
        for a in args {
            let (size, align) = var_size(&a.info)?;
            let align = a.info.align.unwrap_or(align).max(1);
            off = (off + align - 1) / align * align;
            self.params.insert(a.name, (off, size));
            params.push(Param { name: a.name.to_string(), offset: off, size });
            off += size;
        }
        let param_bytes = off;

        for v in self.module_shared {
            self.add_shared(v.name, &v.info)?;
        }

        let mut items = Vec::new();
        flatten(body, &mut items);
        for it in &items {
            if let Item::Var(v) = it {
                self.declare(v)?;
            }
        }
        for it in &items {
            if let Item::Inst(_, i) = it {
                self.scan_atomics(i);
            }
        }
        self.build_cfg(&items)?;
        self.analyze_loops()?;

        let entry = 0usize;
        let root = Region {
            header: None,
            exit: None,
            ipdom: self.compute_ipdom(None, entry),
        };
        self.regions.push(root);
        let mut body_out = std::mem::take(&mut self.out);
        std::mem::swap(&mut self.out, &mut body_out);
        self.emit_seq(entry, None, true)?;
        let body_text = std::mem::take(&mut self.out);

        let mut w = String::new();
        let _ = writeln!(w, "// hetGPU ptx_wgsl: kernel {}", self.name);
        let heap_el = if self.heap_atomic { "atomic<u32>" } else { "u32" };
        let _ = writeln!(w, "@group(0) @binding(0) var<storage, read_write> heap: array<{heap_el}>;");
        let _ = writeln!(
            w,
            "@group(0) @binding(1) var<uniform> kp: array<vec4<u32>, {}>;",
            (PARAM_HEADER_BYTES + param_bytes + 15) / 16
        );
        if self.shared_bytes > 0 || self.dynamic_shared.is_some() {
            let el = if self.smem_atomic { "atomic<u32>" } else { "u32" };
            let _ = writeln!(w, "var<workgroup> smem: array<{el}, __HG_SMEM_WORDS__>;");
        }
        if self.local_bytes > 0 {
            let _ = writeln!(w, "var<private> lmem: array<u32, {}>;", (self.local_bytes + 3) / 4);
        }
        let _ = writeln!(w, "const ntid = vec3<u32>(__HG_WG__);");
        if self.need_mulhi {
            w.push_str(MULHI);
        }
        let _ = writeln!(w, "\n@compute @workgroup_size(__HG_WG__)");
        let _ = writeln!(
            w,
            "fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) lidx: u32, @builtin(workgroup_id) wid: vec3<u32>) {{"
        );
        let _ = writeln!(w, "  let nctaid = kp[0].xyz;");
        let _ = writeln!(w, "  var ctaid = wid;");
        let _ = writeln!(
            w,
            "  if (kp[0].w != 0u) {{ ctaid = vec3<u32>(wid.x + wid.z * kp[0].w, wid.y, 0u); if (ctaid.x >= nctaid.x) {{ return; }} }}"
        );
        for r in &self.reg_order {
            let reg = &self.regs[r];
            let _ = writeln!(w, "  var {}: {};", reg.var, reg.ty.wgsl());
        }
        w.push_str(&body_text);
        w.push_str("}\n");

        Ok(Kernel {
            name: self.name,
            params,
            param_bytes,
            shared_bytes: self.shared_bytes,
            dynamic_shared: self.dynamic_shared.is_some(),
            warnings: self.warnings,
            template: w,
        })
    }

    fn add_shared(&mut self, name: &'a str, info: &ast::VariableInfo<&'a str>) -> Result<()> {
        let (size, align) = var_size(info)?;
        let align = info.align.unwrap_or(align).max(4);
        let is_dynamic = matches!(&info.v_type, ast::Type::Array(_, _, dims) if dims.first() == Some(&0) || dims.is_empty());
        if is_dynamic {
            // `.extern .shared .b8 x[]`: placed after every static variable.
            self.dynamic_shared = Some(name);
            return Ok(());
        }
        let off = (self.shared_bytes + align - 1) / align * align;
        self.shared.insert(name, off);
        self.shared_bytes = off + size;
        Ok(())
    }

    fn declare(&mut self, v: &'s ast::MultiVariable<&'a str>) -> Result<()> {
        let (info, names): (&ast::VariableInfo<&'a str>, Vec<String>) = match v {
            ast::MultiVariable::Parameterized { info, name, count } => {
                (info, (0..*count).map(|i| format!("{name}{i}")).collect())
            }
            ast::MultiVariable::Names { info, names } => (info, names.iter().map(|n| n.to_string()).collect()),
        };
        match info.state_space {
            StateSpace::Reg => {
                let ast::Type::Scalar(t) = &info.v_type else {
                    bail!("vector/array registers are not supported ({:?})", info.v_type);
                };
                let ty = reg_ty(*t)?;
                for n in names {
                    let leaked: &'a str = Box::leak(n.into_boxed_str());
                    if !self.regs.contains_key(leaked) {
                        self.reg_order.push(leaked);
                        self.regs.insert(leaked, Reg { var: sanitize(leaked), ty });
                    }
                }
            }
            StateSpace::Shared => {
                for n in names {
                    let leaked: &'a str = Box::leak(n.into_boxed_str());
                    self.add_shared(leaked, info)?;
                }
            }
            StateSpace::Local => {
                let (size, align) = var_size(info)?;
                let align = info.align.unwrap_or(align).max(4);
                for n in names {
                    let leaked: &'a str = Box::leak(n.into_boxed_str());
                    let off = (self.local_bytes + align - 1) / align * align;
                    self.local.insert(leaked, off);
                    self.local_bytes = off + size;
                }
            }
            s => bail!("{s:?} variables inside a kernel are not supported"),
        }
        Ok(())
    }

    fn scan_atomics(&mut self, i: &Inst<'a>) {
        let space = match i {
            Instruction::Atom { data, .. } => data.space,
            Instruction::AtomCas { data, .. } => data.space,
            _ => return,
        };
        match space {
            StateSpace::Shared => self.smem_atomic = true,
            _ => self.heap_atomic = true,
        }
    }

    // ---- CFG construction ------------------------------------------------

    fn build_cfg(&mut self, items: &[Item<'s, 'a>]) -> Result<()> {
        let mut raw: Vec<(Vec<(Option<&'s ast::PredAt<&'a str>>, &'s Inst<'a>)>, PendTerm<'a>)> =
            vec![(Vec::new(), PendTerm::None)];
        let mut labels: HashMap<&'a str, usize> = HashMap::new();
        for it in items {
            match it {
                Item::Var(_) => {}
                Item::Label(l) => {
                    let cur = raw.len() - 1;
                    let idx = if raw[cur].0.is_empty() && matches!(raw[cur].1, PendTerm::None) && !labels.values().any(|&b| b == cur) && cur != 0 {
                        cur
                    } else if raw[cur].0.is_empty() && matches!(raw[cur].1, PendTerm::None) && cur == 0 && labels.is_empty() {
                        cur
                    } else {
                        raw.push((Vec::new(), PendTerm::None));
                        raw.len() - 1
                    };
                    labels.insert(l, idx);
                }
                Item::Inst(p, i) => match i {
                    Instruction::Bra { arguments } => {
                        let target: &str = arguments.src;
                        let term = match p {
                            None => PendTerm::Jump(target),
                            Some(p) => PendTerm::Cond(self.pred_expr(p)?, target),
                        };
                        raw.last_mut().unwrap().1 = term;
                        raw.push((Vec::new(), PendTerm::None));
                    }
                    Instruction::Ret { .. } => {
                        let term = match p {
                            None => PendTerm::Return,
                            Some(p) => PendTerm::CondReturn(self.pred_expr(p)?),
                        };
                        raw.last_mut().unwrap().1 = term;
                        raw.push((Vec::new(), PendTerm::None));
                    }
                    Instruction::Trap {} => {
                        self.warn("trap is translated as return".into());
                        raw.last_mut().unwrap().1 = PendTerm::Return;
                        raw.push((Vec::new(), PendTerm::None));
                    }
                    _ => raw.last_mut().unwrap().0.push((*p, i)),
                },
            }
        }
        let n = raw.len();
        let ret_block = n; // synthetic block for `@p ret`
        let mut blocks = Vec::with_capacity(n + 1);
        for (idx, (insts, t)) in raw.into_iter().enumerate() {
            let next = if idx + 1 < n { idx + 1 } else { ret_block };
            let lookup = |l: &str| -> Result<usize> {
                labels.get(l).copied().ok_or_else(|| Error(format!("unknown label {l}")))
            };
            let term = match t {
                PendTerm::None => {
                    if idx + 1 < n {
                        Term::Jump(idx + 1)
                    } else {
                        Term::Return
                    }
                }
                PendTerm::Jump(l) => Term::Jump(lookup(l)?),
                PendTerm::Cond(pred, l) => Term::Cond { pred, t: lookup(l)?, f: next },
                PendTerm::CondReturn(pred) => Term::Cond { pred, t: ret_block, f: next },
                PendTerm::Return => Term::Return,
            };
            blocks.push(Block { insts, term });
        }
        blocks.push(Block { insts: Vec::new(), term: Term::Return });
        self.blocks = blocks;
        Ok(())
    }

    fn succs(&self, b: usize) -> Vec<usize> {
        match &self.blocks[b].term {
            Term::Jump(t) => vec![*t],
            Term::Cond { t, f, .. } => {
                if t == f {
                    vec![*t]
                } else {
                    vec![*t, *f]
                }
            }
            Term::Return => vec![],
        }
    }

    fn analyze_loops(&mut self) -> Result<()> {
        let n = self.blocks.len();
        // DFS from the entry: reverse postorder and retreating edges.
        let mut state = vec![0u8; n];
        let mut post = Vec::new();
        let mut retreating = Vec::new();
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        state[0] = 1;
        while let Some(&mut (b, ref mut i)) = stack.last_mut() {
            let s = self.succs(b);
            if *i < s.len() {
                let t = s[*i];
                *i += 1;
                match state[t] {
                    0 => {
                        state[t] = 1;
                        stack.push((t, 0));
                    }
                    1 => retreating.push((b, t)),
                    _ => {}
                }
            } else {
                state[b] = 2;
                post.push(b);
                stack.pop();
            }
        }
        let rpo: Vec<usize> = post.iter().rev().copied().collect();
        let mut order = vec![usize::MAX; n];
        for (i, &b) in rpo.iter().enumerate() {
            order[b] = i;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &rpo {
            for s in self.succs(b) {
                preds[s].push(b);
            }
        }
        // Dominators (Cooper, Harvey, Kennedy).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        let (mut x, mut y) = (p, new);
                        while x != y {
                            while order[x] > order[y] {
                                x = idom[x];
                            }
                            while order[y] > order[x] {
                                y = idom[y];
                            }
                        }
                        x
                    };
                }
                if new != idom[b] {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let dominates = |a: usize, mut b: usize| -> bool {
            loop {
                if a == b {
                    return true;
                }
                if b == 0 {
                    return false;
                }
                b = idom[b];
            }
        };
        // Natural loops.
        let mut loops: BTreeMap<usize, HashSet<usize>> = BTreeMap::new();
        for &(u, h) in &retreating {
            if !dominates(h, u) {
                bail!("irreducible control flow (edge {u} -> {h})");
            }
            let body = loops.entry(h).or_insert_with(|| HashSet::from([h]));
            let mut work = vec![u];
            while let Some(x) = work.pop() {
                if body.insert(x) {
                    work.extend(preds[x].iter().copied());
                }
            }
        }
        let mut innermost = vec![None; n];
        for b in 0..n {
            innermost[b] = loops
                .iter()
                .filter(|(_, body)| body.contains(&b))
                .min_by_key(|(_, body)| body.len())
                .map(|(h, _)| *h);
        }
        let mut out = BTreeMap::new();
        for (h, body) in &loops {
            let parent = loops
                .iter()
                .filter(|(h2, b2)| *h2 != h && b2.contains(h))
                .min_by_key(|(_, b2)| b2.len())
                .map(|(h2, _)| *h2);
            out.insert(*h, Loop { body: body.clone(), parent });
        }
        self.loops = out;
        self.innermost = innermost;
        Ok(())
    }

    fn is_return_leaf(&self, b: usize) -> bool {
        matches!(self.blocks[b].term, Term::Return)
    }

    fn loop_exit(&self, h: usize) -> Result<Option<usize>> {
        let body = &self.loops[&h].body;
        let mut exits: Vec<usize> = Vec::new();
        for &b in body {
            for s in self.succs(b) {
                if !body.contains(&s) && !self.is_return_leaf(s) && !exits.contains(&s) {
                    exits.push(s);
                }
            }
        }
        match exits.len() {
            0 => Ok(None),
            1 => Ok(Some(exits[0])),
            _ => bail!("loop at block {h} has {} exits (only single-exit loops are supported)", exits.len()),
        }
    }

    fn in_region(&self, header: Option<usize>, b: usize) -> bool {
        match header {
            None => true,
            Some(h) => self.loops[&h].body.contains(&b),
        }
    }

    /// The node standing for `b` in the region of loop `header`: `b`, or the
    /// header of the outermost loop strictly inside the region containing it.
    fn rep(&self, header: Option<usize>, b: usize) -> usize {
        let mut result = b;
        let mut l = self.innermost[b];
        while let Some(h) = l {
            if Some(h) == header {
                break;
            }
            result = h;
            l = self.loops[&h].parent;
        }
        result
    }

    fn region_succs(&self, header: Option<usize>, node: usize) -> Result<Vec<Node>> {
        let map = |t: usize| -> Option<Node> {
            if Some(t) == header {
                Some(Node::End)
            } else if !self.in_region(header, t) {
                None
            } else {
                Some(Node::B(self.rep(header, t)))
            }
        };
        let mut out = Vec::new();
        if Some(node) != header && self.loops.contains_key(&node) {
            // A nested loop, collapsed: its successors are its exits.
            let body = &self.loops[&node].body;
            for &b in body {
                for s in self.succs(b) {
                    if body.contains(&s) {
                        continue;
                    }
                    if self.is_return_leaf(s) {
                        if header.is_none() {
                            out.push(Node::End);
                        }
                        continue;
                    }
                    if let Some(m) = map(s) {
                        out.push(m);
                    }
                }
            }
        } else {
            match &self.blocks[node].term {
                Term::Return => {
                    if header.is_none() {
                        out.push(Node::End);
                    }
                }
                _ => {
                    for s in self.succs(node) {
                        if let Some(m) = map(s) {
                            out.push(m);
                        }
                    }
                }
            }
        }
        out.dedup();
        Ok(out)
    }

    /// Immediate post-dominators inside a region (loop or function), with
    /// nested loops collapsed and the back edge to the header as the exit.
    fn compute_ipdom(&self, header: Option<usize>, entry: usize) -> HashMap<usize, Option<Node>> {
        let mut nodes = Vec::new();
        let mut seen = HashSet::new();
        let mut succ: HashMap<usize, Vec<Node>> = HashMap::new();
        let mut work = vec![entry];
        while let Some(n) = work.pop() {
            if !seen.insert(n) {
                continue;
            }
            nodes.push(n);
            let s = self.region_succs(header, n).unwrap_or_default();
            for x in &s {
                if let Node::B(b) = x {
                    work.push(*b);
                }
            }
            succ.insert(n, s);
        }
        let mut pdom: HashMap<Node, Option<HashSet<Node>>> = HashMap::new();
        pdom.insert(Node::End, Some(HashSet::from([Node::End])));
        for &n in &nodes {
            pdom.insert(Node::B(n), None); // None = top (not yet known to reach End)
        }
        let mut changed = true;
        while changed {
            changed = false;
            for &n in nodes.iter().rev() {
                let mut acc: Option<HashSet<Node>> = None;
                for s in &succ[&n] {
                    if let Some(Some(ps)) = pdom.get(s) {
                        acc = Some(match acc {
                            None => ps.clone(),
                            Some(a) => a.intersection(ps).copied().collect(),
                        });
                    }
                }
                if let Some(mut a) = acc {
                    a.insert(Node::B(n));
                    let cur = pdom.get(&Node::B(n)).unwrap();
                    if cur.as_ref() != Some(&a) {
                        pdom.insert(Node::B(n), Some(a));
                        changed = true;
                    }
                }
            }
        }
        let mut ipdom = HashMap::new();
        for &n in &nodes {
            let ip = match &pdom[&Node::B(n)] {
                None => None,
                Some(set) => set
                    .iter()
                    .filter(|x| **x != Node::B(n))
                    .max_by_key(|x| pdom.get(x).and_then(|p| p.as_ref()).map(|p| p.len()).unwrap_or(0))
                    .copied(),
            };
            ipdom.insert(n, ip);
        }
        ipdom
    }

    // ---- structured emission --------------------------------------------

    fn edge(&mut self, t: usize, stop: Option<usize>) -> Result<Flow> {
        let (header, exit) = {
            let r = self.regions.last().unwrap();
            (r.header, r.exit)
        };
        if let Some(h) = header {
            if t == h {
                self.line("continue;");
                return Ok(Flow::Stop);
            }
            if !self.loops[&h].body.contains(&t) {
                if Some(t) == exit {
                    self.line("break;");
                    return Ok(Flow::Stop);
                }
                if self.is_return_leaf(t) {
                    self.emit_insts(t)?;
                    self.line("return;");
                    return Ok(Flow::Stop);
                }
                bail!("branch out of two loops (multi-level break) is not supported");
            }
        }
        if Some(t) == stop {
            return Ok(Flow::Stop);
        }
        Ok(Flow::Next(t))
    }

    fn emit_seq(&mut self, start: usize, stop: Option<usize>, is_entry: bool) -> Result<()> {
        let mut b = start;
        if !is_entry {
            match self.edge(b, stop)? {
                Flow::Stop => return Ok(()),
                Flow::Next(x) => b = x,
            }
        }
        loop {
            self.emitted += 1;
            if self.emitted > 100_000 {
                bail!("structurizer blew up (too much duplicated code)");
            }
            let header = self.regions.last().unwrap().header;
            if Some(b) != header && self.loops.contains_key(&b) {
                self.emit_loop(b)?;
                match self.loop_exit(b)? {
                    None => return Ok(()),
                    Some(x) => match self.edge(x, stop)? {
                        Flow::Stop => return Ok(()),
                        Flow::Next(y) => {
                            b = y;
                            continue;
                        }
                    },
                }
            }
            self.emit_insts(b)?;
            match &self.blocks[b].term {
                Term::Return => {
                    self.line("return;");
                    return Ok(());
                }
                Term::Jump(t) => {
                    let t = *t;
                    match self.edge(t, stop)? {
                        Flow::Stop => return Ok(()),
                        Flow::Next(y) => b = y,
                    }
                }
                Term::Cond { pred, t, f } => {
                    let (pred, t, f) = (pred.clone(), *t, *f);
                    let ip = self.regions.last().unwrap().ipdom.get(&b).copied().flatten();
                    let merge = match ip {
                        Some(Node::B(x)) => Some(x),
                        _ => None,
                    };
                    if merge == Some(t) {
                        self.line(&format!("if (!({pred})) {{"));
                        self.indent += 1;
                        self.emit_seq(f, merge, false)?;
                    } else if merge == Some(f) {
                        self.line(&format!("if ({pred}) {{"));
                        self.indent += 1;
                        self.emit_seq(t, merge, false)?;
                    } else {
                        self.line(&format!("if ({pred}) {{"));
                        self.indent += 1;
                        self.emit_seq(t, merge, false)?;
                        self.indent -= 1;
                        self.line("} else {");
                        self.indent += 1;
                        self.emit_seq(f, merge, false)?;
                    }
                    self.indent -= 1;
                    self.line("}");
                    match merge {
                        None => {
                            if ip == Some(Node::End) && header.is_some() {
                                // Both sides went on to the next iteration.
                            }
                            return Ok(());
                        }
                        Some(x) => {
                            if Some(x) == stop {
                                return Ok(());
                            }
                            b = x;
                        }
                    }
                }
            }
        }
    }

    fn emit_loop(&mut self, h: usize) -> Result<()> {
        let exit = self.loop_exit(h)?;
        let ipdom = self.compute_ipdom(Some(h), h);
        self.regions.push(Region { header: Some(h), exit, ipdom });
        self.line("loop {");
        self.indent += 1;
        self.emit_seq(h, None, true)?;
        self.indent -= 1;
        self.line("}");
        self.regions.pop();
        Ok(())
    }

    fn emit_insts(&mut self, b: usize) -> Result<()> {
        let insts = self.blocks[b].insts.clone();
        for (p, i) in insts {
            match p {
                None => self.inst(i)?,
                Some(p) => {
                    let c = self.pred_expr(p)?;
                    self.line(&format!("if ({c}) {{"));
                    self.indent += 1;
                    self.inst(i)?;
                    self.indent -= 1;
                    self.line("}");
                }
            }
        }
        Ok(())
    }

    // ---- operands ---------------------------------------------------------

    fn pred_expr(&self, p: &ast::PredAt<&'a str>) -> Result<String> {
        let r = self
            .regs
            .get(p.label)
            .ok_or_else(|| Error(format!("unknown predicate {}", p.label)))?;
        let e = conv(r.var.clone(), r.ty, Ty::B);
        Ok(if p.not { format!("!{e}") } else { e })
    }

    fn special(&self, name: &str, comp: u8) -> Option<String> {
        let c = ["x", "y", "z", "w"].get(comp as usize).copied().unwrap_or("x");
        Some(match name {
            "%tid" => format!("lid.{c}"),
            "%ntid" => format!("ntid.{c}"),
            "%ctaid" => format!("ctaid.{c}"),
            "%nctaid" => format!("nctaid.{c}"),
            "%laneid" => "(lidx & 31u)".into(),
            "%warpid" => "(lidx >> 5u)".into(),
            "%nwarpid" => "((ntid.x * ntid.y * ntid.z + 31u) >> 5u)".into(),
            "WARP_SZ" => "32u".into(),
            _ => return None,
        })
    }

    /// Reads an operand as a value of PTX type `t`.
    fn read(&mut self, op: &Op<'a>, t: ScalarType) -> Result<String> {
        let want = kind_ty(t)?;
        let raw = self.read_raw(op, want)?;
        Ok(narrow_read(raw, t, want))
    }

    fn read_raw(&mut self, op: &Op<'a>, want: Ty) -> Result<String> {
        match op {
            ParsedOperand::Reg(name) => {
                if let Some(r) = self.regs.get(name) {
                    return Ok(conv(r.var.clone(), r.ty, want));
                }
                if let Some(s) = self.special(name, 0) {
                    return Ok(conv(s, Ty::U, want));
                }
                if let Some(off) = self.shared.get(name) {
                    return Ok(conv(u32_lit(*off), Ty::U, want));
                }
                if Some(*name) == self.dynamic_shared {
                    return Ok(conv(u32_lit(self.dyn_shared_offset()), Ty::U, want));
                }
                if let Some(off) = self.local.get(name) {
                    return Ok(conv(u32_lit(*off), Ty::U, want));
                }
                bail!("unknown operand {name}")
            }
            ParsedOperand::Imm(v) => {
                if let ImmediateValue::F64(_) = v {
                    if want != Ty::F {
                        bail!("f64 immediate used as {want:?}");
                    }
                    self.warn("f64 immediates are rounded to f32".into());
                }
                Ok(imm(*v, want))
            }
            ParsedOperand::VecMember(name, c) => match self.special(name, *c) {
                Some(s) => Ok(conv(s, Ty::U, want)),
                None => bail!("vector register member {name}.{c} is not supported"),
            },
            ParsedOperand::RegOffset(..) | ParsedOperand::VecPack(_) => {
                bail!("unexpected address/vector operand in value position")
            }
        }
    }

    fn dyn_shared_offset(&self) -> u32 {
        (self.shared_bytes + 15) / 16 * 16
    }

    fn write(&mut self, dst: &Op<'a>, t: ScalarType, expr: String) -> Result<()> {
        let ty = kind_ty(t)?;
        let name = match dst {
            ParsedOperand::Reg(n) => *n,
            _ => bail!("unsupported destination operand"),
        };
        let r = self
            .regs
            .get(name)
            .ok_or_else(|| Error(format!("unknown register {name}")))?;
        let (var, rty) = (r.var.clone(), r.ty);
        let e = narrow_write(expr, t, ty);
        let e = conv(e, if t.size_of() < 4 && ty == Ty::I { Ty::U } else { ty }, rty);
        self.line(&format!("{var} = {e};"));
        Ok(())
    }

    /// Byte address of a memory operand, as a u32 expression.
    fn address(&mut self, op: &Op<'a>) -> Result<String> {
        match op {
            ParsedOperand::Reg(_) => self.read_raw(op, Ty::U),
            ParsedOperand::RegOffset(name, off) => {
                let base = self.read_raw(&ParsedOperand::Reg(*name), Ty::U)?;
                Ok(if *off == 0 {
                    base
                } else {
                    format!("({base} + {}u)", *off as u32)
                })
            }
            ParsedOperand::Imm(v) => Ok(u32_lit(imm_bits(*v))),
            _ => bail!("unsupported address operand"),
        }
    }

    fn param_of(&self, op: &Op<'a>) -> Option<(u32, u32)> {
        let (name, off) = match op {
            ParsedOperand::Reg(n) => (*n, 0),
            ParsedOperand::RegOffset(n, o) => (*n, *o),
            _ => return None,
        };
        let (base, size) = *self.params.get(name)?;
        Some((PARAM_HEADER_BYTES + base + off as u32, size))
    }

    // ---- memory -------------------------------------------------------------

    fn mem_word(&self, space: StateSpace, idx: &str) -> Result<String> {
        Ok(match space {
            StateSpace::Shared => {
                if self.smem_atomic {
                    format!("atomicLoad(&smem[{idx}])")
                } else {
                    format!("smem[{idx}]")
                }
            }
            StateSpace::Local => format!("lmem[{idx}]"),
            StateSpace::Global | StateSpace::Generic => {
                if self.heap_atomic {
                    format!("atomicLoad(&heap[{idx}])")
                } else {
                    format!("heap[{idx}]")
                }
            }
            s => bail!("loads from {s:?} are not supported"),
        })
    }

    fn store_word(&self, space: StateSpace, idx: &str, v: &str) -> Result<String> {
        Ok(match space {
            StateSpace::Shared => {
                if self.smem_atomic {
                    format!("atomicStore(&smem[{idx}], {v});")
                } else {
                    format!("smem[{idx}] = {v};")
                }
            }
            StateSpace::Local => format!("lmem[{idx}] = {v};"),
            StateSpace::Global | StateSpace::Generic => {
                if self.heap_atomic {
                    format!("atomicStore(&heap[{idx}], {v});")
                } else {
                    format!("heap[{idx}] = {v};")
                }
            }
            s => bail!("stores to {s:?} are not supported"),
        })
    }

    /// Loads one element of type `t` at byte address `a` (a WGSL u32 name),
    /// giving an expression of WGSL type `kind_ty(t)`.
    fn load_elem(&mut self, space: StateSpace, a: &str, t: ScalarType) -> Result<String> {
        let ty = kind_ty(t)?;
        Ok(match t.size_of() {
            4 => conv(self.mem_word(space, &format!("({a} >> 2u)"))?, Ty::U, ty),
            8 => {
                if t == ScalarType::F64 {
                    bail!("f64 loads are not supported");
                }
                self.warn("64-bit loads keep the low word".into());
                conv(self.mem_word(space, &format!("({a} >> 2u)"))?, Ty::U, ty)
            }
            1 | 2 => {
                let bits = t.size_of() as u32 * 8;
                let w = self.mem_word(space, &format!("({a} >> 2u)"))?;
                let v = format!("(({w} >> (({a} & 3u) * 8u)) & {}u)", (1u64 << bits) - 1);
                if t.kind() == ScalarKind::Signed {
                    format!("(bitcast<i32>({v} << {s}u) >> {s}u)", s = 32 - bits)
                } else {
                    conv(v, Ty::U, ty)
                }
            }
            n => bail!("{n}-byte loads are not supported"),
        })
    }

    fn store_elem(&mut self, space: StateSpace, a: &str, t: ScalarType, v: String) -> Result<()> {
        let ty = kind_ty(t)?;
        let bits = conv(v, ty, Ty::U);
        match t.size_of() {
            4 => {
                let s = self.store_word(space, &format!("({a} >> 2u)"), &bits)?;
                self.line(&s);
            }
            8 => {
                if t == ScalarType::F64 {
                    bail!("f64 stores are not supported");
                }
                self.warn("64-bit stores write the low word and a zero high word".into());
                let s = self.store_word(space, &format!("({a} >> 2u)"), &bits)?;
                self.line(&s);
                let s = self.store_word(space, &format!("(({a} >> 2u) + 1u)"), "0u")?;
                self.line(&s);
            }
            1 | 2 => {
                self.warn("8/16-bit stores are a read-modify-write of the 32-bit word (not atomic)".into());
                let nb = t.size_of() as u32 * 8;
                let mask = (1u64 << nb) - 1;
                let w = self.mem_word(space, &format!("({a} >> 2u)"))?;
                let v = format!(
                    "(({w} & ~({mask}u << (({a} & 3u) * 8u))) | (({bits} & {mask}u) << (({a} & 3u) * 8u)))"
                );
                let s = self.store_word(space, &format!("({a} >> 2u)"), &v)?;
                self.line(&s);
            }
            n => bail!("{n}-byte stores are not supported"),
        }
        Ok(())
    }

    fn vec_parts(op: &Op<'a>) -> Vec<Option<ParsedOperand<&'a str>>> {
        match op {
            ParsedOperand::VecPack(items) => items
                .iter()
                .map(|x| match x {
                    ast::RegOrImmediate::Reg(r) => Some(ParsedOperand::Reg(*r)),
                    ast::RegOrImmediate::Imm(i) => Some(ParsedOperand::Imm(*i)),
                    ast::RegOrImmediate::Discard => None,
                })
                .collect(),
            other => vec![Some(other.clone())],
        }
    }

    fn atomic_ptr(&mut self, space: StateSpace, addr: &Op<'a>) -> Result<String> {
        let a = self.address(addr)?;
        Ok(match space {
            StateSpace::Shared => format!("&smem[({a}) >> 2u]"),
            StateSpace::Global | StateSpace::Generic => format!("&heap[({a}) >> 2u]"),
            s => bail!("atomics on {s:?} are not supported"),
        })
    }

    // ---- instructions ------------------------------------------------------

    fn inst(&mut self, i: &Inst<'a>) -> Result<()> {
        use Instruction as I;
        match i {
            I::Mov { data, arguments } => {
                let ast::Type::Scalar(t) = data.typ else {
                    bail!("vector mov is not supported");
                };
                let v = self.read(&arguments.src, t)?;
                self.write(&arguments.dst, t, v)?;
            }
            I::Cvta { arguments, data } => {
                if data.state_space == StateSpace::Local || data.state_space == StateSpace::Shared {
                    if matches!(data.direction, ast::CvtaDirection::ExplicitToGeneric) {
                        self.warn(format!(
                            "cvta to generic from {:?}: generic accesses go to global memory",
                            data.state_space
                        ));
                    }
                }
                let v = self.read(&arguments.src, ScalarType::U32)?;
                self.write(&arguments.dst, ScalarType::U32, v)?;
            }
            I::Ld { data, arguments } => self.ld(data, &arguments.dst, &arguments.src)?,
            I::St { data, arguments } => self.st(data, &arguments.src1, &arguments.src2)?,
            I::Add { data, arguments } => self.arith2(data, "+", &arguments.dst, &arguments.src1, &arguments.src2)?,
            I::Sub { data, arguments } => self.arith2(data, "-", &arguments.dst, &arguments.src1, &arguments.src2)?,
            I::Mul { data, arguments } => {
                let (a, b) = (&arguments.src1, &arguments.src2);
                match data {
                    ast::MulDetails::Float(f) => {
                        let e = format!("({} * {})", self.read(a, f.type_)?, self.read(b, f.type_)?);
                        let e = sat(e, f.saturate);
                        self.write(&arguments.dst, f.type_, e)?;
                    }
                    ast::MulDetails::Integer { type_, control } => {
                        let e = self.int_mul(*type_, control, a, b)?;
                        let dt = if matches!(control, ast::MulIntControl::Wide) { wide(*type_) } else { *type_ };
                        self.write(&arguments.dst, dt, e)?;
                    }
                }
            }
            I::Mad { data, arguments } => {
                let (a, b, c) = (&arguments.src1, &arguments.src2, &arguments.src3);
                match data {
                    ast::MadDetails::Float(f) => {
                        let e = format!(
                            "fma({}, {}, {})",
                            self.read(a, f.type_)?,
                            self.read(b, f.type_)?,
                            self.read(c, f.type_)?
                        );
                        self.write(&arguments.dst, f.type_, sat(e, f.saturate))?;
                    }
                    ast::MadDetails::Integer { control, type_, saturate, carry_in, carry_out } => {
                        if *saturate || *carry_in || *carry_out {
                            bail!("mad with .sat/.cc is not supported");
                        }
                        let dt = if matches!(control, ast::MulIntControl::Wide) { wide(*type_) } else { *type_ };
                        let m = self.int_mul(*type_, control, a, b)?;
                        let c = self.read(c, dt)?;
                        let k = kind_ty(dt)?;
                        let m = conv(m, kind_ty(*type_)?, k);
                        self.write(&arguments.dst, dt, format!("({m} + {c})"))?;
                    }
                }
            }
            I::Fma { data, arguments } => {
                let t = data.type_;
                let e = format!(
                    "fma({}, {}, {})",
                    self.read(&arguments.src1, t)?,
                    self.read(&arguments.src2, t)?,
                    self.read(&arguments.src3, t)?
                );
                self.write(&arguments.dst, t, sat(e, data.saturate))?;
            }
            I::Div { data, arguments } => {
                let t = match data {
                    ast::DivDetails::Unsigned(t) | ast::DivDetails::Signed(t) => *t,
                    ast::DivDetails::Float(f) => f.type_,
                };
                if t.size_of() == 8 {
                    self.warn("64-bit division uses the low words".into());
                }
                let e = format!("({} / {})", self.read(&arguments.src1, t)?, self.read(&arguments.src2, t)?);
                self.write(&arguments.dst, t, e)?;
            }
            I::Rem { data, arguments } => {
                let t = *data;
                let e = format!("({} % {})", self.read(&arguments.src1, t)?, self.read(&arguments.src2, t)?);
                self.write(&arguments.dst, t, e)?;
            }
            I::Min { .. } | I::Max { .. } => {
                let (f, data, src1, src2, dst) = match i {
                    I::Min { data, arguments } => ("min", data, &arguments.src1, &arguments.src2, &arguments.dst),
                    I::Max { data, arguments } => ("max", data, &arguments.src1, &arguments.src2, &arguments.dst),
                    _ => unreachable!(),
                };
                let t = match data {
                    ast::MinMaxDetails::Signed(t) | ast::MinMaxDetails::Unsigned(t) => *t,
                    ast::MinMaxDetails::Float(m) => m.type_,
                };
                let e = format!("{f}({}, {})", self.read(src1, t)?, self.read(src2, t)?);
                self.write(dst, t, e)?;
            }
            I::Neg { data, arguments } => {
                let t = data.type_;
                let v = self.read(&arguments.src, t)?;
                let e = match kind_ty(t)? {
                    Ty::U => format!("(0u - {v})"),
                    _ => format!("(-{v})"),
                };
                self.write(&arguments.dst, t, e)?;
            }
            I::Abs { data, arguments } => {
                let t = data.type_;
                let v = self.read(&arguments.src, t)?;
                self.write(&arguments.dst, t, format!("abs({v})"))?;
            }
            I::Not { data, arguments } => {
                let t = *data;
                let v = self.read(&arguments.src, t)?;
                let e = if t == ScalarType::Pred { format!("!({v})") } else { format!("(~{v})") };
                self.write(&arguments.dst, t, e)?;
            }
            I::And { .. } | I::Or { .. } | I::Xor { .. } => {
                let (kind, data, src1, src2, dst) = match i {
                    I::And { data, arguments } => (0, data, &arguments.src1, &arguments.src2, &arguments.dst),
                    I::Or { data, arguments } => (1, data, &arguments.src1, &arguments.src2, &arguments.dst),
                    I::Xor { data, arguments } => (2, data, &arguments.src1, &arguments.src2, &arguments.dst),
                    _ => unreachable!(),
                };
                let t = *data;
                let pred = t == ScalarType::Pred;
                let op = match (kind, pred) {
                    (0, true) => "&&",
                    (1, true) => "||",
                    (2, true) => "!=",
                    (0, false) => "&",
                    (1, false) => "|",
                    _ => "^",
                };
                // Integer bit ops on signed types are done on the bits.
                let rt = if pred { t } else { bits_type(t) };
                let e = format!("({} {op} {})", self.read(src1, rt)?, self.read(src2, rt)?);
                self.write(dst, rt, e)?;
            }
            I::Shl { data, arguments } => {
                let t = bits_type(*data);
                let a = self.read(&arguments.src1, t)?;
                let b = self.read(&arguments.src2, ScalarType::U32)?;
                let w = width(*data);
                self.write(&arguments.dst, t, format!("select({a} << ({b} & 31u), 0u, {b} >= {w}u)"))?;
            }
            I::Shr { data, arguments } => {
                let t = data.type_;
                if t.size_of() == 8 {
                    self.warn("64-bit right shifts use the low word".into());
                }
                let b = self.read(&arguments.src2, ScalarType::U32)?;
                match data.kind {
                    ast::RightShiftKind::Logical => {
                        let ut = bits_type(t);
                        let a = self.read(&arguments.src1, ut)?;
                        self.write(&arguments.dst, ut, format!("select({a} >> ({b} & 31u), 0u, {b} >= 32u)"))?;
                    }
                    ast::RightShiftKind::Arithmetic => {
                        let a = self.read(&arguments.src1, signed_type(t))?;
                        self.write(&arguments.dst, signed_type(t), format!("({a} >> min({b}, 31u))"))?;
                    }
                }
            }
            I::Setp { data, arguments } => {
                let c = self.compare(data, &arguments.src1, &arguments.src2)?;
                self.setp_out(&arguments.dst1, arguments.dst2.as_ref(), c)?;
            }
            I::SetpBool { data, arguments } => {
                let c = self.compare(&data.base, &arguments.src1, &arguments.src2)?;
                let mut p = self.read(&arguments.src3, ScalarType::Pred)?;
                if data.negate_src3 {
                    p = format!("!{p}");
                }
                let op = match format!("{:?}", data.bool_op).to_ascii_lowercase().as_str() {
                    "and" => "&&",
                    "or" => "||",
                    _ => "!=",
                };
                self.setp_out(&arguments.dst1, arguments.dst2.as_ref(), format!("({c} {op} {p})"))?;
            }
            I::Selp { data, arguments } => {
                let t = *data;
                let a = self.read(&arguments.src1, t)?;
                let b = self.read(&arguments.src2, t)?;
                let p = self.read(&arguments.src3, ScalarType::Pred)?;
                self.write(&arguments.dst, t, format!("select({b}, {a}, {p})"))?;
            }
            I::Cvt { data, arguments } => self.cvt(data, &arguments.dst, &arguments.src)?,
            I::Rcp { data, arguments } => self.unary_f(data.type_, "(1.0f / {})", &arguments.dst, &arguments.src)?,
            I::Sqrt { data, arguments } => self.unary_f(data.type_, "sqrt({})", &arguments.dst, &arguments.src)?,
            I::Rsqrt { data, arguments } => self.unary_f(data.type_, "inverseSqrt({})", &arguments.dst, &arguments.src)?,
            I::Ex2 { data, arguments } => self.unary_f(data.type_, "exp2({})", &arguments.dst, &arguments.src)?,
            I::Lg2 { arguments, .. } => self.unary_f(ScalarType::F32, "log2({})", &arguments.dst, &arguments.src)?,
            I::Sin { arguments, .. } => self.unary_f(ScalarType::F32, "sin({})", &arguments.dst, &arguments.src)?,
            I::Cos { arguments, .. } => self.unary_f(ScalarType::F32, "cos({})", &arguments.dst, &arguments.src)?,
            I::Tanh { data, arguments } => self.unary_f(*data, "tanh({})", &arguments.dst, &arguments.src)?,
            I::Bar { .. } => {
                self.line("storageBarrier();");
                self.line("workgroupBarrier();");
            }
            I::Membar { .. } => {
                self.warn("membar/fence is dropped (WebGPU has no thread fence outside barriers)".into());
            }
            I::Atom { data, arguments } => self.atom(data, &arguments.dst, &arguments.src1, &arguments.src2)?,
            I::AtomCas { data, arguments } => {
                let t = data.type_;
                if t.size_of() != 4 {
                    bail!("atom.cas on {t:?} is not supported");
                }
                let p = self.atomic_ptr(data.space, &arguments.src1)?;
                let cmp = self.read(&arguments.src2, bits_type(t))?;
                let new = self.read(&arguments.src3, bits_type(t))?;
                let r = self.fresh();
                self.line(&format!("var {r}: u32;"));
                self.line(&format!(
                    "loop {{ let x = atomicCompareExchangeWeak({p}, {cmp}, {new}); if (x.exchanged || x.old_value != {cmp}) {{ {r} = x.old_value; break; }} }}"
                ));
                self.write(&arguments.dst, bits_type(t), r)?;
            }
            other => bail!("unsupported instruction {}", inst_name(other)),
        }
        Ok(())
    }

    fn arith2(&mut self, data: &ast::ArithDetails, op: &str, dst: &Op<'a>, a: &Op<'a>, b: &Op<'a>) -> Result<()> {
        match data {
            ast::ArithDetails::Integer(t) => {
                if t.saturate {
                    bail!("integer .sat arithmetic is not supported");
                }
                let bt = bits_type(t.type_);
                let e = format!("({} {op} {})", self.read(a, bt)?, self.read(b, bt)?);
                self.write(dst, bt, e)
            }
            ast::ArithDetails::Float(f) => {
                let e = format!("({} {op} {})", self.read(a, f.type_)?, self.read(b, f.type_)?);
                self.write(dst, f.type_, sat(e, f.saturate))
            }
        }
    }

    fn int_mul(&mut self, t: ScalarType, control: &ast::MulIntControl, a: &Op<'a>, b: &Op<'a>) -> Result<String> {
        let signed = t.kind() == ScalarKind::Signed;
        match control {
            ast::MulIntControl::Low | ast::MulIntControl::Wide => {
                if t.size_of() == 8 {
                    self.warn("64-bit multiplies keep the low word".into());
                }
                // WGSL wraps i32/u32 products, which is exactly mul.lo; the
                // operands are read sign/zero-extended, so .wide of 16-bit
                // types is exact too.
                Ok(format!("({} * {})", self.read(a, t)?, self.read(b, t)?))
            }
            ast::MulIntControl::High => {
                if t.size_of() != 4 {
                    bail!("mul.hi on {t:?} is not supported");
                }
                self.need_mulhi = true;
                let (x, y) = (self.read(a, t)?, self.read(b, t)?);
                Ok(if signed { format!("hg_mulhi_i32({x}, {y})") } else { format!("hg_mulhi_u32({x}, {y})") })
            }
        }
    }

    fn compare(&mut self, data: &ast::SetpData, a: &Op<'a>, b: &Op<'a>) -> Result<String> {
        let t = data.type_;
        if t.size_of() == 8 && t.kind() != ScalarKind::Float {
            self.warn("64-bit comparisons use the low words".into());
        }
        Ok(match &data.cmp_op {
            ast::SetpCompareOp::Integer(c) => {
                use ast::SetpCompareInt as C;
                let (ct, op) = match c {
                    C::Eq => (bits_type(t), "=="),
                    C::NotEq => (bits_type(t), "!="),
                    C::UnsignedLess => (bits_type(t), "<"),
                    C::UnsignedLessOrEq => (bits_type(t), "<="),
                    C::UnsignedGreater => (bits_type(t), ">"),
                    C::UnsignedGreaterOrEq => (bits_type(t), ">="),
                    C::SignedLess => (signed_type(t), "<"),
                    C::SignedLessOrEq => (signed_type(t), "<="),
                    C::SignedGreater => (signed_type(t), ">"),
                    C::SignedGreaterOrEq => (signed_type(t), ">="),
                };
                format!("({} {op} {})", self.read(a, ct)?, self.read(b, ct)?)
            }
            ast::SetpCompareOp::Float(c) => {
                use ast::SetpCompareFloat as C;
                let x = self.read(a, t)?;
                let y = self.read(b, t)?;
                let nan = format!("({x} != {x} || {y} != {y})");
                match c {
                    C::Eq => format!("({x} == {y})"),
                    C::NotEq => format!("({x} != {y} && !{nan})"),
                    C::Less => format!("({x} < {y})"),
                    C::LessOrEq => format!("({x} <= {y})"),
                    C::Greater => format!("({x} > {y})"),
                    C::GreaterOrEq => format!("({x} >= {y})"),
                    C::NanEq => format!("({x} == {y} || {nan})"),
                    C::NanNotEq => format!("({x} != {y})"),
                    C::NanLess => format!("({x} < {y} || {nan})"),
                    C::NanLessOrEq => format!("({x} <= {y} || {nan})"),
                    C::NanGreater => format!("({x} > {y} || {nan})"),
                    C::NanGreaterOrEq => format!("({x} >= {y} || {nan})"),
                    C::IsNotNan => format!("!{nan}"),
                    C::IsAnyNan => nan,
                }
            }
        })
    }

    fn setp_out(&mut self, d1: &Op<'a>, d2: Option<&Op<'a>>, c: String) -> Result<()> {
        match d2 {
            None => self.write(d1, ScalarType::Pred, c),
            Some(d2) => {
                let t = self.fresh();
                self.line(&format!("let {t} = {c};"));
                self.write(d1, ScalarType::Pred, t.clone())?;
                self.write(d2, ScalarType::Pred, format!("!{t}"))
            }
        }
    }

    fn unary_f(&mut self, t: ScalarType, f: &str, dst: &Op<'a>, src: &Op<'a>) -> Result<()> {
        if t != ScalarType::F32 {
            bail!("{t:?} math is not supported");
        }
        let v = self.read(src, t)?;
        self.write(dst, t, f.replace("{}", &v))
    }

    fn cvt(&mut self, data: &ast::CvtDetails, dst: &Op<'a>, src: &Op<'a>) -> Result<()> {
        use ast::CvtMode as M;
        let (from, to) = (data.from, data.to);
        let round = |r: &ast::RoundingMode, e: String| -> String {
            match r {
                ast::RoundingMode::NearestEven => format!("round({e})"),
                ast::RoundingMode::Zero => format!("trunc({e})"),
                ast::RoundingMode::NegativeInf => format!("floor({e})"),
                ast::RoundingMode::PositiveInf => format!("ceil({e})"),
            }
        };
        match &data.mode {
            M::ZeroExtend | M::SignExtend | M::Truncate | M::Bitcast => {
                let v = self.read(src, from)?;
                let v = conv(v, kind_ty(from)?, kind_ty(to)?);
                self.write(dst, to, v)
            }
            M::IntSaturateToSigned | M::IntSaturateToUnsigned => bail!("saturating integer cvt is not supported"),
            M::FPExtend { .. } => match (from, to) {
                (ScalarType::F16, ScalarType::F32) => {
                    let v = self.read(src, ScalarType::B16)?;
                    self.write(dst, to, format!("unpack2x16float({v}).x"))
                }
                _ => bail!("cvt {from:?} -> {to:?} is not supported"),
            },
            M::FPTruncate { .. } => match (from, to) {
                (ScalarType::F32, ScalarType::F16) => {
                    let v = self.read(src, from)?;
                    self.write(dst, ScalarType::B16, format!("(pack2x16float(vec2<f32>({v}, 0.0f)) & 0xffffu)"))
                }
                _ => bail!("cvt {from:?} -> {to:?} is not supported"),
            },
            M::FPRound { integer_rounding, saturate, .. } => {
                let v = self.read(src, from)?;
                let v = match integer_rounding {
                    Some(r) => round(r, v),
                    None => v,
                };
                self.write(dst, to, sat(v, *saturate))
            }
            M::SignedFromFP { rounding, .. } | M::UnsignedFromFP { rounding, .. } => {
                let v = self.read(src, from)?;
                let v = round(rounding, v);
                let k = kind_ty(to)?;
                if to.size_of() == 8 {
                    self.warn("float to 64-bit integer cvt keeps the low word".into());
                }
                self.write(dst, to, format!("{}({v})", k.wgsl()))
            }
            M::FPFromSigned { .. } | M::FPFromUnsigned { .. } => {
                if from.size_of() == 8 {
                    self.warn("64-bit integer to float cvt uses the low word".into());
                }
                let v = self.read(src, from)?;
                self.write(dst, to, format!("f32({v})"))
            }
        }
    }

    fn ld(&mut self, data: &ast::LdDetails, dst: &Op<'a>, src: &Op<'a>) -> Result<()> {
        let (count, t) = match &data.typ {
            ast::Type::Scalar(t) => (1u32, *t),
            ast::Type::Vector(n, t) => (*n as u32, *t),
            other => bail!("ld of {other:?} is not supported"),
        };
        if data.state_space == StateSpace::Param {
            let (off, _) = self
                .param_of(src)
                .ok_or_else(|| Error("ld.param from something other than a kernel parameter".into()))?;
            let parts = Self::vec_parts(dst);
            for (k, d) in parts.iter().enumerate() {
                let Some(d) = d else { continue };
                let o = off + k as u32 * t.size_of() as u32;
                let word = format!("kp[{}][{}]", o / 16, (o / 4) % 4);
                let v = match t.size_of() {
                    4 | 8 => conv(word, Ty::U, kind_ty(t)?),
                    1 | 2 => {
                        let nb = t.size_of() as u32 * 8;
                        let v = format!("(({word} >> {}u) & {}u)", (o % 4) * 8, (1u64 << nb) - 1);
                        if t.kind() == ScalarKind::Signed {
                            format!("(bitcast<i32>({v} << {s}u) >> {s}u)", s = 32 - nb)
                        } else {
                            conv(v, Ty::U, kind_ty(t)?)
                        }
                    }
                    _ => bail!("param of {t:?}"),
                };
                if t == ScalarType::F64 {
                    bail!("f64 parameters are not supported");
                }
                self.write(d, t, v)?;
            }
            return Ok(());
        }
        if data.state_space == StateSpace::Const {
            bail!("ld.const is not supported");
        }
        let a = self.address(src)?;
        let at = self.fresh();
        self.line(&format!("let {at} = {a};"));
        let parts = Self::vec_parts(dst);
        if parts.len() != count as usize {
            bail!("vector ld arity mismatch");
        }
        for (k, d) in parts.iter().enumerate() {
            let Some(d) = d else { continue };
            let addr = if k == 0 { at.clone() } else { format!("({at} + {}u)", k as u32 * t.size_of() as u32) };
            let v = self.load_elem(data.state_space, &addr, t)?;
            self.write(d, t, v)?;
        }
        Ok(())
    }

    fn st(&mut self, data: &ast::StData, addr: &Op<'a>, val: &Op<'a>) -> Result<()> {
        let (count, t) = match &data.typ {
            ast::Type::Scalar(t) => (1u32, *t),
            ast::Type::Vector(n, t) => (*n as u32, *t),
            other => bail!("st of {other:?} is not supported"),
        };
        if data.state_space == StateSpace::Param {
            bail!("st.param (device function calls) is not supported");
        }
        let a = self.address(addr)?;
        let at = self.fresh();
        self.line(&format!("let {at} = {a};"));
        let parts = Self::vec_parts(val);
        if parts.len() != count as usize {
            bail!("vector st arity mismatch");
        }
        for (k, v) in parts.iter().enumerate() {
            let Some(v) = v else { continue };
            let addr = if k == 0 { at.clone() } else { format!("({at} + {}u)", k as u32 * t.size_of() as u32) };
            let v = self.read(v, t)?;
            self.store_elem(data.state_space, &addr, t, v)?;
        }
        Ok(())
    }

    fn atom(&mut self, data: &ast::AtomDetails, dst: &Op<'a>, addr: &Op<'a>, src: &Op<'a>) -> Result<()> {
        use ast::AtomicOp as A;
        let ast::Type::Scalar(t) = data.type_ else {
            bail!("vector atomics are not supported");
        };
        if t.size_of() != 4 {
            bail!("atomics on {t:?} are not supported");
        }
        let p = self.atomic_ptr(data.space, addr)?;
        let r = self.fresh();
        let direct = |f: &str, v: String| format!("let {r} = {f}({p}, {v});");
        match data.op {
            A::Add | A::And | A::Or | A::Xor | A::Exchange | A::UnsignedMin | A::UnsignedMax => {
                let f = match data.op {
                    A::Add => "atomicAdd",
                    A::And => "atomicAnd",
                    A::Or => "atomicOr",
                    A::Xor => "atomicXor",
                    A::Exchange => "atomicExchange",
                    A::UnsignedMin => "atomicMin",
                    _ => "atomicMax",
                };
                let v = self.read(src, bits_type(t))?;
                self.line(&direct(f, v));
                self.write(dst, bits_type(t), r)?;
            }
            A::FloatAdd | A::FloatMin | A::FloatMax | A::SignedMin | A::SignedMax | A::IncrementWrap | A::DecrementWrap => {
                let (vt, newf): (ScalarType, &dyn Fn(&str, &str) -> String) = match data.op {
                    A::FloatAdd => (ScalarType::F32, &|o, v| format!("bitcast<u32>(bitcast<f32>({o}) + {v})")),
                    A::FloatMin => (ScalarType::F32, &|o, v| format!("bitcast<u32>(min(bitcast<f32>({o}), {v}))")),
                    A::FloatMax => (ScalarType::F32, &|o, v| format!("bitcast<u32>(max(bitcast<f32>({o}), {v}))")),
                    A::SignedMin => (ScalarType::S32, &|o, v| format!("bitcast<u32>(min(bitcast<i32>({o}), {v}))")),
                    A::SignedMax => (ScalarType::S32, &|o, v| format!("bitcast<u32>(max(bitcast<i32>({o}), {v}))")),
                    A::IncrementWrap => (ScalarType::U32, &|o, v| format!("select({o} + 1u, 0u, {o} >= {v})")),
                    _ => (ScalarType::U32, &|o, v| format!("select({o} - 1u, {v}, {o} == 0u || {o} > {v})")),
                };
                let v = self.read(src, vt)?;
                let vv = self.fresh();
                self.line(&format!("let {vv} = {v};"));
                self.line(&format!("var {r} = atomicLoad({p});"));
                let n = newf(&r, &vv);
                self.line(&format!(
                    "loop {{ let x = atomicCompareExchangeWeak({p}, {r}, {n}); if (x.exchanged) {{ break; }} {r} = x.old_value; }}"
                ));
                self.write(dst, ScalarType::B32, r)?;
            }
        }
        Ok(())
    }
}

fn wide(t: ScalarType) -> ScalarType {
    match t {
        ScalarType::U16 => ScalarType::U32,
        ScalarType::S16 => ScalarType::S32,
        ScalarType::U32 => ScalarType::U64,
        ScalarType::S32 => ScalarType::S64,
        other => other,
    }
}

fn bits_type(t: ScalarType) -> ScalarType {
    match t.size_of() {
        1 => ScalarType::B8,
        2 => ScalarType::B16,
        8 => ScalarType::B64,
        _ => ScalarType::B32,
    }
}

fn signed_type(t: ScalarType) -> ScalarType {
    match t.size_of() {
        1 => ScalarType::S8,
        2 => ScalarType::S16,
        8 => ScalarType::S64,
        _ => ScalarType::S32,
    }
}

fn width(t: ScalarType) -> u32 {
    // 64-bit shifts only keep the low word; shifting it by >= 32 gives 0.
    (t.size_of() as u32 * 8).min(32)
}

fn sat(e: String, saturate: bool) -> String {
    if saturate {
        format!("clamp({e}, 0.0f, 1.0f)")
    } else {
        e
    }
}

/// Re-normalizes a narrow integer read from a 32-bit register.
fn narrow_read(e: String, t: ScalarType, ty: Ty) -> String {
    match (t.size_of(), ty) {
        (1 | 2, Ty::U) if t.kind() != ScalarKind::Float => format!("({e} & {}u)", (1u64 << (t.size_of() * 8)) - 1),
        (1 | 2, Ty::I) => {
            let s = 32 - t.size_of() as u32 * 8;
            format!("((({e}) << {s}u) >> {s}u)")
        }
        _ => e,
    }
}

fn narrow_write(e: String, t: ScalarType, ty: Ty) -> String {
    if t.size_of() < 4 && matches!(ty, Ty::U | Ty::I) {
        let u = conv(e, ty, Ty::U);
        format!("({u} & {}u)", (1u64 << (t.size_of() * 8)) - 1)
    } else {
        e
    }
}

fn var_size(info: &ast::VariableInfo<&str>) -> Result<(u32, u32)> {
    Ok(match &info.v_type {
        ast::Type::Scalar(t) => (t.size_of() as u32, t.size_of() as u32),
        ast::Type::Vector(n, t) => (*n as u32 * t.size_of() as u32, *n as u32 * t.size_of() as u32),
        ast::Type::Array(vec, t, dims) => {
            let el = t.size_of() as u32 * vec.map(|v| v.get() as u32).unwrap_or(1);
            (el * dims.iter().product::<u32>(), el)
        }
        ast::Type::Pointer(..) => (8, 8),
    })
}

enum Item<'s, 'a> {
    Label(&'a str),
    Var(&'s ast::MultiVariable<&'a str>),
    Inst(Option<&'s ast::PredAt<&'a str>>, &'s Inst<'a>),
}

fn flatten<'s, 'a>(body: &'s [ast::Statement<Op<'a>>], out: &mut Vec<Item<'s, 'a>>) {
    for s in body {
        match s {
            ast::Statement::Label(l) => out.push(Item::Label(l)),
            ast::Statement::Variable(v) => out.push(Item::Var(v)),
            ast::Statement::Instruction(p, i) => out.push(Item::Inst(p.as_ref(), i)),
            ast::Statement::Block(b) => flatten(b, out),
        }
    }
}

fn inst_name(i: &Inst<'_>) -> String {
    let dbg = format!("{:?}", std::mem::discriminant(i));
    let _ = dbg;
    // Instruction has no Debug; name it by its first word.
    let s = match i {
        Instruction::ShflSync { .. } => "shfl.sync",
        Instruction::Vote { .. } => "vote",
        Instruction::Call { .. } => "call (device functions)",
        Instruction::Mma { .. } => "mma",
        Instruction::LdMatrix { .. } => "ldmatrix",
        Instruction::CpAsync { .. } => "cp.async",
        Instruction::Dp4a { .. } => "dp4a",
        Instruction::Prmt { .. } => "prmt",
        Instruction::Bfe { .. } => "bfe",
        Instruction::Bfi { .. } => "bfi",
        Instruction::Popc { .. } => "popc",
        Instruction::Clz { .. } => "clz",
        Instruction::Brev { .. } => "brev",
        Instruction::Activemask { .. } => "activemask",
        Instruction::ReduxSync { .. } => "redux.sync",
        Instruction::Set { .. } => "set",
        Instruction::SetBool { .. } => "set (bool)",
        Instruction::Copysign { .. } => "copysign",
        Instruction::Mul24 { .. } => "mul24",
        Instruction::Shf { .. } => "shf",
        _ => "(other)",
    };
    s.to_string()
}

const MULHI: &str = r#"
fn hg_mulhi_u32(a: u32, b: u32) -> u32 {
  let a0 = a & 0xffffu; let a1 = a >> 16u; let b0 = b & 0xffffu; let b1 = b >> 16u;
  let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
  let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
  return p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
}
fn hg_mulhi_i32(a: i32, b: i32) -> i32 {
  var hi = hg_mulhi_u32(bitcast<u32>(a), bitcast<u32>(b));
  if (a < 0) { hi = hi - bitcast<u32>(b); }
  if (b < 0) { hi = hi - bitcast<u32>(a); }
  return bitcast<i32>(hi);
}
"#;
