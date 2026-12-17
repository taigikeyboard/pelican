//! Forward pass of the character language model 會意 (BopoMola release
//! `sj-sr-10-31m`) and of the Han-Lo models trained from it (`train/`): a
//! pre-LN decoder-only Transformer with learned positions and a tied
//! embedding, read from an SJTL or a TSLM int8 file.
//!
//! The file layout and the forward pass follow BopoMola's numpy reference
//! (`tools/lib/export_sjtl.py` `read_sjtl`, `tools/lib/tinylm.py` `NumpyLM`,
//! `ll_many`). Weights stay int8 in memory (≈ 31 MB instead of 124 MB as
//! f32): each matrix is repacked once into 16-column panels, and its per-row
//! scale is applied to the activations (`x · diag(s) · Q`) so the inner loop
//! only widens int8 to f32.
//!
//! Two ways to score. `Model::ll` takes finished candidates: `[BOS] +
//! context` runs once and keeps its keys and values; every candidate
//! continues from them, all candidates in one batch so each weight panel is
//! read once per batch. `State` (`state.rs`) reads one token at a time, for a
//! search that picks its next tokens by what the model has said so far.

mod state;

use std::collections::HashMap;
use std::fmt;

pub use state::State;

pub const PAD: u32 = 0;
pub const UNK: u32 = 1;
pub const BOS: u32 = 2;

/// Columns per weight panel.
const PANEL: usize = 16;
/// Rows of the activation matrix that share one pass over a panel.
const TILE: usize = 4;

#[derive(Debug)]
pub enum Error {
    Format(String),
    TooLong { tokens: usize, ctx: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Format(m) => write!(f, "language model file: {m}"),
            Error::TooLong { tokens, ctx } => {
                write!(f, "{tokens} tokens do not fit the context of {ctx}")
            }
        }
    }
}

impl std::error::Error for Error {}

fn bad(m: impl Into<String>) -> Error {
    Error::Format(m.into())
}

/// An int8 matrix `W` (k × n, used as `y = x · W`) repacked into panels of
/// 16 columns: panel `p` holds rows 0..k of columns `16p..16p+16`, the last
/// panel zero-padded. `row_scale[i]` restores row `i`; `col_scale`, when
/// present, restores column `j` instead (the transposed embedding).
struct Packed {
    k: usize,
    n: usize,
    data: Vec<i8>,
    row_scale: Option<Vec<f32>>,
    col_scale: Option<Vec<f32>>,
}

impl Packed {
    fn panels(n: usize) -> usize {
        n.div_ceil(PANEL)
    }

    /// From row-major `q` (k × n) with one scale per row.
    fn from_rows(q: &[i8], scale: Vec<f32>, k: usize, n: usize) -> Packed {
        let np = Self::panels(n);
        let mut data = vec![0i8; np * k * PANEL];
        for i in 0..k {
            for j in 0..n {
                data[(j / PANEL) * k * PANEL + i * PANEL + j % PANEL] = q[i * n + j];
            }
        }
        Packed {
            k,
            n,
            data,
            row_scale: Some(scale),
            col_scale: None,
        }
    }

    /// The transpose of row-major `q` (rows × cols) with one scale per row,
    /// so it multiplies as (cols × rows) with one scale per column.
    fn transposed(q: &[i8], scale: Vec<f32>, rows: usize, cols: usize) -> Packed {
        let (k, n) = (cols, rows);
        let np = Self::panels(n);
        let mut data = vec![0i8; np * k * PANEL];
        for r in 0..rows {
            for c in 0..cols {
                data[(r / PANEL) * k * PANEL + c * PANEL + r % PANEL] = q[r * cols + c];
            }
        }
        Packed {
            k,
            n,
            data,
            row_scale: None,
            col_scale: Some(scale),
        }
    }

    /// Element (i, j) of the stored int8 matrix, unscaled.
    fn q(&self, i: usize, j: usize) -> i8 {
        self.data[(j / PANEL) * self.k * PANEL + i * PANEL + j % PANEL]
    }

    /// `out (m × n) = x (m × k) · W`, overwriting `out`.
    fn matmul(&self, x: &[f32], m: usize, out: &mut [f32]) {
        let (k, n) = (self.k, self.n);
        debug_assert!(x.len() == m * k && out.len() == m * n);
        let scaled;
        let x = match &self.row_scale {
            Some(s) => {
                scaled = x
                    .chunks_exact(k)
                    .flat_map(|row| row.iter().zip(s).map(|(a, b)| a * b))
                    .collect::<Vec<f32>>();
                &scaled[..]
            }
            None => x,
        };
        // Blocks of rows keep their slice of x in cache while every panel
        // passes over it.
        const BLOCK: usize = 32;
        for r0 in (0..m).step_by(BLOCK) {
            let r1 = (r0 + BLOCK).min(m);
            for p in 0..Self::panels(n) {
                let panel = &self.data[p * k * PANEL..(p + 1) * k * PANEL];
                let c0 = p * PANEL;
                let cw = PANEL.min(n - c0);
                let mut t = r0;
                while t + TILE <= r1 {
                    tile::<TILE>(x, t, k, panel, out, n, c0, cw);
                    t += TILE;
                }
                while t < r1 {
                    tile::<1>(x, t, k, panel, out, n, c0, cw);
                    t += 1;
                }
            }
        }
        if let Some(s) = &self.col_scale {
            for row in out.chunks_exact_mut(n) {
                row.iter_mut().zip(s).for_each(|(o, s)| *o *= s);
            }
        }
    }
}

/// R rows of `x` (from row `t`) times one panel, written to `out` columns
/// `c0..c0 + cw`. Fixed-size arrays so the compiler keeps the accumulators
/// in SIMD registers (wasm simd128, NEON, SSE).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn tile<const R: usize>(
    x: &[f32],
    t: usize,
    k: usize,
    panel: &[i8],
    out: &mut [f32],
    n: usize,
    c0: usize,
    cw: usize,
) {
    use simd::F4;
    let mut acc = [[F4::zero(); PANEL / 4]; R];
    let rows: [&[f32]; R] = std::array::from_fn(|r| &x[(t + r) * k..(t + r + 1) * k]);
    for (i, q) in panel.as_chunks::<PANEL>().0.iter().enumerate() {
        let w = F4::widen16(q);
        for r in 0..R {
            let a = F4::splat(rows[r][i]);
            for c in 0..PANEL / 4 {
                acc[r][c] = acc[r][c].add(w[c].mul(a));
            }
        }
    }
    for r in 0..R {
        let mut row = [0f32; PANEL];
        for c in 0..PANEL / 4 {
            acc[r][c].store(&mut row[4 * c..4 * c + 4]);
        }
        out[(t + r) * n + c0..(t + r) * n + c0 + cw].copy_from_slice(&row[..cw]);
    }
}

/// Four f32 lanes: wasm simd128 or NEON, plain arrays elsewhere. Multiply
/// and add stay separate (no fused multiply-add) so the matmul rounds the
/// same on every target (exp / tanh / ln still come from each target's libm).
mod simd {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    mod imp {
        use std::arch::wasm32::*;
        #[derive(Clone, Copy)]
        pub struct F4(v128);
        impl F4 {
            #[inline(always)]
            pub fn zero() -> F4 {
                F4(f32x4_splat(0.0))
            }
            #[inline(always)]
            pub fn splat(a: f32) -> F4 {
                F4(f32x4_splat(a))
            }
            #[inline(always)]
            pub fn add(self, o: F4) -> F4 {
                F4(f32x4_add(self.0, o.0))
            }
            #[inline(always)]
            pub fn mul(self, o: F4) -> F4 {
                F4(f32x4_mul(self.0, o.0))
            }
            #[inline(always)]
            pub fn widen16(q: &[i8; 16]) -> [F4; 4] {
                // SAFETY: q is 16 readable bytes; v128_load allows any alignment.
                let v = unsafe { v128_load(q.as_ptr().cast()) };
                let lo = i16x8_extend_low_i8x16(v);
                let hi = i16x8_extend_high_i8x16(v);
                [
                    F4(f32x4_convert_i32x4(i32x4_extend_low_i16x8(lo))),
                    F4(f32x4_convert_i32x4(i32x4_extend_high_i16x8(lo))),
                    F4(f32x4_convert_i32x4(i32x4_extend_low_i16x8(hi))),
                    F4(f32x4_convert_i32x4(i32x4_extend_high_i16x8(hi))),
                ]
            }
            #[inline(always)]
            pub fn store(self, out: &mut [f32]) {
                out.copy_from_slice(&[
                    f32x4_extract_lane::<0>(self.0),
                    f32x4_extract_lane::<1>(self.0),
                    f32x4_extract_lane::<2>(self.0),
                    f32x4_extract_lane::<3>(self.0),
                ]);
            }
        }
    }

    // SAFETY (every block below): NEON is part of the aarch64 baseline.
    #[cfg(target_arch = "aarch64")]
    mod imp {
        use std::arch::aarch64::*;
        #[derive(Clone, Copy)]
        pub struct F4(float32x4_t);
        impl F4 {
            #[inline(always)]
            pub fn zero() -> F4 {
                F4(unsafe { vdupq_n_f32(0.0) })
            }
            #[inline(always)]
            pub fn splat(a: f32) -> F4 {
                F4(unsafe { vdupq_n_f32(a) })
            }
            #[inline(always)]
            pub fn add(self, o: F4) -> F4 {
                F4(unsafe { vaddq_f32(self.0, o.0) })
            }
            #[inline(always)]
            pub fn mul(self, o: F4) -> F4 {
                F4(unsafe { vmulq_f32(self.0, o.0) })
            }
            #[inline(always)]
            pub fn widen16(q: &[i8; 16]) -> [F4; 4] {
                // SAFETY: also, q is 16 readable bytes.
                unsafe {
                    let v = vld1q_s8(q.as_ptr());
                    let lo = vmovl_s8(vget_low_s8(v));
                    let hi = vmovl_high_s8(v);
                    [
                        F4(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)))),
                        F4(vcvtq_f32_s32(vmovl_high_s16(lo))),
                        F4(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)))),
                        F4(vcvtq_f32_s32(vmovl_high_s16(hi))),
                    ]
                }
            }
            #[inline(always)]
            pub fn store(self, out: &mut [f32]) {
                let out: &mut [f32; 4] = out.try_into().unwrap();
                // SAFETY: out is 4 writable f32.
                unsafe { vst1q_f32(out.as_mut_ptr(), self.0) }
            }
        }
    }

    #[cfg(not(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        target_arch = "aarch64"
    )))]
    mod imp {
        #[derive(Clone, Copy)]
        pub struct F4([f32; 4]);
        impl F4 {
            #[inline(always)]
            pub fn zero() -> F4 {
                F4([0.0; 4])
            }
            #[inline(always)]
            pub fn splat(a: f32) -> F4 {
                F4([a; 4])
            }
            #[inline(always)]
            pub fn add(self, o: F4) -> F4 {
                F4(std::array::from_fn(|i| self.0[i] + o.0[i]))
            }
            #[inline(always)]
            pub fn mul(self, o: F4) -> F4 {
                F4(std::array::from_fn(|i| self.0[i] * o.0[i]))
            }
            #[inline(always)]
            pub fn widen16(q: &[i8; 16]) -> [F4; 4] {
                std::array::from_fn(|c| F4(std::array::from_fn(|i| q[4 * c + i] as f32)))
            }
            #[inline(always)]
            pub fn store(self, out: &mut [f32]) {
                out.copy_from_slice(&self.0);
            }
        }
    }

    pub use imp::F4;
}

struct Layer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    qkv_w: Packed,
    qkv_b: Vec<f32>,
    proj_w: Packed,
    proj_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc1_w: Packed,
    fc1_b: Vec<f32>,
    fc2_w: Packed,
    fc2_b: Vec<f32>,
}

pub struct Model {
    pub n_layer: usize,
    pub n_head: usize,
    pub d: usize,
    pub ctx: usize,
    pub vocab_size: usize,
    /// The `[SEP]` token of the boundary format (SJTL0006 flag bit 0).
    pub sep: Option<u32>,
    ids: HashMap<String, u32>,
    /// emb (V × d) as its transpose (d × V): the output projection; also
    /// the source of the input embedding rows.
    emb_t: Packed,
    pos: Vec<f32>,
    lnf_w: Vec<f32>,
    lnf_b: Vec<f32>,
    layers: Vec<Layer>,
}

/// Little-endian reader over the file.
struct Cursor<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let end = self.at.checked_add(n).ok_or_else(|| bad("truncated"))?;
        let s = self.b.get(self.at..end).ok_or_else(|| bad("truncated"))?;
        self.at += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, Error> {
        Ok(self
            .take(4 * n)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect())
    }
    fn i8s(&mut self, n: usize) -> Result<Vec<i8>, Error> {
        Ok(self.take(n)?.iter().map(|&b| b as i8).collect())
    }
}

/// The file's configuration numbers.
struct Shape {
    n_layer: usize,
    n_head: usize,
    d: usize,
    ctx: usize,
    v: usize,
}

impl Shape {
    fn read(c: &mut Cursor) -> Result<Shape, Error> {
        let mut next = || c.u32().map(|x| x as usize);
        let shape = Shape {
            n_layer: next()?,
            n_head: next()?,
            d: next()?,
            ctx: next()?,
            v: next()?,
        };
        if shape.n_head == 0
            || shape.d == 0
            || !shape.d.is_multiple_of(shape.n_head)
            || shape.ctx < 2
            || shape.v < 4
        {
            return Err(bad("bad configuration"));
        }
        Ok(shape)
    }
}

struct Vocabulary {
    ids: HashMap<String, u32>,
    sep: Option<u32>,
}

/// The rest of an SJTL header. Its fusion parameters are skipped: this crate
/// only scores.
fn sjtl_header(c: &mut Cursor, magic: &[u8]) -> Result<(Shape, Vocabulary), Error> {
    let version = c.u32()?;
    if magic.get(..7) != Some(b"SJTL000") || !(1..=6).contains(&version) {
        return Err(bad("neither TSLM0001 nor SJTL0001–0006"));
    }
    if magic[7] != b'0' + version as u8 {
        return Err(bad("magic and version disagree"));
    }
    if c.u32()? != 1 {
        return Err(bad("only int8 weights are supported"));
    }
    let shape = Shape::read(c)?;
    // f64 chat alpha/tau, formal alpha/tau, the n-gram SHA-256.
    c.take(32 + 32)?;
    if version >= 2 {
        c.take(16)?; // deltas
    }
    if version >= 3 {
        c.take(96)?; // four (alpha, tau, delta) levels
    }
    if version >= 4 {
        c.take(32)?; // Kneser-Ney side file hash
    }
    if version >= 5 {
        c.u32()?; // left-context length
    }
    let mut boundary = false;
    if version == 6 {
        let (flags, _k) = (c.u32()?, c.u32()?);
        if flags > 1 {
            return Err(bad("unknown flags"));
        }
        boundary = flags == 1;
    }
    let n_chars = shape.v - 3 - boundary as usize;
    let mut ids = HashMap::new();
    for i in 0..n_chars {
        let ch = char::from_u32(c.u32()?).ok_or_else(|| bad("bad code point"))?;
        ids.insert(ch.to_string(), i as u32 + 3);
    }
    let sep = boundary.then_some(shape.v as u32 - 1);
    Ok((shape, Vocabulary { ids, sep }))
}

impl Model {
    /// Reads an int8 file: TSLM (`train/tslm.py`), or SJTL versions 1 to 6
    /// (`read_sjtl`).
    pub fn from_bytes(b: &[u8]) -> Result<Model, Error> {
        let mut c = Cursor { b, at: 0 };
        let magic = c.take(8)?;
        let (shape, vocabulary) = if magic == b"TSLM0001" {
            let shape = Shape::read(&mut c)?;
            let length = c.u32()? as usize;
            let table = std::str::from_utf8(c.take(length)?).map_err(|e| bad(e.to_string()))?;
            let ids: HashMap<String, u32> = table
                .split('\n')
                .enumerate()
                .map(|(i, token)| (token.to_owned(), i as u32))
                .collect();
            if ids.len() != shape.v || table.split('\n').count() != shape.v {
                return Err(bad("the token table does not match the vocabulary size"));
            }
            let sep = ids.get("<sep>").copied();
            (shape, Vocabulary { ids, sep })
        } else {
            sjtl_header(&mut c, magic)?
        };
        Model::read_tensors(c, shape, vocabulary)
    }

    fn read_tensors(
        mut c: Cursor,
        shape: Shape,
        Vocabulary { ids, sep }: Vocabulary,
    ) -> Result<Model, Error> {
        let Shape {
            n_layer,
            n_head,
            d,
            ctx,
            v,
        } = shape;
        let mat =
            |c: &mut Cursor, rows: usize, cols: usize| -> Result<(Vec<i8>, Vec<f32>), Error> {
                let len = rows
                    .checked_mul(cols)
                    .ok_or_else(|| bad("matrix too large"))?;
                let q = c.i8s(len)?;
                let s = c.f32s(rows)?;
                if s.iter().any(|x| !x.is_finite()) {
                    return Err(bad("non-finite scale"));
                }
                Ok((q, s))
            };
        let (eq, es) = mat(&mut c, v, d)?;
        let emb_t = Packed::transposed(&eq, es, v, d);
        drop(eq);
        let (pq, ps) = mat(&mut c, ctx, d)?;
        let pos = pq
            .chunks_exact(d)
            .zip(&ps)
            .flat_map(|(row, s)| row.iter().map(move |&q| q as f32 * s))
            .collect();
        let lnf_w = c.f32s(d)?;
        let lnf_b = c.f32s(d)?;
        // Grown as layers are read: the count comes from the file unchecked.
        let mut layers = Vec::new();
        for _ in 0..n_layer {
            let packed = |c: &mut Cursor, k: usize, n: usize| -> Result<Packed, Error> {
                let (q, s) = mat(c, k, n)?;
                Ok(Packed::from_rows(&q, s, k, n))
            };
            layers.push(Layer {
                ln1_w: c.f32s(d)?,
                ln1_b: c.f32s(d)?,
                qkv_w: packed(&mut c, d, 3 * d)?,
                qkv_b: c.f32s(3 * d)?,
                proj_w: packed(&mut c, d, d)?,
                proj_b: c.f32s(d)?,
                ln2_w: c.f32s(d)?,
                ln2_b: c.f32s(d)?,
                fc1_w: packed(&mut c, d, 4 * d)?,
                fc1_b: c.f32s(4 * d)?,
                fc2_w: packed(&mut c, 4 * d, d)?,
                fc2_b: c.f32s(d)?,
            });
        }
        if c.at != c.b.len() {
            return Err(bad("trailing bytes"));
        }
        Ok(Model {
            n_layer,
            n_head,
            d,
            ctx,
            vocab_size: v,
            sep,
            ids,
            emb_t,
            pos,
            lnf_w,
            lnf_b,
            layers,
        })
    }

    /// Characters to ids; characters outside the table are UNK.
    pub fn encode(&self, s: &str) -> Vec<u32> {
        s.chars()
            .map(|c| self.token(c.encode_utf8(&mut [0; 4])).unwrap_or(UNK))
            .collect()
    }

    /// The id of one token of the vocabulary, as the file spells it.
    pub fn token(&self, token: &str) -> Option<u32> {
        self.ids.get(token).copied()
    }

    /// For each candidate, Σ log10 P(cᵢ | [BOS] + context + c<ᵢ), as
    /// `ll_many` scores it. The context runs once; candidates continue from
    /// its keys and values. Unlike `ll_many`, the context is never truncated
    /// (one shared prefix cannot be cut per candidate): callers keep
    /// 1 + context + longest candidate ≤ ctx, else `TooLong`. Token ids come
    /// from [`Model::encode`]; an id ≥ the vocabulary size panics.
    pub fn ll(&self, context: &[u32], cands: &[&[u32]]) -> Result<Vec<f64>, Error> {
        let longest = cands.iter().map(|c| c.len()).max().unwrap_or(0);
        let tokens = 1 + context.len() + longest;
        if tokens > self.ctx {
            return Err(Error::TooLong {
                tokens,
                ctx: self.ctx,
            });
        }
        let mut prefix = Vec::with_capacity(1 + context.len());
        prefix.push(BOS);
        prefix.extend_from_slice(context);
        let empty = Kv::empty(self.n_layer);
        let (kv, last) = self.forward(&empty, &[&prefix], true);
        let kv = kv.into_iter().next().unwrap();
        let first = self.logits(&last[0][(prefix.len() - 1) * self.d..]);
        // Each candidate needs the distributions after all but its last token.
        let heads: Vec<&[u32]> = cands
            .iter()
            .map(|c| &c[..c.len().saturating_sub(1)])
            .collect();
        let (_, hidden) = self.forward(&kv, &heads, false);
        Ok(cands
            .iter()
            .zip(&hidden)
            .map(|(c, h)| {
                let Some((&c0, rest)) = c.split_first() else {
                    return 0.0;
                };
                let logits = self.logits(h);
                let mut sum = log_prob10(&first, c0);
                for (row, &next) in logits.chunks_exact(self.vocab_size).zip(rest) {
                    sum += log_prob10(row, next);
                }
                sum
            })
            .collect())
    }

    /// Final-norm hidden rows (m × d) to logits (m × V).
    fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        let m = hidden.len() / self.d;
        let mut out = vec![0f32; m * self.vocab_size];
        self.emb_t.matmul(hidden, m, &mut out);
        out
    }

    /// Runs `seqs`, each continuing after the `prefix` keys and values.
    /// Returns, per sequence, its own keys and values (when `keep`) and its
    /// hidden rows after the final LayerNorm.
    fn forward(&self, prefix: &Kv, seqs: &[&[u32]], keep: bool) -> (Vec<Kv>, Vec<Vec<f32>>) {
        let d = self.d;
        let p = prefix.len(d);
        let lens: Vec<usize> = seqs.iter().map(|s| s.len()).collect();
        let m: usize = lens.iter().sum();
        let starts: Vec<usize> = lens
            .iter()
            .scan(0, |a, &l| {
                let s = *a;
                *a += l;
                Some(s)
            })
            .collect();
        let mut x = vec![0f32; m * d];
        for (s, seq) in seqs.iter().enumerate() {
            for (t, &id) in seq.iter().enumerate() {
                let row = &mut x[(starts[s] + t) * d..(starts[s] + t + 1) * d];
                self.embed(id, p + t, row);
            }
        }
        let mut own: Vec<Kv> = (0..seqs.len()).map(|_| Kv::empty(self.n_layer)).collect();
        let h = self.run_layers(x, |li, qkv, att| {
            for (s, &len) in lens.iter().enumerate() {
                let rows = &qkv[starts[s] * 3 * d..(starts[s] + len) * 3 * d];
                let (pk, pv) = (&prefix.k[li][..], &prefix.v[li][..]);
                self.attend(rows, pk, pv, &mut att[starts[s] * d..(starts[s] + len) * d]);
                if keep {
                    let Kv { k, v } = &mut own[s];
                    let (k, v) = (&mut k[li], &mut v[li]);
                    k.extend_from_slice(pk);
                    v.extend_from_slice(pv);
                    for r in rows.chunks_exact(3 * d) {
                        k.extend_from_slice(&r[d..2 * d]);
                        v.extend_from_slice(&r[2 * d..]);
                    }
                }
            }
        });
        let hidden = lens
            .iter()
            .zip(&starts)
            .map(|(&len, &st)| h[st * d..(st + len) * d].to_vec())
            .collect();
        (own, hidden)
    }

    /// The input row of token `id` at `position`.
    fn embed(&self, id: u32, position: usize, row: &mut [f32]) {
        let d = self.d;
        let scale = self.emb_t.col_scale.as_ref().unwrap()[id as usize];
        let pos = &self.pos[position * d..(position + 1) * d];
        for (i, r) in row.iter_mut().enumerate() {
            *r = self.emb_t.q(i, id as usize) as f32 * scale + pos[i];
        }
    }

    /// Input rows `x` (m × d) through every layer and the final LayerNorm.
    /// `attend(layer, qkv, out)` fills each row's attention output (m × d)
    /// from the rows' queries, keys and values (m × 3d).
    fn run_layers(
        &self,
        mut x: Vec<f32>,
        mut attend: impl FnMut(usize, &[f32], &mut [f32]),
    ) -> Vec<f32> {
        let d = self.d;
        let m = x.len() / d;
        let mut h = vec![0f32; m * d];
        let mut qkv = vec![0f32; m * 3 * d];
        let mut att = vec![0f32; m * d];
        let mut tmp = vec![0f32; m * d];
        let mut ff = vec![0f32; m * 4 * d];
        for (li, l) in self.layers.iter().enumerate() {
            layer_norm(&x, &mut h, &l.ln1_w, &l.ln1_b);
            l.qkv_w.matmul(&h, m, &mut qkv);
            add_bias(&mut qkv, &l.qkv_b);
            attend(li, &qkv, &mut att);
            l.proj_w.matmul(&att, m, &mut tmp);
            add_bias(&mut tmp, &l.proj_b);
            x.iter_mut().zip(&tmp).for_each(|(a, b)| *a += b);
            layer_norm(&x, &mut h, &l.ln2_w, &l.ln2_b);
            l.fc1_w.matmul(&h, m, &mut ff);
            add_bias(&mut ff, &l.fc1_b);
            ff.iter_mut().for_each(|v| *v = gelu(*v));
            l.fc2_w.matmul(&ff, m, &mut tmp);
            add_bias(&mut tmp, &l.fc2_b);
            x.iter_mut().zip(&tmp).for_each(|(a, b)| *a += b);
        }
        layer_norm(&x, &mut h, &self.lnf_w, &self.lnf_b);
        h
    }

    /// Causal attention of one sequence's new rows (`qkv`, len × 3d) over the
    /// prefix keys / values (`pk`, `pv`, rows of d) plus its own rows up to
    /// itself; writes len × d into `out`.
    fn attend(&self, qkv: &[f32], pk: &[f32], pv: &[f32], out: &mut [f32]) {
        let d = self.d;
        let p = pk.len() / d;
        // Row j of keys (offset 1) or values (offset 2) over prefix + own.
        let row = |j: usize, off: usize| -> &[f32] {
            match j.checked_sub(p) {
                None => &[pk, pv][off - 1][j * d..(j + 1) * d],
                Some(t) => &qkv[t * 3 * d + off * d..t * 3 * d + (off + 1) * d],
            }
        };
        for (t, qrow) in qkv.chunks_exact(3 * d).enumerate() {
            let o = &mut out[t * d..(t + 1) * d];
            self.attend_row(&qrow[..d], p + t + 1, |j| row(j, 1), |j| row(j, 2), o);
        }
    }

    /// Attention of one query row over `n` key and value rows; writes d.
    fn attend_row<'a>(
        &self,
        query: &[f32],
        n: usize,
        key: impl Fn(usize) -> &'a [f32],
        value: impl Fn(usize) -> &'a [f32],
        out: &mut [f32],
    ) {
        let dh = self.d / self.n_head;
        let inv = 1.0 / (dh as f32).sqrt();
        let mut s = vec![0f32; n];
        for hd in 0..self.n_head {
            let head = hd * dh..(hd + 1) * dh;
            let q = &query[head.clone()];
            let mut max = f32::NEG_INFINITY;
            for (j, sj) in s.iter_mut().enumerate() {
                *sj = dot(q, &key(j)[head.clone()]) * inv;
                max = max.max(*sj);
            }
            let mut sum = 0f32;
            s.iter_mut().for_each(|v| {
                *v = (*v - max).exp();
                sum += *v
            });
            let oh = &mut out[head.clone()];
            oh.fill(0.0);
            for (j, &w) in s.iter().enumerate() {
                let w = w / sum;
                oh.iter_mut()
                    .zip(&value(j)[head.clone()])
                    .for_each(|(a, b)| *a += w * b);
            }
        }
    }
}

/// Keys and values per layer, rows of d.
struct Kv {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl Kv {
    fn empty(layers: usize) -> Kv {
        Kv {
            k: vec![Vec::new(); layers],
            v: vec![Vec::new(); layers],
        }
    }
    fn len(&self, d: usize) -> usize {
        self.k.first().map_or(0, |k| k.len() / d)
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Eight partial sums so the loop vectorizes.
    let mut acc = [0f32; 8];
    let ((a8, a_rest), (b8, b_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (ca, cb) in a8.iter().zip(b8) {
        for i in 0..8 {
            acc[i] += ca[i] * cb[i];
        }
    }
    let tail: f32 = a_rest.iter().zip(b_rest).map(|(x, y)| x * y).sum();
    acc.iter().sum::<f32>() + tail
}

fn layer_norm(x: &[f32], out: &mut [f32], w: &[f32], b: &[f32]) {
    let d = w.len();
    for (xr, or) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        let mu = xr.iter().sum::<f32>() / d as f32;
        let var = xr.iter().map(|v| (v - mu) * (v - mu)).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for i in 0..d {
            or[i] = (xr[i] - mu) * inv * w[i] + b[i];
        }
    }
}

fn add_bias(x: &mut [f32], b: &[f32]) {
    for row in x.chunks_exact_mut(b.len()) {
        row.iter_mut().zip(b).for_each(|(a, c)| *a += c);
    }
}

/// GELU, tanh form (`tinylm._gelu`).
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

/// log10 softmax of one logits row at `id`.
fn log_prob10(z: &[f32], id: u32) -> f64 {
    (z[id as usize] as f64 - log_sum_exp(z)) / std::f64::consts::LN_10
}

/// ln Σ exp(z), accumulated in f64.
fn log_sum_exp(z: &[f32]) -> f64 {
    let max = z.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
    let sum: f64 = z.iter().map(|&v| (v as f64 - max).exp()).sum();
    max + sum.ln()
}
