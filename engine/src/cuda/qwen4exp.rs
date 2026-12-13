//! The CUDA path of `qwen4exp` (Qwen3.8 Flash Next, Qwen4-35B-A3B), the
//! NVIDIA GPU version of [`crate::model::qwen4exp`], whose math the kernels
//! of `qwen4exp.cu` follow.

use super::*;
use crate::model::qwen4exp::{Hc, Q4Layer, Qwen4Exp, Qwen4ExpConfig, ngram_rows};

/// Tokens whose sparse attention blocks are scored at once
const QSA_ROWS: usize = 64;
/// Most rows of the n-gram conv's history the kernel holds (`Q4_MAX_HIST`)
const MAX_HIST: usize = 16;

#[repr(C)]
struct HcArgs {
    a: DevPtr,
    b: DevPtr,
    c: DevPtr,
    e: i32,
    hc: i32,
    rows: i32,
    eps: f32,
    inv: f32,
    pad: i32,
}

#[repr(C)]
struct PleGateArgs {
    key: DevPtr,
    value: DevPtr,
    res: DevPtr,
    nkey: DevPtr,
    nquery: DevPtr,
    nconv: DevPtr,
    gated: DevPtr,
    normed: DevPtr,
    e: i32,
    hc: i32,
    eps: f32,
    inv_sqrt: f32,
}

#[repr(C)]
struct PleConvArgs {
    normed: DevPtr,
    gated: DevPtr,
    w: DevPtr,
    state: DevPtr,
    res: DevPtr,
    params: DevPtr,
    channels: i32,
    n: i32,
    taps: i32,
    dil: i32,
    hist: i32,
    slots: i32,
    save: i32,
    pad: i32,
}

#[repr(C)]
struct QsaArgs {
    ik: DevPtr,
    idx: DevPtr,
    k_norm: DevPtr,
    inv_freq: DevPtr,
    pooled: DevPtr,
    iq: DevPtr,
    q_norm: DevPtr,
    score: DevPtr,
    sel: DevPtr,
    count: DevPtr,
    params: DevPtr,
    d: i32,
    heads: i32,
    kpool: i32,
    n_rot: i32,
    pos0: i32,
    n: i32,
    n_top: i32,
    eps: f32,
    scale: f32,
    score_stride: i32,
    sel_stride: i32,
    pad: i32,
}

#[repr(C)]
struct SelAttnArgs {
    qg: DevPtr,
    q: DevPtr,
    k_cache: DevPtr,
    v_cache: DevPtr,
    sel: DevPtr,
    count: DevPtr,
    o: DevPtr,
    n_head: i32,
    n_kv: i32,
    hd: i32,
    sel_stride: i32,
    scale: f32,
    pad: i32,
}

#[repr(C)]
struct Q4MtpInputArgs {
    embs: DevPtr,
    enorm: DevPtr,
    prev: DevPtr,
    rest: DevPtr,
    hnorm: DevPtr,
    out: DevPtr,
    e: i32,
    hc: i32,
    has_prev: i32,
    eps: f32,
}

pub(super) struct Q4Kernels {
    pub(super) hc_norm: Func,
    pub(super) hc_silu: Func,
    pub(super) hc_mix: Func,
    pub(super) hc_combine: Func,
    pub(super) ple_gate: Func,
    pub(super) ple_conv: Func,
    pub(super) qsa_k_store: Func,
    pub(super) qsa_pool: Func,
    pub(super) qsa_query: Func,
    pub(super) qsa_score: Func,
    pub(super) qsa_select: Func,
    pub(super) attn_sel: Func,
    pub(super) q4_mtp_input: Func,
}

impl Q4Kernels {
    pub(super) fn load(f: &dyn Fn(&str) -> Result<Func, Error>) -> Result<Self, Error> {
        Ok(Q4Kernels {
            hc_norm: f("hc_norm")?,
            hc_silu: f("hc_silu")?,
            hc_mix: f("hc_mix")?,
            hc_combine: f("hc_combine")?,
            ple_gate: f("ple_gate")?,
            ple_conv: f("ple_conv")?,
            qsa_k_store: f("qsa_k_store")?,
            qsa_pool: f("qsa_pool")?,
            qsa_query: f("qsa_query")?,
            qsa_score: f("qsa_score")?,
            qsa_select: f("qsa_select")?,
            attn_sel: f("attn_sel")?,
            q4_mtp_input: f("q4_mtp_input")?,
        })
    }
}

/// Whether the CUDA kernels take the geometry of `qwen4exp`
pub(super) fn check(c: &Config, q: &Qwen4ExpConfig) -> Result<(), Error> {
    if q.idx_dim > 256
        || !q.idx_dim.is_multiple_of(32)
        || c.n_rot > q.idx_dim
        || !c.n_rot.is_multiple_of(64)
    {
        return Err(backend(
            "cuda: qwen4exp indexer keys must be a multiple of 32 up to 256 with n_rot a multiple of 64",
        ));
    }
    if !c.attn_gate || c.head_dim > 512 || !c.head_dim.is_multiple_of(32) {
        return Err(backend("cuda: qwen4exp requires gated attention with head_dim <= 512"));
    }
    if !q.hc_rank.is_multiple_of(32) {
        return Err(backend("cuda: qwen4exp hyper_connection.low_rank not a multiple of 32"));
    }
    if q.ple
        .as_ref()
        .is_some_and(|p| p.hist() > MAX_HIST || p.hist() == 0)
    {
        return Err(backend(
            "cuda: qwen4exp n-gram conv history of more than 16 rows",
        ));
    }
    Ok(())
}

/// Ints a token's row of attended positions takes
fn sel_stride(q: &Qwen4ExpConfig) -> usize {
    (q.top_k / q.kpool.max(1) + 1) * q.kpool.max(1)
}

pub(super) struct GpuHc {
    norm: Buf,
    down: GpuWeight,
    up: GpuWeight,
    inject: Option<GpuWeight>,
}

impl GpuHc {
    fn place(h: &Hc<'_>, placer: &mut Placer) -> Result<Self, Error> {
        Ok(GpuHc {
            norm: if placer.dry {
                Buf::none()
            } else {
                Buf::from_f32(&h.norm)?
            },
            down: placer.weight(&h.down)?,
            up: placer.weight(&h.up)?,
            inject: h.inject.as_ref().map(|w| placer.weight(w)).transpose()?,
        })
    }
}

struct GpuIndexer {
    q: GpuWeight,
    k: GpuWeight,
    q_norm: Buf,
    k_norm: Buf,
}

struct GpuPle {
    key: GpuWeight,
    value: GpuWeight,
    norm_key: Buf,
    norm_query: Buf,
    norm_conv: Buf,
    conv: Buf,
}

struct Q4GpuLayer {
    attn_hc: GpuHc,
    ffn_hc: GpuHc,
    mixer: GpuMixer,
    ffn: GpuFfn,
    indexer: Option<GpuIndexer>,
    ple: Option<GpuPle>,
}

pub(super) struct GpuQ4Mtp {
    enorm: Buf,
    hnorm: Buf,
    eh_proj: GpuWeight,
    layer: Q4GpuLayer,
    head: GpuHc,
}

pub(super) struct GpuQ4 {
    layers: Vec<Q4GpuLayer>,
    head: GpuHc,
    pub(super) mtp: Option<GpuQ4Mtp>,
}

fn place_layer_non_experts(l: &Q4Layer<'_>, placer: &mut Placer) -> Result<Q4GpuLayer, Error> {
    let dry = placer.dry;
    let f32_buf = move |v: &[f32]| -> Result<Buf, Error> {
        if dry {
            Ok(Buf::none())
        } else {
            Buf::from_f32(v)
        }
    };
    Ok(Q4GpuLayer {
        attn_hc: GpuHc::place(&l.attn_hc, placer)?,
        ffn_hc: GpuHc::place(&l.ffn_hc, placer)?,
        mixer: placer.mixer(&l.mixer)?,
        ffn: placer.ffn(&l.ffn)?,
        indexer: match &l.indexer {
            Some(ix) => Some(GpuIndexer {
                q: placer.weight(&ix.q)?,
                k: placer.weight(&ix.k)?,
                q_norm: f32_buf(&ix.q_norm)?,
                k_norm: f32_buf(&ix.k_norm)?,
            }),
            None => None,
        },
        ple: match &l.ple {
            Some(p) => Some(GpuPle {
                key: placer.weight(&p.key)?,
                value: placer.weight(&p.value)?,
                norm_key: f32_buf(&p.norm_key)?,
                norm_query: f32_buf(&p.norm_query)?,
                norm_conv: f32_buf(&p.norm_conv)?,
                conv: f32_buf(&p.conv)?,
            }),
            None => None,
        },
    })
}

fn place_layer_experts(gl: &mut Q4GpuLayer, l: &Q4Layer<'_>, placer: &mut Placer) -> Result<(), Error> {
    if let (GpuFfn::Moe(gm), Ffn::Moe(m)) = (&mut gl.ffn, &l.ffn) {
        gm.gate = placer.experts(&m.gate)?;
        gm.up = placer.experts(&m.up)?;
        gm.down = placer.experts(&m.down)?;
    }
    Ok(())
}

/// Place `qwen4exp`'s weights: output head, head mixer, every layer's
/// non-expert weights, MTP non-expert weights, then the trunk and MTP experts
pub(super) fn place(
    model: &Model<'_>,
    m: &Qwen4Exp<'_>,
    placer: &mut Placer,
) -> Result<(GpuWeight, GpuQ4), Error> {
    let output = placer.weight(&model.output)?;
    let head = GpuHc::place(&m.head_hc, placer)?;
    let mut layers = Vec::with_capacity(m.layers.len());
    for l in &m.layers {
        layers.push(place_layer_non_experts(l, placer)?);
    }
    let mut mtp = match &m.mtp {
        Some(mt) => Some(GpuQ4Mtp {
            enorm: if placer.dry {
                Buf::none()
            } else {
                Buf::from_f32(&mt.enorm)?
            },
            hnorm: if placer.dry {
                Buf::none()
            } else {
                Buf::from_f32(&mt.hnorm)?
            },
            eh_proj: placer.weight(&mt.eh_proj)?,
            layer: place_layer_non_experts(&mt.layer, placer)?,
            head: GpuHc::place(&mt.head_hc, placer)?,
        }),
        None => None,
    };
    for (gl, l) in layers.iter_mut().zip(&m.layers) {
        place_layer_experts(gl, l, placer)?;
    }
    if let (Some(gm), Some(mt)) = (&mut mtp, &m.mtp) {
        place_layer_experts(&mut gm.layer, &mt.layer, placer)?;
    }
    Ok((output, GpuQ4 { layers, head, mtp }))
}

/// Largest dense/shared matrix and largest experts tensor across `qwen4exp`
/// trunk and MTP layers
pub(super) fn largest_ffn(m: &Qwen4Exp<'_>) -> (usize, usize) {
    let w = |w: &Weight<'_>| w.rows * device_row_bytes(w.ty, w.cols);
    let x = |x: &Experts<'_>| x.data.len() / x.row_bytes() * device_row_bytes(x.ty, x.cols);
    let (mut dense, mut experts) = (0, 0);
    for l in m.layers.iter().chain(m.mtp.as_ref().map(|mt| &mt.layer)) {
        match &l.ffn {
            Ffn::Dense { gate, up, down } => dense = dense.max(w(gate).max(w(up)).max(w(down))),
            Ffn::Moe(mo) => {
                experts = experts.max(x(&mo.gate).max(x(&mo.up)).max(x(&mo.down)));
                if let Some(s) = &mo.shared {
                    dense = dense.max(w(&s.gate).max(w(&s.up)).max(w(&s.down)));
                }
            }
        }
    }
    (dense, experts)
}

/// The activations of a pass of `qwen4exp` beyond the other models'
pub(super) struct Q4Scratch {
    res: Buf,
    xn: Buf,
    gate: Buf,
    lo: Buf,
    inject: Buf,
    emb: Buf,
    key: Buf,
    value: Buf,
    gated: Buf,
    normed: Buf,
    ik: Buf,
    iq: Buf,
    sel: Buf,
    count: Buf,
    mtp_res: Option<Buf>,
}

/// Bytes of the buffers of [`Q4Scratch`], in order, for passes of `b` tokens
pub(super) fn scratch_bytes(c: &Config, b: usize, mtp: bool) -> Vec<usize> {
    let Some(q) = &c.qwen4exp else {
        return Vec::new();
    };
    let (e, hcd) = (c.n_embd, q.hc_dim(c.n_embd));
    let ple = q.ple.is_some() as usize;
    let mut v = vec![
        sz(4 * b * hcd),
        sz(4 * b * hcd),
        sz(4 * b * hcd),
        sz(4 * b * q.hc_rank),
        sz(4 * b * q.hc),
        sz(4 * b * e * ple),
        sz(4 * b * hcd * ple),
        sz(4 * b * e * ple),
        sz(4 * b * hcd * ple),
        sz(4 * b * hcd * ple),
        sz(4 * b * q.idx_dim),
        sz(4 * b * q.idx_heads * q.idx_dim),
        sz(4 * b * sel_stride(q)),
        sz(4 * b),
    ];
    if mtp {
        v.push(sz(4 * b * hcd));
    }
    v
}

impl Q4Scratch {
    pub(super) fn new(c: &Config, b: usize, mtp: bool) -> Result<Option<Self>, Error> {
        if c.qwen4exp.is_none() {
            return Ok(None);
        }
        let bytes = scratch_bytes(c, b, mtp);
        Ok(Some(Q4Scratch {
            res: Buf::zeroed(bytes[0])?,
            xn: Buf::zeroed(bytes[1])?,
            gate: Buf::zeroed(bytes[2])?,
            lo: Buf::zeroed(bytes[3])?,
            inject: Buf::zeroed(bytes[4])?,
            emb: Buf::zeroed(bytes[5])?,
            key: Buf::zeroed(bytes[6])?,
            value: Buf::zeroed(bytes[7])?,
            gated: Buf::zeroed(bytes[8])?,
            normed: Buf::zeroed(bytes[9])?,
            ik: Buf::zeroed(bytes[10])?,
            iq: Buf::zeroed(bytes[11])?,
            sel: Buf::zeroed(bytes[12])?,
            count: Buf::zeroed(bytes[13])?,
            mtp_res: if mtp {
                Some(Buf::zeroed(bytes[14])?)
            } else {
                None
            },
        }))
    }
}

pub(super) enum Q4Slot {
    Plain,
    Qsa { idx: Buf, pooled: Buf },
    Ple { conv: Buf },
}

impl Q4Slot {
    fn bytes(&self) -> usize {
        match self {
            Q4Slot::Plain => 0,
            Q4Slot::Qsa { idx, pooled } => idx.bytes + pooled.bytes,
            Q4Slot::Ple { conv } => conv.bytes,
        }
    }
}

/// A sequence's state of `qwen4exp` beyond the other models'
pub(super) struct Q4Seq {
    tokens: Vec<TokenId>,
    layers: Vec<Q4Slot>,
    mtp_qsa: Option<Q4Slot>,
    score: Option<Buf>,
    pinned_res: HostBuf,
    pinned_ple: Option<HostBuf>,
}

/// Bytes of a sequence's device state of `qwen4exp`:
/// (kv, recurrent, scratch, kv_per_token)
pub(super) fn seq_bytes(
    c: &Config,
    context: usize,
    slots: usize,
    max_batch: usize,
    mtp: bool,
) -> (usize, usize, usize, usize) {
    let Some(q) = &c.qwen4exp else {
        return (0, 0, 0, 0);
    };
    let n_qsa = q.qsa.iter().filter(|&&s| s).count() + (mtp && q.mtp_qsa) as usize;
    let pools = q.pools(context);
    let kv = n_qsa * (sz(4 * context * q.idx_dim) + sz(4 * pools * q.idx_dim));
    let recurrent = q
        .ple
        .as_ref()
        .map_or(0, |p| sz(slots * 4 * p.hist() * q.hc_dim(c.n_embd)));
    let scratch = if n_qsa > 0 {
        sz(4 * QSA_ROWS.min(max_batch.max(1)) * pools.max(1))
    } else {
        0
    };
    let per_token = n_qsa * 4 * (q.idx_dim + q.idx_dim / q.kpool.max(1));
    (kv, recurrent, scratch, per_token)
}

impl Q4Seq {
    pub(super) fn new(
        c: &Config,
        context: usize,
        slots: usize,
        max_batch: usize,
        mtp: bool,
    ) -> Result<Self, Error> {
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let hcd = q.hc_dim(c.n_embd);
        let mut layers = Vec::with_capacity(c.n_layer);
        for i in 0..c.n_layer {
            layers.push(match &q.ple {
                _ if q.qsa[i] => Q4Slot::Qsa {
                    idx: Buf::zeroed(4 * context * q.idx_dim)?,
                    pooled: Buf::zeroed(4 * q.pools(context) * q.idx_dim)?,
                },
                Some(p) if p.layer == i => Q4Slot::Ple {
                    conv: Buf::zeroed(slots * 4 * p.hist() * hcd)?,
                },
                _ => Q4Slot::Plain,
            });
        }
        let mtp_qsa = if mtp && q.mtp_qsa {
            Some(Q4Slot::Qsa {
                idx: Buf::zeroed(4 * context * q.idx_dim)?,
                pooled: Buf::zeroed(4 * q.pools(context) * q.idx_dim)?,
            })
        } else {
            None
        };
        let has_qsa = q.qsa.contains(&true) || mtp_qsa.is_some();
        let score = if has_qsa {
            Some(Buf::zeroed(
                4 * QSA_ROWS.min(max_batch.max(1)) * q.pools(context).max(1),
            )?)
        } else {
            None
        };
        let mut tokens = Vec::new();
        tokens
            .try_reserve_exact(context)
            .map_err(|_| Error::OutOfMemory { bytes: 4 * context })?;
        let gb = GRAPH_TOKENS.min(max_batch.max(1));
        let pinned_res = HostBuf::new(4 * gb * hcd)?;
        let pinned_ple = if q.ple.is_some() {
            Some(HostBuf::new(4 * gb * c.n_embd)?)
        } else {
            None
        };
        Ok(Q4Seq {
            tokens,
            layers,
            mtp_qsa,
            score,
            pinned_res,
            pinned_ple,
        })
    }

    pub(super) fn device_bytes(&self) -> usize {
        self.layers.iter().map(Q4Slot::bytes).sum::<usize>()
            + self.mtp_qsa.as_ref().map_or(0, Q4Slot::bytes)
            + self.score.as_ref().map_or(0, |b| b.bytes)
    }
}

pub(super) struct Q4Snapshot {
    layers: Vec<Option<(Vec<u8>, Vec<u8>)>>,
    mtp_qsa: Option<(Vec<u8>, Vec<u8>)>,
    tokens: Vec<TokenId>,
}

impl Q4Seq {
    pub(super) fn snapshot(
        &self,
        c: &Config,
        n_past: usize,
        slot: usize,
        mtp_rows: Option<usize>,
        bytes: &mut usize,
    ) -> Result<Q4Snapshot, Error> {
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let mut copy = |buf: &Buf, offset: usize, len: usize| -> Result<Vec<u8>, Error> {
            let mut out = Vec::new();
            out.try_reserve_exact(len)
                .map_err(|_| Error::OutOfMemory { bytes: len })?;
            out.resize(len, 0);
            buf.read(offset, &mut out);
            *bytes += len;
            Ok(out)
        };
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            layers.push(match l {
                Q4Slot::Plain => None,
                Q4Slot::Qsa { idx, pooled } => Some((
                    copy(idx, 0, 4 * n_past * q.idx_dim)?,
                    copy(pooled, 0, 4 * (n_past / q.kpool) * q.idx_dim)?,
                )),
                Q4Slot::Ple { conv } => {
                    let p = q.ple.as_ref().expect("an n-gram config");
                    let len = 4 * p.hist() * q.hc_dim(c.n_embd);
                    Some((copy(conv, slot * len, len)?, Vec::new()))
                }
            });
        }
        let mtp_qsa = match (&self.mtp_qsa, mtp_rows) {
            (Some(Q4Slot::Qsa { idx, pooled }), Some(rows)) => Some((
                copy(idx, 0, 4 * rows * q.idx_dim)?,
                copy(pooled, 0, 4 * (rows / q.kpool) * q.idx_dim)?,
            )),
            _ => None,
        };
        *bytes += 4 * n_past;
        Ok(Q4Snapshot {
            layers,
            mtp_qsa,
            tokens: self.tokens[..n_past].to_vec(),
        })
    }

    pub(super) fn fits(
        &self,
        c: &Config,
        snap: &Q4Snapshot,
        n_past: usize,
        mtp_rows: Option<usize>,
    ) -> bool {
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let mtp_ok = match (&self.mtp_qsa, &snap.mtp_qsa, mtp_rows) {
            (Some(Q4Slot::Qsa { .. }), Some((idx, pooled)), Some(rows)) => {
                idx.len() == 4 * rows * q.idx_dim
                    && pooled.len() == 4 * (rows / q.kpool) * q.idx_dim
            }
            (None, _, _) => true,
            _ => false,
        };
        mtp_ok
            && snap.tokens.len() == n_past
            && self.layers.len() == snap.layers.len()
            && self
                .layers
                .iter()
                .zip(&snap.layers)
                .all(|(l, s)| match (l, s) {
                    (Q4Slot::Plain, None) => true,
                    (Q4Slot::Qsa { .. }, Some((idx, pooled))) => {
                        idx.len() == 4 * n_past * q.idx_dim
                            && pooled.len() == 4 * (n_past / q.kpool) * q.idx_dim
                    }
                    (Q4Slot::Ple { .. }, Some((conv, _))) => q
                        .ple
                        .as_ref()
                        .is_some_and(|p| conv.len() == 4 * p.hist() * q.hc_dim(c.n_embd)),
                    _ => false,
                })
    }

    pub(super) fn restore(&mut self, snap: &Q4Snapshot) {
        for (l, s) in self.layers.iter().zip(&snap.layers) {
            match (l, s) {
                (Q4Slot::Qsa { idx, pooled }, Some((si, sp))) => {
                    idx.write(0, si);
                    pooled.write(0, sp);
                }
                (Q4Slot::Ple { conv }, Some((sc, _))) => {
                    conv.write(0, sc);
                }
                _ => {}
            }
        }
        if let (Some(Q4Slot::Qsa { idx, pooled }), Some((si, sp))) = (&self.mtp_qsa, &snap.mtp_qsa)
        {
            idx.write(0, si);
            pooled.write(0, sp);
        }
        self.tokens.clear();
        self.tokens.extend_from_slice(&snap.tokens);
    }
}

impl CudaEngine<'_> {
    fn encode_hc_mix(
        &self,
        s: &Scratch,
        qs: &Q4Scratch,
        h: &GpuHc,
        res: DevPtr,
        rows: usize,
        out: DevPtr,
    ) {
        let c = self.cfg();
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let (e, hcd) = (c.n_embd, q.hc_dim(c.n_embd));
        let inv = 1.0 / q.hc as f32;
        let args = HcArgs {
            a: res,
            b: h.norm.ptr,
            c: qs.xn.ptr,
            e: e as i32,
            hc: q.hc as i32,
            rows: rows as i32,
            eps: c.eps,
            inv,
            pad: 0,
        };
        self.d.launch(
            self.k.q4.hc_norm,
            [(rows * q.hc) as u32, 1, 1],
            [256, 1, 1],
            0,
            &args,
        );
        let xn = Act::new(qs.xn.ptr, rows, hcd, &s.q8[1]);
        match &h.inject {
            Some(inj) => self.matmuls(&[(&h.down, qs.lo.ptr), (inj, qs.inject.ptr)], &xn),
            None => self.matmul(&h.down, &xn, qs.lo.ptr),
        }
        let args = HcArgs {
            a: qs.lo.ptr,
            b: 0,
            c: 0,
            e: q.hc_rank as i32,
            hc: q.hc as i32,
            rows: rows as i32,
            eps: c.eps,
            inv,
            pad: 0,
        };
        self.d.launch(
            self.k.q4.hc_silu,
            [(rows * q.hc_rank).div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &args,
        );
        let lo = Act::new(qs.lo.ptr, rows, q.hc_rank, &s.q8[1]);
        self.matmul(&h.up, &lo, qs.gate.ptr);
        let args = HcArgs {
            a: qs.xn.ptr,
            b: qs.gate.ptr,
            c: out,
            e: e as i32,
            hc: q.hc as i32,
            rows: rows as i32,
            eps: c.eps,
            inv,
            pad: 0,
        };
        self.d.launch(
            self.k.q4.hc_mix,
            [e.div_ceil(256) as u32, rows as u32, 1],
            [256, 1, 1],
            0,
            &args,
        );
    }

    fn encode_hc_combine(&self, qs: &Q4Scratch, res: DevPtr, y: DevPtr, rows: usize) {
        let c = self.cfg();
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let hcd = q.hc_dim(c.n_embd);
        let args = HcArgs {
            a: res,
            b: y,
            c: qs.inject.ptr,
            e: c.n_embd as i32,
            hc: q.hc as i32,
            rows: rows as i32,
            eps: c.eps,
            inv: 1.0 / q.hc as f32,
            pad: 0,
        };
        self.d.launch(
            self.k.q4.hc_combine,
            [hcd.div_ceil(256) as u32, rows as u32, 1],
            [256, 1, 1],
            0,
            &args,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_ple(
        &self,
        s: &Scratch,
        qs: &Q4Scratch,
        p: &GpuPle,
        slot: &Q4Slot,
        n: usize,
        params: DevPtr,
        slots: usize,
        save: bool,
    ) {
        let c = self.cfg();
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let pc = q.ple.as_ref().expect("an n-gram config");
        let (e, hcd) = (c.n_embd, q.hc_dim(c.n_embd));
        let emb = Act::new(qs.emb.ptr, n, e, &s.q8[0]);
        self.matmuls(&[(&p.key, qs.key.ptr), (&p.value, qs.value.ptr)], &emb);
        let gargs = PleGateArgs {
            key: qs.key.ptr,
            value: qs.value.ptr,
            res: qs.res.ptr,
            nkey: p.norm_key.ptr,
            nquery: p.norm_query.ptr,
            nconv: p.norm_conv.ptr,
            gated: qs.gated.ptr,
            normed: qs.normed.ptr,
            e: e as i32,
            hc: q.hc as i32,
            eps: c.eps,
            inv_sqrt: 1.0 / (e as f32).sqrt(),
        };
        self.d.launch(
            self.k.q4.ple_gate,
            [(n * q.hc) as u32, 1, 1],
            [256, 1, 1],
            0,
            &gargs,
        );
        let Q4Slot::Ple { conv } = slot else {
            unreachable!("the n-gram layer's state")
        };
        let cargs = PleConvArgs {
            normed: qs.normed.ptr,
            gated: qs.gated.ptr,
            w: p.conv.ptr,
            state: conv.ptr,
            res: qs.res.ptr,
            params,
            channels: hcd as i32,
            n: n as i32,
            taps: pc.conv_kernel as i32,
            dil: pc.ngram as i32,
            hist: pc.hist() as i32,
            slots: slots as i32,
            save: save as i32,
            pad: 0,
        };
        self.d.launch(
            self.k.q4.ple_conv,
            [hcd.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &cargs,
        );
    }

    /// Update QSA indexer caches (reading `pos0` from `params`) and, when
    /// `sparse_pos0` is `Some((pos0, context))` (meaning `(pos0 + n)/kpool > n_top`),
    /// select attended positions into `qs.sel`/`qs.count` and return `true`.
    #[allow(clippy::too_many_arguments)]
    fn encode_qsa(
        &self,
        s: &Scratch,
        qs: &Q4Scratch,
        ix: &GpuIndexer,
        slot: &Q4Slot,
        score: Option<&Buf>,
        n: usize,
        params: DevPtr,
        sparse_pos0: Option<(usize, usize)>,
    ) -> bool {
        let c = self.cfg();
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let (e, d, kp) = (c.n_embd, q.idx_dim, q.kpool);
        let n_top = q.top_k / kp;
        let stride = sel_stride(q);
        let Q4Slot::Qsa { idx, pooled } = slot else {
            unreachable!("a sparse attention layer's state")
        };
        let hx = Act::new(s.h.ptr, n, e, &s.q8[0]);
        self.matmul(&ix.k, &hx, qs.ik.ptr);
        let mut args = QsaArgs {
            ik: qs.ik.ptr,
            idx: idx.ptr,
            k_norm: ix.k_norm.ptr,
            inv_freq: self.inv_freq.ptr,
            pooled: pooled.ptr,
            iq: qs.iq.ptr,
            q_norm: ix.q_norm.ptr,
            score: score.map_or(0, |b| b.ptr),
            sel: qs.sel.ptr,
            count: qs.count.ptr,
            params,
            d: d as i32,
            heads: q.idx_heads as i32,
            kpool: kp as i32,
            n_rot: c.n_rot as i32,
            pos0: 0,
            n: n as i32,
            n_top: n_top as i32,
            eps: c.eps,
            scale: 1.0 / (d as f32).sqrt(),
            score_stride: 1,
            sel_stride: stride as i32,
            pad: 0,
        };
        self.d.launch(
            self.k.q4.qsa_k_store,
            [(n * d).div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &args,
        );
        // at most n / kpool + 1 blocks can complete in a pass of n tokens
        let max_pools = n / kp + 1;
        self.d.launch(
            self.k.q4.qsa_pool,
            [max_pools as u32, 1, 1],
            [32, 1, 1],
            0,
            &args,
        );
        let Some((pos0, context)) = sparse_pos0 else {
            return false;
        };
        let end = pos0 + n;
        if end / kp <= n_top {
            return false;
        }
        let score = score.expect("a score buffer");
        let pool_cap = q.pools(context).max(1);
        args.score = score.ptr;
        args.score_stride = pool_cap as i32;
        self.matmul(&ix.q, &hx, qs.iq.ptr);
        self.d.launch(
            self.k.q4.qsa_query,
            [q.idx_heads as u32, n as u32, 1],
            [32, 1, 1],
            0,
            &args,
        );
        let qd = q.idx_heads * d;
        args.params = 0;
        for c0 in (0..n).step_by(QSA_ROWS) {
            let cn = QSA_ROWS.min(n - c0);
            args.pos0 = (pos0 + c0) as i32;
            args.n = cn as i32;
            args.iq = qs.iq.f32_at(c0 * qd);
            args.sel = qs.sel.at(4 * c0 * stride);
            args.count = qs.count.at(4 * c0);
            let visible = (pos0 + c0 + cn) / kp;
            self.d.launch(
                self.k.q4.qsa_score,
                [visible.div_ceil(8) as u32, cn as u32, 1],
                [256, 1, 1],
                0,
                &args,
            );
            self.d.launch(
                self.k.q4.qsa_select,
                [cn as u32, 1, 1],
                [256, 1, 1],
                0,
                &args,
            );
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_q4_layer(
        &self,
        s: &Scratch,
        qs: &Q4Scratch,
        layer: &Q4GpuLayer,
        res: DevPtr,
        ls: &LayerState,
        qslot: &Q4Slot,
        score: Option<&Buf>,
        n: usize,
        params: DevPtr,
        slots: usize,
        save: bool,
        sparse_pos0: Option<(usize, usize)>,
    ) {
        let c = self.cfg();
        let (emb, hd) = (c.n_embd, c.head_dim);
        self.encode_hc_mix(s, qs, &layer.attn_hc, res, n, s.h.ptr);
        let sparse = layer
            .indexer
            .as_ref()
            .is_some_and(|ix| self.encode_qsa(s, qs, ix, qslot, score, n, params, sparse_pos0));
        let hx = Act::new(s.h.ptr, n, emb, &s.q8[0]);
        match (&layer.mixer, ls) {
            (GpuMixer::Attention { .. }, LayerState::Attention { k: kc, v: vc, .. }) if sparse => {
                let GpuMixer::Attention {
                    wq,
                    wk,
                    wv,
                    wo,
                    q_norm,
                    k_norm,
                    sinks,
                    rope,
                    window,
                } = &layer.mixer
                else {
                    unreachable!()
                };
                self.matmuls(&[(wq, s.a1.ptr), (wk, s.k.ptr), (wv, s.v.ptr)], &hx);
                let args = AttnArgs {
                    qg: s.a1.ptr,
                    k: s.k.ptr,
                    v: s.v.ptr,
                    q_norm: q_norm.ptr,
                    k_norm: k_norm.ptr,
                    inv_freq: self.inv_freq.ptr,
                    q: s.q.ptr,
                    k_cache: kc.ptr,
                    v_cache: vc.ptr,
                    o: s.o.ptr,
                    sinks: sinks.as_ref().map_or(q_norm.ptr, |b| b.ptr),
                    params,
                    n_head: c.n_head as i32,
                    n_kv: c.n_head_kv as i32,
                    hd: hd as i32,
                    n_rot: if *rope { c.n_rot as i32 } else { 0 },
                    n: n as i32,
                    gated: c.attn_gate as i32,
                    window: window.map_or(0, |w| w as i32),
                    mask: -1,
                    has_sinks: sinks.is_some() as i32,
                    eps: c.eps,
                    scale: 1.0 / (hd as f32).sqrt(),
                };
                self.d.launch(
                    self.k.attn_prep,
                    [(c.n_head + c.n_head_kv) as u32, n as u32, 1],
                    [32, 1, 1],
                    0,
                    &args,
                );
                let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
                let sargs = SelAttnArgs {
                    qg: s.a1.ptr,
                    q: s.q.ptr,
                    k_cache: kc.ptr,
                    v_cache: vc.ptr,
                    sel: qs.sel.ptr,
                    count: qs.count.ptr,
                    o: s.o.ptr,
                    n_head: c.n_head as i32,
                    n_kv: c.n_head_kv as i32,
                    hd: hd as i32,
                    sel_stride: sel_stride(q) as i32,
                    scale: 1.0 / (hd as f32).sqrt(),
                    pad: 0,
                };
                self.d.launch(
                    self.k.q4.attn_sel,
                    [c.n_head as u32, n as u32, 1],
                    [(32 * ATTN_WARPS) as u32, 1, 1],
                    (ATTN_WARPS * hd * 4) as u32,
                    &sargs,
                );
                let o = Act::new(s.o.ptr, n, wo.cols, &s.q8[1]);
                self.matmul(wo, &o, s.y.ptr);
            }
            _ => {
                self.encode_mixer(s, &layer.mixer, ls, &hx, n, params, slots, save);
            }
        }
        self.encode_hc_combine(qs, res, s.y.ptr, n);

        self.encode_hc_mix(s, qs, &layer.ffn_hc, res, n, s.h.ptr);
        let hx = Act::new(s.h.ptr, n, emb, &s.q8[0]);
        match &layer.ffn {
            GpuFfn::Dense { gate, up, down } => {
                self.dense_ffn(s, gate, up, down, &hx, s.y.ptr);
            }
            GpuFfn::Moe(m) => {
                self.moe_into(s, m, &hx, s.y.ptr, true);
            }
        }
        self.encode_hc_combine(qs, res, s.y.ptr, n);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_q4_mtp_input(
        &self,
        gm: &GpuQ4Mtp,
        ms: &MtpScratch,
        embs: DevPtr,
        rows: usize,
        prev: Option<DevPtr>,
        rest: DevPtr,
    ) {
        let c = self.cfg();
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let args = Q4MtpInputArgs {
            embs,
            enorm: gm.enorm.ptr,
            prev: prev.unwrap_or(rest),
            rest,
            hnorm: gm.hnorm.ptr,
            out: ms.input.ptr,
            e: c.n_embd as i32,
            hc: q.hc as i32,
            has_prev: prev.is_some() as i32,
            eps: c.eps,
        };
        self.d.launch(
            self.k.q4.q4_mtp_input,
            [rows as u32, 1, 1],
            [256, 1, 1],
            0,
            &args,
        );
    }

    /// Encode a `qwen4exp` pass (trunk + output head + optional MTP enter)
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_q4_pass(
        &self,
        g4: &GpuQ4,
        s: &Scratch,
        layers: &[LayerState],
        q4s: &Q4Seq,
        mtp: Option<&MtpState>,
        n: usize,
        rows: usize,
        params: DevPtr,
        mtp_params: DevPtr,
        slots: usize,
        save: bool,
        mtp_mode: usize, // 0 none, 1 prev + n-1, 2 n-1 (no prev)
        sparse_pos0: Option<(usize, usize)>,
        mtp_sparse_pos0: Option<(usize, usize)>,
    ) {
        let c = self.cfg();
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let qs = s.q4.as_ref().expect("qwen4exp scratch");
        let (e, hcd) = (c.n_embd, q.hc_dim(c.n_embd));
        let res = qs.res.ptr;

        for (i, (layer, ls)) in g4.layers.iter().zip(layers).enumerate() {
            let qslot = &q4s.layers[i];
            if let Some(p) = &layer.ple {
                self.encode_ple(s, qs, p, qslot, n, params, slots, save);
            }
            self.encode_q4_layer(
                s,
                qs,
                layer,
                res,
                ls,
                qslot,
                q4s.score.as_ref(),
                n,
                params,
                slots,
                save,
                sparse_pos0,
            );
        }
        if rows > 0 {
            let from = qs.res.f32_at((n - rows) * hcd);
            self.encode_hc_mix(s, qs, &g4.head, from, rows, s.feat.ptr);
            let feat = Act::new(s.feat.ptr, rows, e, &s.q8[1]);
            self.matmul(&self.output, &feat, s.logits.ptr);
        }
        if let (Some(gm), Some(m), Some(ms), Some(mtp_res)) =
            (&g4.mtp, mtp, &s.mtp, &qs.mtp_res)
        {
            if mtp_mode != 0 {
                let (m_rows, prev) = match mtp_mode {
                    1 => (n, Some(m.last.ptr)),
                    2 => (n - 1, None),
                    _ => unreachable!(),
                };
                self.encode_q4_mtp_input(gm, ms, ms.emb.ptr, m_rows, prev, res);
                let inp = Act::new(ms.input.ptr, m_rows * q.hc, 2 * e, &s.q8[1]);
                self.matmul(&gm.eh_proj, &inp, mtp_res.ptr);
                let qslot = q4s.mtp_qsa.as_ref().unwrap_or(&Q4Slot::Plain);
                self.encode_q4_layer(
                    s,
                    qs,
                    &gm.layer,
                    mtp_res.ptr,
                    &m.kv,
                    qslot,
                    q4s.score.as_ref(),
                    m_rows,
                    mtp_params,
                    slots,
                    false,
                    mtp_sparse_pos0,
                );
            }
            // keep the last token's (and verify's) trunk streams in `m.last`/`m.verified`
            self.d
                .copy_dtod(m.last.ptr, qs.res.f32_at((n - 1) * hcd), 4 * hcd);
            if save {
                self.d.copy_dtod(m.verified.ptr, qs.res.ptr, 4 * n * hcd);
            }
        }
    }
}

impl CudaSession<'_> {
    pub(super) fn q4_pass(&mut self, tokens: &[TokenId], pass: Pass) -> Vec<Vec<f32>> {
        let e = self.e;
        let g4 = e.q4.as_ref().expect("a qwen4exp engine");
        let m4 = e.model.qwen4exp.as_ref().expect("a qwen4exp model");
        let c = e.cfg();
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let (emb, hcd) = (c.n_embd, q.hc_dim(c.n_embd));
        let n = tokens.len();
        assert!(n > 0, "a pass of no tokens");
        assert!(
            self.n_past + n <= self.context,
            "context overflow ({} + {n} > {})",
            self.n_past,
            self.context
        );
        assert!(
            pass != Pass::Verify || n <= self.slots,
            "verify of {n} tokens, {} at most",
            self.slots
        );
        assert!(
            n <= self.s.batch,
            "a pass of {n} tokens, {} at most",
            self.s.batch
        );
        e.d.bind();

        self.observe_draft_head(tokens, pass);

        let rows = match pass {
            Pass::Prefill => 0,
            Pass::Forward => 1,
            Pass::Verify => n,
        };
        assert!(rows <= self.s.logit_rows);
        let save = pass == Pass::Verify;
        let pos0 = self.n_past;

        let mtp_rows = self
            .mtp
            .as_ref()
            .map(|m| (m.rows, pos0 + n - 1))
            .filter(|(first, end)| first < end);
        let (mtp_mode, mtp_first) = match mtp_rows {
            None => (0usize, pos0),
            Some((first, _)) if first < pos0 => (1usize, first),
            Some((first, _)) => (2usize, first),
        };

        let params = PassParams {
            pos0: pos0 as i32,
            slot: self.slot as i32,
            pad: [0; 2],
        };
        let mtp_params = PassParams {
            pos0: mtp_first as i32,
            slot: 0,
            pad: [0; 2],
        };
        let as_bytes = |p: &PassParams| unsafe {
            core::slice::from_raw_parts((p as *const PassParams).cast::<u8>(), size_of::<PassParams>())
        };
        let params_bytes = as_bytes(&params);
        let mtp_params_bytes = as_bytes(&mtp_params);

        let q4s = self.q4.as_mut().expect("a qwen4exp session");
        q4s.tokens.truncate(pos0);
        q4s.tokens.extend_from_slice(tokens);

        let n_top = if q.kpool > 0 { q.top_k / q.kpool } else { usize::MAX };
        let trunk_sparse = q.kpool > 0 && (pos0 + n) / q.kpool > n_top;
        let mtp_sparse = q.mtp_qsa
            && q.kpool > 0
            && mtp_rows.is_some_and(|(_, end)| end / q.kpool > n_top);
        let sparse = trunk_sparse || mtp_sparse;

        let embed = |res_dst: &mut [f32], mtp_dst: Option<&mut [f32]>| {
            for (t, &tok) in tokens.iter().enumerate() {
                let row = &mut res_dst[t * hcd..(t + 1) * hcd];
                let (first, rest) = row.split_at_mut(emb);
                e.model.tok_embd.dequantize_row(tok as usize, first);
                for st in rest.chunks_exact_mut(emb) {
                    st.copy_from_slice(first);
                }
            }
            if let (Some(dst), Some((first, _))) = (mtp_dst, mtp_rows) {
                let start = first + 1 - pos0;
                for (k, t) in (start..n).enumerate() {
                    dst[k * emb..(k + 1) * emb]
                        .copy_from_slice(&res_dst[t * hcd..t * hcd + emb]);
                }
            }
        };
        let ple_fill = |dst: &mut [f32], seq_tokens: &[TokenId]| {
            if let (Some(p), Some(table)) = (&q.ple, &m4.table) {
                let idxs = ngram_rows(p, seq_tokens, pos0, n);
                for (rw, out) in idxs.iter().zip(dst.chunks_exact_mut(p.head_dim)) {
                    table.dequantize_row(*rw as usize, out);
                }
            }
        };

        let _stage = e
            .stage
            .as_ref()
            .map(|st| st.lock.lock().unwrap_or_else(|p| p.into_inner()));
        let forget = || {
            if let Some(st) = &e.stage {
                st.holds.store(0, Ordering::Relaxed);
            }
        };

        let logits = if self.use_graphs && n <= GRAPH_TOKENS && !sparse {
            forget();
            let key = (n, rows, save, mtp_mode);
            let q4s = self.q4.as_mut().expect("a qwen4exp session");
            let res_buf = &mut driver::f32_slice_mut(q4s.pinned_res.bytes_mut())[..n * hcd];
            let mtp_buf = if mtp_mode != 0 {
                let m_rows = if mtp_mode == 1 { n } else { n - 1 };
                Some(&mut driver::f32_slice_mut(self.pinned_mtp_emb.bytes_mut())[..m_rows * emb])
            } else {
                None
            };
            embed(res_buf, mtp_buf);
            if let Some(ple) = &mut q4s.pinned_ple {
                ple_fill(
                    &mut driver::f32_slice_mut(ple.bytes_mut())[..n * emb],
                    &q4s.tokens,
                );
            }
            self.pinned_params.bytes_mut()[..params_bytes.len()].copy_from_slice(params_bytes);
            self.pinned_mtp_params.bytes_mut()[..mtp_params_bytes.len()]
                .copy_from_slice(mtp_params_bytes);

            let i = match self.graphs.iter().position(|(k, _)| *k == key) {
                Some(i) => i,
                None => {
                    let q4s = self.q4.as_ref().expect("a qwen4exp session");
                    let qs = self.s.q4.as_ref().expect("qwen4exp scratch");
                    let (s, slots) = (&self.s, self.slots);
                    let (pp, pmp, pl) = (
                        &self.pinned_params,
                        &self.pinned_mtp_params,
                        &self.pinned_logits,
                    );
                    let p_ptr = self.params.ptr;
                    let mp_ptr = self.mtp_params.ptr;
                    let g = self
                        .stream
                        .capture(|| {
                            q4s.pinned_res.upload(0, 4 * n * hcd, qs.res.ptr);
                            if let Some(ple) = &q4s.pinned_ple {
                                ple.upload(0, 4 * n * emb, qs.emb.ptr);
                            }
                            if let (Some(ms), Some(_)) = (&s.mtp, mtp_rows) {
                                let m_rows = if mtp_mode == 1 { n } else { n - 1 };
                                self.pinned_mtp_emb
                                    .upload(0, 4 * m_rows * emb, ms.emb.ptr);
                            }
                            pp.upload(0, size_of::<PassParams>(), p_ptr);
                            pmp.upload(0, size_of::<PassParams>(), mp_ptr);
                            e.encode_q4_pass(
                                g4,
                                s,
                                &self.layers,
                                q4s,
                                self.mtp.as_ref(),
                                n,
                                rows,
                                p_ptr,
                                mp_ptr,
                                slots,
                                save,
                                mtp_mode,
                                None,
                                None,
                            );
                            if rows > 0 {
                                pl.download(0, 4 * rows * c.n_vocab, s.logits.ptr);
                            }
                        })
                        .unwrap_or_else(|err| panic!("{err}"));
                    self.graphs.push((key, g));
                    self.graphs.len() - 1
                }
            };
            forget();
            self.stream.launch_and_wait(&self.graphs[i].1);
            if rows > 0 {
                let all = &driver::f32_slice(self.pinned_logits.bytes())[..rows * c.n_vocab];
                all.chunks_exact(c.n_vocab).map(<[f32]>::to_vec).collect()
            } else {
                Vec::new()
            }
        } else {
            let qs = self.s.q4.as_ref().expect("qwen4exp scratch");
            let mut res_host = vec![0f32; n * hcd];
            let mut mtp_host = if mtp_mode != 0 {
                let m_rows = if mtp_mode == 1 { n } else { n - 1 };
                Some(vec![0f32; m_rows * emb])
            } else {
                None
            };
            embed(&mut res_host, mtp_host.as_deref_mut());
            qs.res.write(0, f32_bytes(&res_host));
            if let (Some(ms), Some(mh)) = (&self.s.mtp, &mtp_host) {
                ms.emb.write(0, f32_bytes(mh));
            }
            if q.ple.is_some() {
                let mut ple_host = vec![0f32; n * emb];
                ple_fill(&mut ple_host, &self.q4.as_ref().unwrap().tokens);
                qs.emb.write(0, f32_bytes(&ple_host));
            }
            self.params.write(0, params_bytes);
            self.mtp_params.write(0, mtp_params_bytes);
            let p_ptr = self.params.ptr;
            let mp_ptr = self.mtp_params.ptr;
            let q4s = self.q4.as_ref().expect("a qwen4exp session");
            let ctx = self.context;
            self.stream.run(|| {
                e.encode_q4_pass(
                    g4,
                    &self.s,
                    &self.layers,
                    q4s,
                    self.mtp.as_ref(),
                    n,
                    rows,
                    p_ptr,
                    mp_ptr,
                    self.slots,
                    save,
                    mtp_mode,
                    trunk_sparse.then_some((pos0, ctx)),
                    mtp_sparse.then_some((mtp_first, ctx)),
                );
            });
            e.d.sync();
            if rows > 0 {
                let all = self.s.logits.read_f32(0, rows * c.n_vocab);
                all.chunks_exact(c.n_vocab).map(<[f32]>::to_vec).collect()
            } else {
                Vec::new()
            }
        };

        if let Some(m) = &mut self.mtp
            && let Some((_, end)) = mtp_rows
        {
            m.rows = end;
        }
        if pass == Pass::Verify {
            self.verify_from = Some(pos0);
        }
        self.n_past += n;
        logits
    }

    pub(super) fn q4_draft(
        &mut self,
        next: TokenId,
        n: usize,
        pick: &mut dyn FnMut(&DraftLogits<'_>) -> TokenId,
    ) -> Vec<TokenId> {
        let e = self.e;
        let Some(g4) = &e.q4 else {
            return Vec::new();
        };
        let (Some(gm), Some(m), Some(ms), Some(qs), Some(q4s)) = (
            &g4.mtp,
            &self.mtp,
            &self.s.mtp,
            &self.s.q4,
            &self.q4,
        ) else {
            return Vec::new();
        };
        e.d.bind();
        let c = e.cfg();
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let emb = c.n_embd;
        assert_eq!(
            m.rows + 1,
            self.n_past,
            "draft must follow a forward pass or keep"
        );
        let base = m.rows;
        let max_d = self.slots.saturating_sub(1);
        let count = n.min(max_d).min(self.context - base);
        let mut drafts = Vec::with_capacity(count);
        let mut tok = next;
        let mut emb_row = vec![0f32; emb];
        let n_top = if q.kpool > 0 { q.top_k / q.kpool } else { usize::MAX };
        let qslot = q4s.mtp_qsa.as_ref().unwrap_or(&Q4Slot::Plain);

        let _stage = e
            .stage
            .as_ref()
            .map(|st| st.lock.lock().unwrap_or_else(|p| p.into_inner()));
        for i in 0..count {
            e.model.tok_embd.dequantize_row(tok as usize, &mut emb_row);
            ms.emb.write(0, f32_bytes(&emb_row));
            let pos = base + i;
            let p = PassParams {
                pos0: pos as i32,
                slot: 0,
                pad: [0; 2],
            };
            let p_bytes = unsafe {
                core::slice::from_raw_parts(
                    (&p as *const PassParams).cast::<u8>(),
                    size_of::<PassParams>(),
                )
            };
            self.mtp_params.write(0, p_bytes);
            let mp_ptr = self.mtp_params.ptr;
            let sparse = (q.mtp_qsa && q.kpool > 0 && (pos + 1) / q.kpool > n_top)
                .then_some((pos, self.context));
            let hidden = if i == 0 { m.last.ptr } else { m.chain.ptr };
            let head_weight = match &m.head {
                Some((vocab, buf)) if !vocab.full() => Some(GpuWeight {
                    rows: vocab.len(),
                    buf: buf.clone(),
                    ..e.output.clone()
                }),
                _ => None,
            };
            let out_rows = head_weight.as_ref().map_or(c.n_vocab, |w| w.rows);
            self.stream.run(|| {
                e.encode_q4_mtp_input(gm, ms, ms.emb.ptr, 1, None, hidden);
                let inp = Act::new(ms.input.ptr, q.hc, 2 * emb, &self.s.q8[1]);
                e.matmul(&gm.eh_proj, &inp, m.chain.ptr);
                e.encode_q4_layer(
                    &self.s,
                    qs,
                    &gm.layer,
                    m.chain.ptr,
                    &m.kv,
                    qslot,
                    q4s.score.as_ref(),
                    1,
                    mp_ptr,
                    self.slots,
                    false,
                    sparse,
                );
                e.encode_hc_mix(&self.s, qs, &gm.head, m.chain.ptr, 1, self.s.h.ptr);
                let h = Act::new(self.s.h.ptr, 1, emb, &self.s.q8[1]);
                e.matmul(
                    head_weight.as_ref().unwrap_or(&e.output),
                    &h,
                    self.s.logits.ptr,
                );
            });
            e.d.sync();
            let logits = self.s.logits.read_f32(0, out_rows);
            tok = match &m.head {
                Some((vocab, _)) if !vocab.full() => pick(&DraftLogits {
                    logits: &logits,
                    tokens: Some(vocab.tokens(0..vocab.len())),
                }),
                _ => pick(&DraftLogits {
                    logits: &logits,
                    tokens: None,
                }),
            };
            drafts.push(tok);
        }
        if let Some(m) = &mut self.mtp {
            m.rows = base + 1;
        }
        drafts
    }
}
