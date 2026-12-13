//! The Metal path of `qwen4exp` (Qwen3.8 Flash Next), the GPU version of
//! [`crate::model::qwen4exp`], whose math the kernels of `qwen4exp.metal`
//! follow.
//!
//! The residual is `hc` streams a token, `Q4Scratch::res`; a mixer gives
//! each block its input in `s.h`, the token mixers and feed-forwards are
//! those of the other models (their output in `s.y`, or the mixture of
//! experts' accumulated in `s.x`), and `hc_combine` adds the output to the
//! streams.
//!
//! The n-gram embeddings' rows are gathered on the CPU, like the token
//! embeddings, from the sequence's tokens (`Q4Seq::tokens`); their conv
//! history has the delta nets' slots. A sparse attention layer keeps its
//! indexer's raw keys and pooled keys per sequence; a pass pools the blocks
//! it completes and, when a token sees more blocks than it attends to,
//! scores them (`QSA_ROWS` tokens at a time) and lists its positions for
//! `attn_sel`.

use super::*;
use crate::control::{ControlMode, ControlVector};

/// A control vector's directions on the device, per layer, with their scale
pub(super) struct GpuCvec {
    layers: Vec<Option<(Buffer, f32)>>,
    mode: i32,
}

impl GpuCvec {
    pub(super) fn new(device: &Device, cv: &ControlVector, n_layer: usize) -> Result<Self, Error> {
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            layers.push(match cv.layer(i) {
                Some((d, s)) => Some((upload(device, d)?, s)),
                None => None,
            });
        }
        Ok(GpuCvec {
            layers,
            mode: match cv.mode {
                ControlMode::Add => 0,
                ControlMode::Project => 1,
            },
        })
    }
}
use crate::model::qwen4exp::{Hc, Qwen4Exp, Qwen4ExpConfig, ngram_rows};

/// Tokens whose sparse attention blocks are scored at once
const QSA_ROWS: usize = 64;
/// Most rows of the n-gram conv's history the kernel holds
const MAX_HIST: usize = 16;

#[repr(C)]
struct HcArgs {
    e: i32,
    hc: i32,
    rows: i32,
    eps: f32,
    inv: f32,
}

#[repr(C)]
struct HcFuseArgs {
    e: i32,
    hc: i32,
    rank: i32,
    n_inject: i32,
    eps: f32,
    inv: f32,
}

/// Passes of at most this many tokens mix the streams with the fused
/// kernels (`hc_down`, `hc_up_mix`): two dispatches, against the five of the
/// norm, the matmuls, silu and the mix
const HC_FUSE_ROWS: usize = 4;
/// Simdgroups of their threadgroups, and the columns of `up` a simdgroup takes
/// (`HC_NSG`, `HC_NJ` in the kernels)
const HC_NSG: usize = 4;
const HC_NJ: usize = 2;

#[repr(C)]
struct CvecArgs {
    e: i32,
    mode: i32,
    scale: f32,
}

#[repr(C)]
struct PleArgs {
    e: i32,
    hc: i32,
    eps: f32,
    inv_sqrt: f32,
}

#[repr(C)]
struct PleConvArgs {
    channels: i32,
    n: i32,
    taps: i32,
    dil: i32,
    hist: i32,
    slot: i32,
    slots: i32,
    save: i32,
}

#[repr(C)]
struct QsaArgs {
    d: i32,
    heads: i32,
    kpool: i32,
    n_rot: i32,
    pos0: i32,
    n: i32,
    pool0: i32,
    pools: i32,
    n_top: i32,
    eps: f32,
    scale: f32,
    score_stride: i32,
    sel_stride: i32,
}

#[repr(C)]
struct Q4MtpInputArgs {
    e: i32,
    hc: i32,
    has_prev: i32,
    eps: f32,
}

/// Whether the kernels take the geometry of the model
pub(super) fn check(c: &Config, q: &Qwen4ExpConfig) -> Result<(), Error> {
    if q.idx_dim > 256 || !q.idx_dim.is_multiple_of(32) || c.n_rot > q.idx_dim {
        return Err(backend(
            "metal: qwen4exp indexer keys of more than 256 floats",
        ));
    }
    if !c.attn_gate || c.head_dim > 512 {
        return Err(backend("metal: qwen4exp attention without gate"));
    }
    if q.ple
        .as_ref()
        .is_some_and(|p| p.hist() > MAX_HIST || p.hist() == 0)
    {
        return Err(backend(
            "metal: qwen4exp n-gram conv history of more than 16 rows",
        ));
    }
    Ok(())
}

/// Ints a token's row of attended positions takes
fn sel_stride(q: &Qwen4ExpConfig) -> usize {
    (q.top_k / q.kpool.max(1) + 1) * q.kpool.max(1)
}

pub(super) struct GpuHc {
    norm: Buffer,
    down: GpuWeight,
    up: GpuWeight,
    inject: Option<GpuWeight>,
    /// whether the fused kernels take it: bf16 weights of their shapes
    fused: bool,
}

fn weight_b(w: &GpuWeight) -> B<'_> {
    B(&w.buf, w.offset)
}

impl GpuHc {
    fn new(device: &Device, h: &Hc<'_>, e: usize, hc: usize) -> Result<Self, Error> {
        let (down, up) = (wrap(device, &h.down)?, wrap(device, &h.up)?);
        let inject = match &h.inject {
            Some(w) => Some(wrap(device, w)?),
            None => None,
        };
        let (k, rank) = (hc * e, down.rows);
        let bf16 = |w: &GpuWeight, rows: usize, cols: usize| {
            w.ty == GgmlType::BF16 && w.rows == rows && w.cols == cols
        };
        let fused = e.is_multiple_of(4)
            && hc <= 8
            && rank.is_multiple_of(2)
            && rank <= 1024
            && bf16(&down, rank, k)
            && bf16(&up, k, rank)
            && inject.as_ref().is_none_or(|w| bf16(w, hc, k));
        Ok(GpuHc {
            norm: upload(device, &h.norm)?,
            down,
            up,
            inject,
            fused,
        })
    }
}

struct GpuIndexer {
    q: GpuWeight,
    k: GpuWeight,
    q_norm: Buffer,
    k_norm: Buffer,
}

struct GpuPle {
    key: GpuWeight,
    value: GpuWeight,
    norm_key: Buffer,
    norm_query: Buffer,
    norm_conv: Buffer,
    conv: Buffer,
}

struct Q4GpuLayer {
    attn_hc: GpuHc,
    ffn_hc: GpuHc,
    mixer: GpuMixer,
    ffn: GpuFfn,
    indexer: Option<GpuIndexer>,
    ple: Option<GpuPle>,
}

impl Q4GpuLayer {
    fn new(
        device: &Device,
        l: &crate::model::qwen4exp::Q4Layer<'_>,
        e: usize,
        hc: usize,
    ) -> Result<Self, Error> {
        Ok(Q4GpuLayer {
            attn_hc: GpuHc::new(device, &l.attn_hc, e, hc)?,
            ffn_hc: GpuHc::new(device, &l.ffn_hc, e, hc)?,
            mixer: gpu_mixer(device, &l.mixer)?,
            ffn: gpu_ffn(device, &l.ffn)?,
            indexer: match &l.indexer {
                Some(ix) => Some(GpuIndexer {
                    q: wrap(device, &ix.q)?,
                    k: wrap(device, &ix.k)?,
                    q_norm: upload(device, &ix.q_norm)?,
                    k_norm: upload(device, &ix.k_norm)?,
                }),
                None => None,
            },
            ple: match &l.ple {
                Some(p) => Some(GpuPle {
                    key: wrap(device, &p.key)?,
                    value: wrap(device, &p.value)?,
                    norm_key: upload(device, &p.norm_key)?,
                    norm_query: upload(device, &p.norm_query)?,
                    norm_conv: upload(device, &p.norm_conv)?,
                    conv: upload(device, &p.conv)?,
                }),
                None => None,
            },
        })
    }
}

pub(super) struct GpuQ4Mtp {
    enorm: Buffer,
    hnorm: Buffer,
    eh_proj: GpuWeight,
    layer: Q4GpuLayer,
    head: GpuHc,
}

pub(super) struct GpuQ4 {
    layers: Vec<Q4GpuLayer>,
    head: GpuHc,
    pub(super) mtp: Option<GpuQ4Mtp>,
}

impl GpuQ4 {
    pub(super) fn new(device: &Device, c: &Config, m: &Qwen4Exp<'_>) -> Result<Self, Error> {
        let (e, hc) = (c.n_embd, c.qwen4exp.as_ref().map_or(1, |q| q.hc));
        let mut layers = Vec::with_capacity(m.layers.len());
        for l in &m.layers {
            layers.push(Q4GpuLayer::new(device, l, e, hc)?);
        }
        let mtp = match &m.mtp {
            Some(mt) => Some(GpuQ4Mtp {
                enorm: upload(device, &mt.enorm)?,
                hnorm: upload(device, &mt.hnorm)?,
                eh_proj: wrap(device, &mt.eh_proj)?,
                layer: Q4GpuLayer::new(device, &mt.layer, e, hc)?,
                head: GpuHc::new(device, &mt.head_hc, e, hc)?,
            }),
            None => None,
        };
        Ok(GpuQ4 {
            layers,
            head: GpuHc::new(device, &m.head_hc, e, hc)?,
            mtp,
        })
    }
}

/// The activations of a pass of `qwen4exp` beyond the other models'
pub(super) struct Q4Scratch {
    /// the streams, `[b][hc][e]`
    res: Buffer,
    /// the normed streams, the mixer gate, its bottleneck, the write logits
    xn: Buffer,
    gate: Buffer,
    lo: Buffer,
    inject: Buffer,
    /// the n-gram embeddings: the gathered rows, key, value, gated value
    /// and its norm
    emb: Buffer,
    key: Buffer,
    value: Buffer,
    gated: Buffer,
    normed: Buffer,
    /// the indexer queries, the attended positions and their count
    iq: Buffer,
    sel: Buffer,
    count: Buffer,
    /// the MTP layer's residual streams `[b][hc][e]`, keeping `res` intact
    mtp_res: Option<Buffer>,
}

/// Bytes of the buffers of [`Q4Scratch`], in the order of its fields, for
/// passes of `b` tokens; none for another model
pub(super) fn scratch_bytes(c: &Config, b: usize, mtp: bool) -> Vec<usize> {
    let Some(q) = &c.qwen4exp else {
        return Vec::new();
    };
    let (e, hcd) = (c.n_embd, q.hc_dim(c.n_embd));
    let ple = q.ple.is_some() as usize;
    let mut v = vec![
        4 * b * hcd,
        4 * b * hcd,
        4 * b * hcd,
        4 * b * q.hc_rank,
        4 * b * q.hc,
        4 * b * e * ple,
        4 * b * hcd * ple,
        4 * b * e * ple,
        4 * b * hcd * ple,
        4 * b * hcd * ple,
        4 * b * q.idx_heads * q.idx_dim,
        4 * b * sel_stride(q),
        4 * b,
    ];
    if mtp {
        v.push(4 * b * hcd);
    }
    v
}

impl Q4Scratch {
    pub(super) fn new(
        e: &MetalEngine<'_>,
        a: &mut Alloc<'_>,
        b: usize,
        mtp: bool,
    ) -> Result<Option<Self>, Error> {
        if e.q4.is_none() {
            return Ok(None);
        }
        let bytes = scratch_bytes(e.cfg(), b, mtp);
        let [
            res,
            xn,
            gate,
            lo,
            inject,
            emb,
            key,
            value,
            gated,
            normed,
            iq,
            sel,
            count,
        ] = bytes[..13]
        else {
            unreachable!("the buffers of Q4Scratch")
        };
        Ok(Some(Q4Scratch {
            res: a.zeroed(res)?,
            xn: a.zeroed(xn)?,
            gate: a.zeroed(gate)?,
            lo: a.zeroed(lo)?,
            inject: a.zeroed(inject)?,
            emb: a.zeroed(emb)?,
            key: a.zeroed(key)?,
            value: a.zeroed(value)?,
            gated: a.zeroed(gated)?,
            normed: a.zeroed(normed)?,
            iq: a.zeroed(iq)?,
            sel: a.zeroed(sel)?,
            count: a.zeroed(count)?,
            mtp_res: if mtp { Some(a.zeroed(bytes[13])?) } else { None },
        }))
    }
}

/// A layer's state of `qwen4exp` beyond the other models'
pub(super) enum Q4Slot {
    Plain,
    /// a sparse attention's raw indexer keys `[context][d]` and pooled keys
    /// `[context / kpool][d]`
    Qsa {
        idx: Buffer,
        pooled: Buffer,
    },
    /// the n-gram conv history, `[slots][hist][hc * e]`
    Ple {
        conv: Buffer,
    },
}

/// A sequence's state of `qwen4exp` beyond the other models'
pub(super) struct Q4Seq {
    /// the tokens of the sequence, for the n-grams
    tokens: Vec<TokenId>,
    layers: Vec<Q4Slot>,
    /// the MTP layer's sparse attention indexer caches, when drafting with QSA
    mtp_qsa: Option<Q4Slot>,
    /// the scores of `QSA_ROWS` tokens' blocks
    score: Option<Buffer>,
}

/// Bytes of a sequence's state of `qwen4exp` beyond the other models':
/// (kv: the indexer caches; recurrent: the n-gram conv; scratch: the
/// scores; kv per token)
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
    let kv = n_qsa * (pages(4 * context * q.idx_dim) + pages(4 * pools * q.idx_dim));
    let recurrent = q
        .ple
        .as_ref()
        .map_or(0, |p| pages(slots * 4 * p.hist() * q.hc_dim(c.n_embd)));
    let scratch = if n_qsa > 0 {
        pages(4 * QSA_ROWS.min(max_batch.max(1)) * pools.max(1))
    } else {
        0
    };
    let per_token = n_qsa * 4 * (q.idx_dim + q.idx_dim / q.kpool.max(1));
    (kv, recurrent, scratch, per_token)
}

impl Q4Seq {
    pub(super) fn new(
        e: &MetalEngine<'_>,
        a: &mut Alloc<'_>,
        context: usize,
        slots: usize,
        max_batch: usize,
        mtp: bool,
    ) -> Result<Self, Error> {
        let c = e.cfg();
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let mut layers = Vec::with_capacity(c.n_layer);
        for i in 0..c.n_layer {
            layers.push(match &q.ple {
                _ if q.qsa[i] => Q4Slot::Qsa {
                    idx: a.zeroed(4 * context * q.idx_dim)?,
                    pooled: a.zeroed(4 * q.pools(context) * q.idx_dim)?,
                },
                Some(p) if p.layer == i => Q4Slot::Ple {
                    conv: a.zeroed(slots * 4 * p.hist() * q.hc_dim(c.n_embd))?,
                },
                _ => Q4Slot::Plain,
            });
        }
        let mtp_qsa = if mtp && q.mtp_qsa {
            Some(Q4Slot::Qsa {
                idx: a.zeroed(4 * context * q.idx_dim)?,
                pooled: a.zeroed(4 * q.pools(context) * q.idx_dim)?,
            })
        } else {
            None
        };
        let has_qsa = q.qsa.contains(&true) || mtp_qsa.is_some();
        let score = match has_qsa {
            true => Some(a.zeroed(4 * QSA_ROWS.min(max_batch.max(1)) * q.pools(context).max(1))?),
            false => None,
        };
        let mut tokens = Vec::new();
        tokens
            .try_reserve_exact(context)
            .map_err(|_| Error::OutOfMemory { bytes: 4 * context })?;
        Ok(Q4Seq {
            tokens,
            layers,
            mtp_qsa,
            score,
        })
    }
}

/// See [`Seq::snapshot`]: the indexer caches of the tokens, the n-gram conv
/// history of the current slot, the tokens
pub(super) struct Q4Snapshot {
    layers: Vec<Option<(Vec<u8>, Vec<u8>)>>,
    mtp_qsa: Option<(Vec<u8>, Vec<u8>)>,
    tokens: Vec<TokenId>,
}

impl Q4Seq {
    pub(super) fn snapshot(
        &self,
        e: &MetalEngine<'_>,
        n_past: usize,
        slot: usize,
        mtp_rows: Option<usize>,
        bytes: &mut usize,
    ) -> Result<Q4Snapshot, Error> {
        let c = e.cfg();
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let mut copy = |buf: &Buffer, offset: usize, len: usize| {
            *bytes += len;
            copy_out(buf, offset, len)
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

    /// Whether `snap` is of this model's layers for `n_past` tokens
    pub(super) fn fits(
        &self,
        e: &MetalEngine<'_>,
        snap: &Q4Snapshot,
        n_past: usize,
        mtp_rows: Option<usize>,
    ) -> bool {
        let c = e.cfg();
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

    /// Copy `snap`, which fits; the conv history to slot 0
    pub(super) fn restore(&mut self, snap: &Q4Snapshot) {
        for (l, s) in self.layers.iter().zip(&snap.layers) {
            match (l, s) {
                (Q4Slot::Qsa { idx, pooled }, Some((si, sp))) => {
                    host_bytes(idx, 0, si.len()).copy_from_slice(si);
                    host_bytes(pooled, 0, sp.len()).copy_from_slice(sp);
                }
                (Q4Slot::Ple { conv }, Some((sc, _))) => {
                    host_bytes(conv, 0, sc.len()).copy_from_slice(sc);
                }
                _ => {}
            }
        }
        if let (Some(Q4Slot::Qsa { idx, pooled }), Some((si, sp))) = (&self.mtp_qsa, &snap.mtp_qsa)
        {
            host_bytes(idx, 0, si.len()).copy_from_slice(si);
            host_bytes(pooled, 0, sp.len()).copy_from_slice(sp);
        }
        self.tokens.clear();
        self.tokens.extend_from_slice(&snap.tokens);
    }
}

impl MetalEngine<'_> {
    /// The control vector after layer `layer` on `rows` rows of `n_embd`
    /// floats of `x`, if it steers it
    pub(super) fn encode_cvec(&self, enc: &Encoder, layer: usize, x: B<'_>, rows: usize) {
        let Some(cv) = &self.cvec else {
            return;
        };
        let Some((d, scale)) = &cv.layers[layer] else {
            return;
        };
        Self::args(
            enc,
            &CvecArgs {
                e: self.cfg().n_embd as i32,
                mode: cv.mode,
                scale: *scale,
            },
        );
        Self::bind(enc, &[x, B::at(d)]);
        self.dispatch(enc, Kernel::CvecApply, [rows, 1, 1], [256, 1, 1], 0);
    }

    fn hc_args(&self, rows: usize, e: usize) -> HcArgs {
        let q = self.cfg().qwen4exp.as_ref().expect("a qwen4exp config");
        HcArgs {
            e: e as i32,
            hc: q.hc as i32,
            rows: rows as i32,
            eps: self.cfg().eps,
            inv: 1.0 / q.hc as f32,
        }
    }

    /// The block input of the streams `res` of `rows` tokens into `out`,
    /// and the streams' write logits into `qs.inject`
    fn encode_hc_mix(
        &self,
        enc: &Encoder,
        qs: &Q4Scratch,
        h: &GpuHc,
        res: B<'_>,
        rows: usize,
        out: B<'_>,
    ) {
        let c = self.cfg();
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let (e, hcd) = (c.n_embd, q.hc_dim(c.n_embd));
        let (xn, lo, gate) = (B::at(&qs.xn), B::at(&qs.lo), B::at(&qs.gate));
        if rows <= HC_FUSE_ROWS && h.fused {
            // the streams' scales in `xn`
            let n_inject = h.inject.as_ref().map_or(0, |w| w.rows);
            Self::args(
                enc,
                &HcFuseArgs {
                    e: e as i32,
                    hc: q.hc as i32,
                    rank: q.hc_rank as i32,
                    n_inject: n_inject as i32,
                    eps: c.eps,
                    inv: 1.0 / q.hc as f32,
                },
            );
            let w = weight_b;
            let inject = h.inject.as_ref().map_or(w(&h.down), w);
            Self::bind(
                enc,
                &[
                    res,
                    B::at(&h.norm),
                    w(&h.down),
                    inject,
                    lo,
                    B::at(&qs.inject),
                    xn,
                ],
            );
            self.dispatch(
                enc,
                Kernel::HcDown,
                [q.hc_rank + n_inject, rows, 1],
                [32 * HC_NSG, 1, 1],
                0,
            );
            Self::bind(enc, &[res, B::at(&h.norm), w(&h.up), lo, xn, out]);
            self.dispatch(
                enc,
                Kernel::HcUpMix,
                [e.div_ceil(HC_NSG * HC_NJ), rows, 1],
                [32 * HC_NSG, 1, 1],
                0,
            );
            return;
        }
        Self::args(enc, &self.hc_args(rows, e));
        Self::bind(enc, &[res, B::at(&h.norm), xn]);
        self.dispatch(enc, Kernel::HcNorm, [rows * q.hc, 1, 1], [256, 1, 1], 0);
        self.concurrent(|| {
            self.matmul(enc, &h.down, xn, rows, lo);
            if let Some(inject) = &h.inject {
                self.matmul(enc, inject, xn, rows, B::at(&qs.inject));
            }
        });
        Self::args(enc, &self.hc_args(rows, q.hc_rank));
        Self::bind(enc, &[lo]);
        self.dispatch(
            enc,
            Kernel::HcSilu,
            [(rows * q.hc_rank).div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
        );
        self.matmul(enc, &h.up, lo, rows, gate);
        Self::args(enc, &self.hc_args(rows, e));
        Self::bind(enc, &[xn, gate, out]);
        self.dispatch(
            enc,
            Kernel::HcMix,
            [e.div_ceil(256), rows, 1],
            [256, 1, 1],
            0,
        );
        let _ = hcd;
    }

    /// Add a block's output `y` of `rows` tokens to the streams `res`
    fn encode_hc_combine(&self, enc: &Encoder, qs: &Q4Scratch, res: B<'_>, y: B<'_>, rows: usize) {
        let c = self.cfg();
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        Self::args(enc, &self.hc_args(rows, c.n_embd));
        Self::bind(enc, &[res, y, B::at(&qs.inject)]);
        let hcd = q.hc_dim(c.n_embd);
        self.dispatch(
            enc,
            Kernel::HcCombine,
            [hcd.div_ceil(256), rows, 1],
            [256, 1, 1],
            0,
        );
    }

    /// The n-gram embeddings added to the streams, from the rows in `qs.emb`
    fn encode_ple(
        &self,
        enc: &Encoder,
        qs: &Q4Scratch,
        p: &GpuPle,
        segs: &[(&Q4Slot, &Seg<'_>)],
        n: usize,
    ) {
        let c = self.cfg();
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let pc = q.ple.as_ref().expect("an n-gram config");
        let (e, hcd) = (c.n_embd, q.hc_dim(c.n_embd));
        let (key, value) = (B::at(&qs.key), B::at(&qs.value));
        self.concurrent(|| {
            self.matmul(enc, &p.key, B::at(&qs.emb), n, key);
            self.matmul(enc, &p.value, B::at(&qs.emb), n, value);
        });
        Self::args(
            enc,
            &PleArgs {
                e: e as i32,
                hc: q.hc as i32,
                eps: c.eps,
                inv_sqrt: 1.0 / (e as f32).sqrt(),
            },
        );
        Self::bind(
            enc,
            &[
                key,
                value,
                B::at(&qs.res),
                B::at(&p.norm_key),
                B::at(&p.norm_query),
                B::at(&p.norm_conv),
                B::at(&qs.gated),
                B::at(&qs.normed),
            ],
        );
        self.dispatch(enc, Kernel::PleGate, [n * q.hc, 1, 1], [256, 1, 1], 0);
        for (slot, g) in segs {
            let Q4Slot::Ple { conv } = slot else {
                unreachable!("the n-gram layer's state")
            };
            Self::args(
                enc,
                &PleConvArgs {
                    channels: hcd as i32,
                    n: g.n as i32,
                    taps: pc.conv_kernel as i32,
                    dil: pc.ngram as i32,
                    hist: pc.hist() as i32,
                    slot: g.slot as i32,
                    slots: g.slots as i32,
                    save: g.save as i32,
                },
            );
            let r = g.row0;
            Self::bind(
                enc,
                &[
                    B::at(&qs.normed).f32_off(r * hcd),
                    B::at(&qs.gated).f32_off(r * hcd),
                    B::at(&p.conv),
                    B::at(conv),
                    B::at(&qs.res).f32_off(r * hcd),
                ],
            );
            self.dispatch(
                enc,
                Kernel::PleConv,
                [hcd.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
            );
        }
    }

    /// The indexer of a sparse attention layer over its input `s.h`: the
    /// raw keys of the pass cached, the blocks it completes pooled, and, for
    /// the sequences whose last token sees more blocks than it attends to,
    /// the positions each token attends to
    fn encode_qsa<'s>(
        &self,
        enc: &Encoder,
        s: &Scratch,
        qs: &'s Q4Scratch,
        ix: &GpuIndexer,
        segs: &[(&Q4Slot, &Seg<'_>)],
        score: &[Option<&Buffer>],
    ) -> Vec<Option<SelBufs<'s>>> {
        let c = self.cfg();
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let (e, d, kp) = (c.n_embd, q.idx_dim, q.kpool);
        let n_top = q.top_k / kp;
        let stride = sel_stride(q);
        let qd = q.idx_heads * d;
        let mut out = Vec::with_capacity(segs.len());
        for ((slot, g), score) in segs.iter().zip(score) {
            let Q4Slot::Qsa { idx, pooled } = slot else {
                unreachable!("a sparse attention layer's state")
            };
            let (r, n, pos0) = (g.row0, g.n, g.pos0);
            let end = pos0 + n;
            let h = B::at(&s.h).f32_off(r * e);
            self.matmul(enc, &ix.k, h, n, B::at(idx).f32_off(pos0 * d));
            let pool0 = pos0 / kp;
            let pools = end / kp - pool0;
            let pool_cap = q.pools(g.context);
            let mut args = QsaArgs {
                d: d as i32,
                heads: q.idx_heads as i32,
                kpool: kp as i32,
                n_rot: c.n_rot as i32,
                pos0: pos0 as i32,
                n: n as i32,
                pool0: pool0 as i32,
                pools: pools as i32,
                n_top: n_top as i32,
                eps: c.eps,
                scale: 1.0 / (d as f32).sqrt(),
                score_stride: pool_cap.max(1) as i32,
                sel_stride: stride as i32,
            };
            if pools > 0 {
                Self::args(enc, &args);
                Self::bind(
                    enc,
                    &[
                        B::at(idx),
                        B::at(&ix.k_norm),
                        B::at(&self.inv_freq),
                        B::at(pooled),
                    ],
                );
                self.dispatch(enc, Kernel::QsaPool, [pools, 1, 1], [32, 1, 1], 0);
            }
            if end / kp <= n_top {
                out.push(None);
                continue;
            }
            let score = score.expect("a score buffer");
            let iq = B::at(&qs.iq).f32_off(r * qd);
            self.matmul(enc, &ix.q, h, n, iq);
            Self::args(enc, &args);
            Self::bind(enc, &[iq, B::at(&ix.q_norm), B::at(&self.inv_freq)]);
            self.dispatch(enc, Kernel::QsaQuery, [q.idx_heads, n, 1], [32, 1, 1], 0);
            let nsg = 8;
            for c0 in (0..n).step_by(QSA_ROWS) {
                let cn = QSA_ROWS.min(n - c0);
                args.pos0 = (pos0 + c0) as i32;
                args.n = cn as i32;
                let visible = (pos0 + c0 + cn) / kp;
                Self::args(enc, &args);
                Self::bind(enc, &[iq.f32_off(c0 * qd), B::at(pooled), B::at(score)]);
                self.dispatch(
                    enc,
                    Kernel::QsaScore,
                    [visible.div_ceil(nsg), cn, 1],
                    [32 * nsg, 1, 1],
                    0,
                );
                Self::args(enc, &args);
                Self::bind(
                    enc,
                    &[
                        B::at(score),
                        B(&qs.sel, 4 * (r + c0) * stride),
                        B(&qs.count, 4 * (r + c0)),
                    ],
                );
                self.dispatch(enc, Kernel::QsaSelect, [cn, 1, 1], [256, 1, 1], 0);
            }
            out.push(Some(SelBufs {
                sel: B(&qs.sel, 4 * r * stride),
                count: B(&qs.count, 4 * r),
                stride,
            }));
        }
        out
    }

    /// One `qwen4exp` layer over the `hc`-stream residual `res` of `n` tokens
    #[allow(clippy::too_many_arguments)]
    fn encode_q4_layer(
        &self,
        enc: &Encoder,
        s: &Scratch,
        qs: &Q4Scratch,
        layer: &Q4GpuLayer,
        res: B<'_>,
        segs: &[Seg<'_>],
        slots: &[(&Q4Slot, &Seg<'_>)],
        score: &[Option<&Buffer>],
        n: usize,
    ) {
        let e = self.cfg().n_embd;
        let (x, h, y) = (B::at(&s.x), B::at(&s.h), B::at(&s.y));
        self.encode_hc_mix(enc, qs, &layer.attn_hc, res, n, h);
        let sel = layer
            .indexer
            .as_ref()
            .map(|ix| self.encode_qsa(enc, s, qs, ix, slots, score));
        self.encode_mixer(enc, s, &layer.mixer, segs, n, sel.as_deref());
        self.encode_hc_combine(enc, qs, res, y, n);
        self.encode_hc_mix(enc, qs, &layer.ffn_hc, res, n, h);
        let out = match &layer.ffn {
            GpuFfn::Dense { gate, up, down } => {
                self.encode_dense_ffn(enc, s, gate, up, down, n, y);
                y
            }
            GpuFfn::Moe(m) => {
                Self::args(enc, &EltArgs { n: (n * e) as i32 });
                Self::bind(enc, &[x]);
                self.dispatch(
                    enc,
                    Kernel::FillZero,
                    [(n * e).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                );
                self.encode_moe(
                    enc,
                    s,
                    &m.router,
                    m.bias.as_ref(),
                    [&m.gate, &m.up, &m.down],
                    m.shared.as_ref(),
                    n,
                    x,
                );
                x
            }
        };
        self.encode_hc_combine(enc, qs, res, out, n);
    }

    /// Build the `qwen4exp` MTP input rows `[rows * hc][2 * e]` in `ms.input`
    #[allow(clippy::too_many_arguments)]
    fn encode_q4_mtp_input(
        &self,
        enc: &Encoder,
        gm: &GpuQ4Mtp,
        ms: &MtpScratch,
        embs: B<'_>,
        rows: usize,
        prev: Option<B<'_>>,
        rest: B<'_>,
    ) {
        let c = self.cfg();
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        Self::args(
            enc,
            &Q4MtpInputArgs {
                e: c.n_embd as i32,
                hc: q.hc as i32,
                has_prev: prev.is_some() as i32,
                eps: c.eps,
            },
        );
        Self::bind(
            enc,
            &[
                embs,
                B::at(&gm.enorm),
                prev.unwrap_or(rest),
                rest,
                B::at(&gm.hnorm),
                B::at(&ms.input),
            ],
        );
        self.dispatch(enc, Kernel::Q4MtpInput, [rows, 1, 1], [256, 1, 1], 0);
    }

    /// A pass of `qwen4exp`, see [`MetalEngine::pass`]
    pub(super) fn q4_pass(
        &self,
        g4: &GpuQ4,
        s: &Scratch,
        items: &mut [(&mut Seq, &[TokenId], Pass)],
    ) -> Vec<Vec<Vec<f32>>> {
        let c = self.cfg();
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let qs = s.q4.as_ref().expect("qwen4exp scratch");
        let m4 = self.model.qwen4exp.as_ref().expect("a qwen4exp model");
        let (e, hcd) = (c.n_embd, q.hc_dim(c.n_embd));

        let n: usize = items.iter().map(|(_, t, _)| t.len()).sum();
        assert!(n <= s.batch, "a pass of {n} tokens, {} at most", s.batch);
        let mut places = Vec::with_capacity(items.len());
        let (mut row0, mut logit0) = (0, 0);
        // the streams start as copies of the embedding, written on the CPU;
        // and the n-gram embeddings' rows
        let res_host = host(&qs.res, 0, n * hcd);
        for (seq, tokens, pass) in items.iter_mut() {
            let len = tokens.len();
            assert!(len > 0, "a pass of no tokens");
            assert!(
                seq.n_past + len <= seq.context,
                "context overflow ({} + {len} > {})",
                seq.n_past,
                seq.context
            );
            assert!(
                *pass != Pass::Verify || len <= seq.slots,
                "verify of {len} tokens, {} at most",
                seq.slots
            );
            if let Some((vocab, buf)) = seq.mtp.as_mut().and_then(|m| m.head.as_mut()) {
                let counted = if *pass == Pass::Verify { 1 } else { len };
                let added = vocab.observe(tokens, counted);
                let out = &self.model.output;
                let rb = out.data.len() / out.rows;
                let dst = host_bytes(buf, added.start * rb, added.len() * rb);
                copy_head_rows(out, vocab.tokens(added), dst);
            }
            for (t, &tok) in tokens.iter().enumerate() {
                let row = &mut res_host[(row0 + t) * hcd..(row0 + t + 1) * hcd];
                let (first, rest) = row.split_at_mut(e);
                self.model.tok_embd.dequantize_row(tok as usize, first);
                for st in rest.chunks_exact_mut(e) {
                    st.copy_from_slice(first);
                }
            }
            let pos0 = seq.n_past;
            let mtp_rows = seq
                .mtp
                .as_ref()
                .map(|m| (m.rows, pos0 + len - 1))
                .filter(|(first, end)| first < end);
            if let (Some(ms), Some((first, end))) = (&s.mtp, mtp_rows) {
                let start = first + 1 - pos0;
                let dst = host(&ms.emb, row0 * e, (end - first) * e);
                for (k, t) in (start..len).enumerate() {
                    dst[k * e..(k + 1) * e]
                        .copy_from_slice(&res_host[(row0 + t) * hcd..(row0 + t) * hcd + e]);
                }
            }
            let q4s = seq.q4.as_mut().expect("a qwen4exp sequence");
            q4s.tokens.truncate(pos0);
            q4s.tokens.extend_from_slice(tokens);
            if let (Some(p), Some(table)) = (&q.ple, &m4.table) {
                let rows = ngram_rows(p, &q4s.tokens, pos0, len);
                let emb = host(&qs.emb, row0 * e, len * e);
                for (rw, out) in rows.iter().zip(emb.chunks_exact_mut(p.head_dim)) {
                    table.dequantize_row(*rw as usize, out);
                }
            }
            places.push(Place {
                row0,
                n: len,
                pos0,
                mtp_rows,
                logit0,
            });
            row0 += len;
            logit0 += match pass {
                Pass::Prefill => 0,
                Pass::Forward => 1,
                Pass::Verify => len,
            };
        }
        let logit_rows = logit0;
        assert!(
            logit_rows <= s.logit_rows,
            "{logit_rows} rows of logits, {} at most",
            s.logit_rows
        );

        let (h, res) = (B::at(&s.h), B::at(&qs.res));
        self.submit(|enc| {
            let scores: Vec<Option<&Buffer>> = items
                .iter()
                .map(|(seq, _, _)| seq.q4.as_ref().unwrap().score.as_ref())
                .collect();
            for (i, layer) in g4.layers.iter().enumerate() {
                let segs: Vec<Seg<'_>> = items
                    .iter()
                    .zip(&places)
                    .map(|((seq, _, pass), p)| Seg {
                        ls: &seq.layers[i],
                        row0: p.row0,
                        n: p.n,
                        pos0: p.pos0,
                        slot: seq.slot,
                        slots: seq.slots,
                        save: *pass == Pass::Verify,
                        context: seq.context,
                    })
                    .collect();
                let slots: Vec<(&Q4Slot, &Seg<'_>)> = items
                    .iter()
                    .zip(&segs)
                    .map(|((seq, _, _), g)| (&seq.q4.as_ref().unwrap().layers[i], g))
                    .collect();

                if let Some(p) = &layer.ple {
                    self.encode_ple(enc, qs, p, &slots, n);
                }

                self.encode_q4_layer(enc, s, qs, layer, res, &segs, &slots, &scores, n);
                // every stream steered
                self.encode_cvec(enc, i, res, n * q.hc);
            }

            // the head mixer stands for the output norm: the rows with
            // logits, gathered in `h`
            for ((_, _, pass), p) in items.iter().zip(&places) {
                let rows = match pass {
                    Pass::Prefill => continue,
                    Pass::Forward => 1,
                    Pass::Verify => p.n,
                };
                let from = res.f32_off((p.row0 + p.n - rows) * hcd);
                self.encode_hc_mix(enc, qs, &g4.head, from, rows, h.f32_off(p.logit0 * e));
            }
            if logit_rows > 0 {
                self.matmul(enc, &self.output, h, logit_rows, B::at(&s.logits));
            }

            // enter the MTP rows completed by this pass, into `qs.mtp_res`
            // so `qs.res` keeps the trunk's streams intact for `m.last`/`m.verified`
            if let (Some(gm), Some(ms), Some(mtp_res)) = (&g4.mtp, &s.mtp, &qs.mtp_res) {
                let mtp_res = B::at(mtp_res);
                for ((seq, _, _), p) in items.iter().zip(&places) {
                    let (Some(m), Some((first, end))) = (&seq.mtp, p.mtp_rows) else {
                        continue;
                    };
                    let rows = end - first;
                    let prev = (first < p.pos0).then(|| B::at(&m.last));
                    let rest = res.f32_off((p.row0 + first.max(p.pos0) - p.pos0) * hcd);
                    let embs = B(&ms.emb, 4 * p.row0 * e);
                    self.encode_q4_mtp_input(enc, gm, ms, embs, rows, prev, rest);
                    self.matmul(enc, &gm.eh_proj, B::at(&ms.input), rows * q.hc, mtp_res);
                    let segs = [Seg {
                        ls: &m.kv,
                        row0: 0,
                        n: rows,
                        pos0: first,
                        slot: seq.slot,
                        slots: seq.slots,
                        save: false,
                        context: seq.context,
                    }];
                    let q4s = seq.q4.as_ref().expect("a qwen4exp sequence");
                    let qslot = q4s.mtp_qsa.as_ref().unwrap_or(&Q4Slot::Plain);
                    self.encode_q4_layer(
                        enc,
                        s,
                        qs,
                        &gm.layer,
                        mtp_res,
                        &segs,
                        &[(qslot, &segs[0])],
                        &[q4s.score.as_ref()],
                        rows,
                    );
                }
            }
        });

        items
            .iter_mut()
            .zip(&places)
            .map(|((seq, _, pass), p)| {
                seq.n_past += p.n;
                if let Some(m) = &mut seq.mtp {
                    if let Some((_, end)) = p.mtp_rows {
                        m.rows = end;
                    }
                    let last = (p.row0 + p.n - 1) * hcd;
                    host(&m.last, 0, hcd).copy_from_slice(host(&qs.res, last, hcd));
                    if *pass == Pass::Verify {
                        host(&m.verified, 0, p.n * hcd).copy_from_slice(host(
                            &qs.res,
                            p.row0 * hcd,
                            p.n * hcd,
                        ));
                    }
                }
                if *pass == Pass::Verify {
                    seq.verify_from = Some(p.pos0);
                }
                let rows = match pass {
                    Pass::Prefill => 0,
                    Pass::Forward => 1,
                    Pass::Verify => p.n,
                };
                (p.logit0..p.logit0 + rows)
                    .map(|t| host(&s.logits, t * c.n_vocab, c.n_vocab).to_vec())
                    .collect()
            })
            .collect()
    }

    /// Up to `n` tokens the `qwen4exp` MTP head predicts after `next`
    pub(super) fn q4_draft(
        &self,
        g4: &GpuQ4,
        s: &Scratch,
        seq: &mut Seq,
        next: TokenId,
        n: usize,
        pick: &mut dyn FnMut(&DraftLogits<'_>) -> TokenId,
    ) -> Vec<TokenId> {
        let (Some(gm), Some(m), Some(ms), Some(qs)) = (&g4.mtp, &seq.mtp, &s.mtp, &s.q4) else {
            return Vec::new();
        };
        let c = self.cfg();
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let e = c.n_embd;
        assert_eq!(
            m.rows + 1,
            seq.n_past,
            "draft must follow a forward pass or keep"
        );
        let base = m.rows;
        let n = n.min(seq.draft);
        let mut drafts = Vec::with_capacity(n);
        let mut tok = next;
        let q4s = seq.q4.as_ref().expect("a qwen4exp sequence");
        let qslot = q4s.mtp_qsa.as_ref().unwrap_or(&Q4Slot::Plain);
        for i in 0..n.min(seq.context - base) {
            self.model
                .tok_embd
                .dequantize_row(tok as usize, host(&ms.emb, 0, e));
            self.submit(|enc| {
                let hidden = if i == 0 { &m.last } else { &m.chain };
                self.encode_q4_mtp_input(enc, gm, ms, B::at(&ms.emb), 1, None, B::at(hidden));
                let chain = B::at(&m.chain);
                self.matmul(enc, &gm.eh_proj, B::at(&ms.input), q.hc, chain);
                let segs = [Seg {
                    ls: &m.kv,
                    row0: 0,
                    n: 1,
                    pos0: base + i,
                    slot: seq.slot,
                    slots: seq.slots,
                    save: false,
                    context: seq.context,
                }];
                self.encode_q4_layer(
                    enc,
                    s,
                    qs,
                    &gm.layer,
                    chain,
                    &segs,
                    &[(qslot, &segs[0])],
                    &[q4s.score.as_ref()],
                    1,
                );
                self.encode_hc_mix(enc, qs, &gm.head, chain, 1, B::at(&s.h));
                let head = match &m.head {
                    Some((vocab, buf)) if !vocab.full() => Some(GpuWeight {
                        buf: buf.clone(),
                        offset: 0,
                        rows: vocab.len(),
                        ..self.output.clone()
                    }),
                    _ => None,
                };
                self.matmul(
                    enc,
                    head.as_ref().unwrap_or(&self.output),
                    B::at(&s.h),
                    1,
                    B::at(&s.logits),
                );
            });
            tok = match &m.head {
                Some((vocab, _)) if !vocab.full() => pick(&DraftLogits {
                    logits: host(&s.logits, 0, vocab.len()),
                    tokens: Some(vocab.tokens(0..vocab.len())),
                }),
                _ => pick(&DraftLogits {
                    logits: host(&s.logits, 0, c.n_vocab),
                    tokens: None,
                }),
            };
            drafts.push(tok);
        }
        if let Some(m) = &mut seq.mtp {
            m.rows = base + 1;
        }
        drafts
    }
}
