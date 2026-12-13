//! The decoder of the llama.cpp arch `qwen4exp` (Qwen3.8 Flash Next), ported
//! from llama.cpp `src/models/qwen4exp.cpp` and the k-pool grouping of
//! `src/llama-memory-hybrid-idx.cpp`.
//!
//! The layers are `qwen35moe`'s (Gated DeltaNet, with a sigmoid output gate
//! here; gated attention; a mixture of experts plus a gated shared expert),
//! between hyper-connections instead of norms: the residual is `hc`
//! parallel streams. Before the token mixer and before the feed-forward, a
//! mixer norms each stream, gates it by a low rank projection of all of them
//! and averages them into the block's input; the block's output is added to
//! each stream with a weight of its own, `2 sigmoid(inject)`. A last mixer
//! stands for the output norm.
//!
//! The full attention layers attend sparsely (QSA): the indexer keys of
//! each block of `kpool` positions are averaged, normed and rotated to the
//! block's first position into a pooled key; a token's indexer query heads
//! score the complete blocks before it, and it attends to the positions of
//! its `top_k / kpool` blocks of highest score and to those of its own
//! incomplete block. A token that sees no more blocks than that attends to
//! all the positions before it.
//!
//! One delta net layer adds n-gram embeddings first: the hashes of the
//! token's 2- and 3-grams pick rows of a large table, whose projections give
//! a value, gated per stream by its match with the stream, and convolved
//! over the previous tokens.

use super::{
    Cache, Config, Ffn, LayerState, Loader, Mixer, Model, MtpState, State, Verify, dense_ffn,
    reserved, zeroed,
};
use crate::Error;
use crate::engine::{DraftLogits, Pass};
use crate::gguf::{Gguf, need, tensor};
#[cfg(not(any(feature = "std", test)))]
use crate::math::Float;
use crate::memory::ModelMemory;
use crate::ops::{self, Input, Weight, matmul_new};
use crate::par::*;
use crate::prelude::*;
use crate::quant;
use crate::tokenizer::TokenId;

/// The hyperparameters of `qwen4exp` beyond `qwen35moe`'s
#[derive(Debug, Clone)]
pub struct Qwen4ExpConfig {
    /// residual streams
    pub hc: usize,
    /// width of the bottleneck of a mixer's gate
    pub hc_rank: usize,
    /// the indexer's query heads, and their size (that of its keys)
    pub idx_heads: usize,
    pub idx_dim: usize,
    /// positions a token of a sparse attention layer attends to, at most,
    /// besides its incomplete block
    pub top_k: usize,
    /// positions per pooled key
    pub kpool: usize,
    /// per layer: whether its attention is sparse
    pub qsa: Vec<bool>,
    /// whether the MTP layer's attention is sparse (has an indexer)
    pub mtp_qsa: bool,
    pub ple: Option<PleConfig>,
}

/// The n-gram hash embeddings
#[derive(Debug, Clone)]
pub struct PleConfig {
    /// the (delta net) layer they are added before
    pub layer: usize,
    /// tokens of the longest n-gram (the shortest is 2)
    pub ngram: usize,
    /// table heads per n-gram length
    pub per_ngram: usize,
    /// taps of the conv, which is dilated by `ngram`
    pub conv_kernel: usize,
    /// the token that cuts the n-grams, and stands for missing tokens
    pub eos: u64,
    /// a multiplier per n-gram position
    pub multipliers: Vec<u64>,
    /// per head, its first row in the table, and its rows
    pub offsets: Vec<u64>,
    pub vocab: Vec<u64>,
    /// floats of a row of the table
    pub head_dim: usize,
}

impl PleConfig {
    pub fn n_heads(&self) -> usize {
        (self.ngram - 1) * self.per_ngram
    }

    /// previous tokens the conv reads
    pub fn hist(&self) -> usize {
        (self.conv_kernel - 1) * self.ngram
    }
}

impl Qwen4ExpConfig {
    pub(super) fn from_gguf(g: &Gguf, cfg: &Config) -> Result<Self, Error> {
        let a = "qwen4exp";
        let q = &g.metadata.qwen4exp;
        let bad = Error::UnsupportedModel;
        let need = |v: Result<&u64, Error>| v.map(|&v| v as usize);
        let hc = need(need!(q, @a, hyper_connection.count))?;
        let hc_rank = need(need!(q, @a, hyper_connection.low_rank))?;
        if hc < 2 || hc_rank == 0 {
            return Err(bad("hyper_connection.count < 2 or low_rank 0"));
        }
        let idx_heads = need(need!(q, @a, attention.indexer.head_count))?;
        let idx_dim = need(need!(q, @a, attention.indexer.key_length))?;
        let top_k = need(need!(q, @a, attention.indexer.top_k))?;
        if idx_heads == 0 || idx_dim == 0 || top_k == 0 {
            return Err(bad("indexer head count, key length or top_k of 0"));
        }
        if cfg.n_rot > idx_dim || !idx_dim.is_multiple_of(32) {
            return Err(bad("indexer key length not a multiple of 32 of the rope's"));
        }
        let ratios = need!(q, @a, attention.compress_ratios)?;
        if ratios.len() < cfg.n_layer {
            return Err(bad("compress_ratios shorter than the layers"));
        }
        let (mut kpool, mut qsa) = (0, vec![false; cfg.n_layer]);
        for (i, &r) in ratios[..cfg.n_layer].iter().enumerate() {
            let r = r as usize;
            if r == 0 {
                continue;
            }
            if cfg.recurrent[i] {
                return Err(bad("a compress ratio on a delta net layer"));
            }
            if kpool != 0 && r != kpool {
                return Err(bad("sparse attention layers of different compress ratios"));
            }
            (kpool, qsa[i]) = (r, true);
        }
        let mtp_qsa = g
            .tensors
            .blk
            .get(cfg.n_layer)
            .is_some_and(|b| b.nextn.eh_proj.weight.is_some() && b.indexer.q_proj.weight.is_some());
        if mtp_qsa {
            if let Some(&r) = ratios.get(cfg.n_layer) {
                let r = r as usize;
                if r > 0 {
                    if kpool != 0 && r != kpool {
                        return Err(bad("sparse attention layers of different compress ratios"));
                    }
                    kpool = r;
                }
            }
            if kpool == 0 {
                return Err(bad("sparse MTP attention without compress ratio"));
            }
        }
        if kpool == 1 || (kpool > 0 && !top_k.is_multiple_of(kpool)) {
            return Err(bad("compress ratio of 1, or not dividing indexer.top_k"));
        }

        let ple = match &q.ple.layers {
            None => None,
            Some(l) if l.is_empty() => None,
            Some(l) => {
                let [layer] = l[..] else {
                    return Err(bad("n-gram embeddings in more than one layer"));
                };
                let layer = layer as usize;
                if layer >= cfg.n_layer || !cfg.recurrent[layer] {
                    return Err(bad("n-gram embeddings in a layer not a delta net"));
                }
                let ngram = need(need!(q, @a, ple.ngram_size))?;
                let per_ngram = need(need!(q, @a, ple.heads_per_ngram))?;
                let p = PleConfig {
                    layer,
                    ngram,
                    per_ngram,
                    conv_kernel: need(need!(q, @a, ple.conv_kernel))?,
                    eos: *need!(q, @a, ple.eos_token_id)?,
                    multipliers: need!(q, @a, ple.layer_multipliers)?.clone(),
                    offsets: need!(q, @a, ple.head_offsets)?.clone(),
                    vocab: need!(q, @a, ple.head_vocab_sizes)?.clone(),
                    head_dim: need(need!(q, @a, embedding_length_per_layer_input))?,
                };
                if !(2..=8).contains(&ngram) || per_ngram == 0 || p.conv_kernel == 0 {
                    return Err(bad("n-gram size, heads or conv taps out of range"));
                }
                if p.multipliers.len() < ngram
                    || p.offsets.len() < p.n_heads()
                    || p.vocab.len() < p.n_heads()
                    || p.vocab[..p.n_heads()].contains(&0)
                {
                    return Err(bad("n-gram hash arrays too short, or an empty head"));
                }
                if p.n_heads() * p.head_dim != cfg.n_embd {
                    return Err(bad("n-gram embedding width not the model's"));
                }
                Some(p)
            }
        };
        Ok(Qwen4ExpConfig {
            hc,
            hc_rank,
            idx_heads,
            idx_dim,
            top_k,
            kpool,
            qsa,
            mtp_qsa,
            ple,
        })
    }

    /// floats of the streams of a token
    pub fn hc_dim(&self, n_embd: usize) -> usize {
        self.hc * n_embd
    }

    /// pooled keys a sparse attention layer holds for `context` positions
    pub(crate) fn pools(&self, context: usize) -> usize {
        context / self.kpool.max(1)
    }
}

/// Bytes per token of a sparse attention layer's indexer caches: its raw
/// key, and a share of a pooled key
pub(crate) fn qsa_bytes_per_token(idx_dim: usize, kpool: usize) -> usize {
    4 * idx_dim + 4 * idx_dim / kpool.max(1)
}

/// A hyper-connection mixer: the per-stream norm `[hc][n_embd]`, the gate's
/// bottleneck (`[hc * n_embd]` down to the rank, and up), and the streams'
/// write logits (none before the output head)
pub(crate) struct Hc<'a> {
    pub(crate) norm: Vec<f32>,
    pub(crate) down: Weight<'a>,
    pub(crate) up: Weight<'a>,
    pub(crate) inject: Option<Weight<'a>>,
}

/// The indexer of a sparse attention layer
pub(crate) struct Indexer<'a> {
    pub(crate) q: Weight<'a>,
    pub(crate) k: Weight<'a>,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
}

/// The n-gram embeddings' projections, norms (`[hc][n_embd]`) and conv
/// (`[hc * n_embd][taps]`)
pub(crate) struct Ple<'a> {
    pub(crate) key: Weight<'a>,
    pub(crate) value: Weight<'a>,
    pub(crate) norm_key: Vec<f32>,
    pub(crate) norm_query: Vec<f32>,
    pub(crate) norm_conv: Vec<f32>,
    pub(crate) conv: Vec<f32>,
}

pub(crate) struct Q4Layer<'a> {
    pub(crate) attn_hc: Hc<'a>,
    pub(crate) ffn_hc: Hc<'a>,
    pub(crate) mixer: Mixer<'a>,
    pub(crate) indexer: Option<Indexer<'a>>,
    pub(crate) ple: Option<Ple<'a>>,
    pub(crate) ffn: Ffn<'a>,
}

/// The MTP head of `qwen4exp`: `[enorm(embedding) ‖ hnorm(streams)_s]`
/// projected per stream into one full-attention (usually QSA) `Q4Layer`,
/// then `head_hc` before the output head. Chained drafts feed back the
/// layer's `hc`-stream output before `head_hc`.
pub(crate) struct Q4Mtp<'a> {
    pub(crate) enorm: Vec<f32>,
    pub(crate) hnorm: Vec<f32>,
    /// `[2 * n_embd, n_embd]` applied to each of the `hc` streams
    pub(crate) eh_proj: Weight<'a>,
    pub(crate) layer: Q4Layer<'a>,
    pub(crate) head_hc: Hc<'a>,
}

pub(crate) struct Qwen4Exp<'a> {
    pub(crate) layers: Vec<Q4Layer<'a>>,
    /// the mixer before the output head
    pub(crate) head_hc: Hc<'a>,
    /// the n-gram embeddings' table, a row per (head, hash)
    pub(crate) table: Option<Weight<'a>>,
    pub(crate) mtp: Option<Q4Mtp<'a>>,
}

/// The f32 values `qwen4exp` converts its small tensors to
pub(crate) fn params(c: &Config, q: &Qwen4ExpConfig, has_mtp: bool) -> usize {
    let (e, hcd) = (c.n_embd, q.hc_dim(c.n_embd));
    let attention = 2 * c.head_dim + 2 * q.idx_dim;
    let delta_net = c.conv_kernel * c.conv_dim() + 2 * c.ssm_v_heads + c.ssm_state;
    let layers: usize = c
        .recurrent
        .iter()
        .map(|&r| 2 * hcd + if r { delta_net } else { attention })
        .sum();
    let ple = q.ple.as_ref().map_or(0, |p| 3 * hcd + p.conv_kernel * hcd);
    let mtp = if has_mtp {
        // enorm, hnorm, head_hc.norm, the layer's two hc norms, q/k norms and optional indexer norms
        e + 4 * hcd + 2 * c.head_dim + if q.mtp_qsa { 2 * q.idx_dim } else { 0 }
    } else {
        0
    };
    // the head mixer's norm, rope frequencies
    layers + ple + mtp + hcd + c.n_rot / 2
}

impl<'a> Model<'a> {
    pub(super) fn load_qwen4exp(g: &'a Gguf, cfg: Config) -> Result<Self, Error> {
        let l = Loader { g };
        let q = cfg.qwen4exp.as_ref().expect("a qwen4exp config");
        let (e, hcd, rank, hc) = (cfg.n_embd, q.hc_dim(cfg.n_embd), q.hc_rank, q.hc);
        let t = &g.tensors;
        let tok_embd = l.weight(tensor!(t, token_embd.weight), e, cfg.n_vocab)?;
        let output = if t.output.weight.is_some() {
            l.weight(tensor!(t, output.weight), e, cfg.n_vocab)?
        } else {
            tok_embd
        };
        let load_layer = |i: usize, recurrent: bool, is_qsa: bool, is_ple: bool| -> Result<Q4Layer<'a>, Error> {
            let b = |name: &str| -> Result<&crate::gguf::TensorInfo, Error> {
                g.tensors
                    .get(&format!("blk.{i}.{name}"))
                    .ok_or_else(|| Error::MissingTensor(format!("blk.{i}.{name}")))
            };
            let mixer_hc = |p: &str| -> Result<Hc<'a>, Error> {
                let n = |s: &str| format!("blk.{i}.hc_{p}_{s}.weight");
                let (down, inject) = l.pair(
                    &n("down_inject"),
                    (&n("down"), rank),
                    (&n("inject"), hc),
                    hcd,
                )?;
                Ok(Hc {
                    norm: l.vec(b(&format!("hc_{p}_norm.weight")), hcd)?,
                    down,
                    up: l.weight(b(&format!("hc_{p}_up.weight")), rank, hcd)?,
                    inject: Some(inject),
                })
            };
            let indexer = match is_qsa {
                false => None,
                true => Some(Indexer {
                    q: l.weight(b("indexer.q_proj.weight"), e, q.idx_heads * q.idx_dim)?,
                    k: l.weight(b("indexer.k_proj.weight"), e, q.idx_dim)?,
                    q_norm: l.vec(b("indexer.q_norm.weight"), q.idx_dim)?,
                    k_norm: l.vec(b("indexer.k_norm.weight"), q.idx_dim)?,
                }),
            };
            let ple = match &q.ple {
                Some(p) if is_ple => Some(Ple {
                    key: l.weight(b("ple_key.weight"), e, hcd)?,
                    value: l.weight(b("ple_value.weight"), e, e)?,
                    norm_key: l.vec(b("ple_norm_key.weight"), hcd)?,
                    norm_query: l.vec(b("ple_norm_query.weight"), hcd)?,
                    norm_conv: l.vec(b("ple_norm_conv.weight"), hcd)?,
                    conv: l.vec(b("ple_conv1d.weight"), p.conv_kernel * hcd)?,
                }),
                _ => None,
            };
            Ok(Q4Layer {
                attn_hc: mixer_hc("attn")?,
                ffn_hc: mixer_hc("ffn")?,
                mixer: l.mixer(&cfg, i, recurrent)?,
                indexer,
                ple,
                ffn: l.ffn(&cfg, i)?,
            })
        };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let is_ple = q.ple.as_ref().is_some_and(|p| p.layer == i);
            layers.push(load_layer(i, cfg.recurrent[i], q.qsa[i], is_ple)?);
        }
        let m = cfg.n_layer;
        let mtp = if tensor!(t, blk[m].nextn.eh_proj.weight).is_ok() {
            Some(Q4Mtp {
                enorm: l.vec(tensor!(t, blk[m].nextn.enorm.weight), e)?,
                hnorm: l.vec(tensor!(t, blk[m].nextn.hnorm.weight), hcd)?,
                eh_proj: l.weight(tensor!(t, blk[m].nextn.eh_proj.weight), 2 * e, e)?,
                layer: load_layer(m, false, q.mtp_qsa, false)?,
                head_hc: Hc {
                    norm: l.vec(tensor!(t, blk[m].nextn.hc_head_norm.weight), hcd)?,
                    down: l.weight(tensor!(t, blk[m].nextn.hc_head_down.weight), hcd, rank)?,
                    up: l.weight(tensor!(t, blk[m].nextn.hc_head_up.weight), rank, hcd)?,
                    inject: None,
                },
            })
        } else {
            None
        };
        let head_hc = Hc {
            norm: l.vec(tensor!(t, output_hc_norm.weight), hcd)?,
            down: l.weight(tensor!(t, output_hc_down.weight), hcd, rank)?,
            up: l.weight(tensor!(t, output_hc_up.weight), rank, hcd)?,
            inject: None,
        };
        let table = match &q.ple {
            None => None,
            Some(p) => {
                let info = tensor!(t, per_layer_token_embd.weight)?;
                let rows = info.dims.get(1).copied().unwrap_or(0) as usize;
                let needed = (0..p.n_heads())
                    .map(|h| p.offsets[h] + p.vocab[h])
                    .max()
                    .unwrap_or(0);
                if (rows as u64) < needed {
                    return Err(Error::UnsupportedModel(
                        "n-gram table too short for its heads",
                    ));
                }
                // only rows of it are read, dequantized: no dot kernel needed
                Some(l.rows(Ok(info), p.head_dim, rows)?)
            }
        };
        let inv_freq = (0..cfg.n_rot / 2)
            .map(|i| cfg.rope_base.powf(-2.0 * i as f32 / cfg.n_rot as f32))
            .collect();
        Ok(Model {
            fingerprint: g.fingerprint(),
            memory: ModelMemory::from_gguf(g, &cfg, mtp.is_some()),
            tok_embd,
            output_norm: Vec::new(),
            output,
            layers: Vec::new(),
            mtp: None,
            inv_freq,
            inkling: None,
            qwen4exp: Some(Box::new(Qwen4Exp {
                layers,
                head_hc,
                table,
                mtp,
            })),
            control: None,
            cfg,
        })
    }

    pub(super) fn qwen4exp_state(&self, context: usize, draft: usize) -> Result<State, Error> {
        let c = &self.cfg;
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let kv_dim = c.kv_dim();
        let mut layers = Vec::with_capacity(c.n_layer);
        for i in 0..c.n_layer {
            let inner = match c.recurrent[i] {
                true => LayerState::DeltaNet {
                    conv: zeroed((c.conv_kernel - 1) * c.conv_dim())?,
                    s: zeroed(c.ssm_v_heads * c.ssm_state * c.ssm_state)?,
                    saved: Vec::new(),
                },
                false => {
                    let n = context.saturating_mul(kv_dim);
                    LayerState::Attention {
                        k: reserved(n)?,
                        v: reserved(n)?,
                    }
                }
            };
            layers.push(match &q.ple {
                _ if q.qsa[i] => LayerState::Qsa {
                    kv: Box::new(inner),
                    idx: reserved(context.saturating_mul(q.idx_dim))?,
                    pooled: reserved(q.pools(context) * q.idx_dim)?,
                },
                Some(p) if p.layer == i => {
                    let mut tokens = Vec::new();
                    tokens
                        .try_reserve_exact(context)
                        .map_err(|_| Error::OutOfMemory { bytes: 4 * context })?;
                    LayerState::Ple {
                        inner: Box::new(inner),
                        conv: zeroed(p.hist() * q.hc_dim(c.n_embd))?,
                        tokens,
                        saved: Vec::new(),
                    }
                }
                _ => inner,
            });
        }
        let mtp = if draft > 0 && self.has_mtp() {
            let n = context.saturating_mul(kv_dim);
            let attn = LayerState::Attention {
                k: reserved(n)?,
                v: reserved(n)?,
            };
            let kv = if q.mtp_qsa {
                LayerState::Qsa {
                    kv: Box::new(attn),
                    idx: reserved(context.saturating_mul(q.idx_dim))?,
                    pooled: reserved(q.pools(context) * q.idx_dim)?,
                }
            } else {
                attn
            };
            Some(MtpState {
                kv,
                rows: 0,
                last: zeroed(q.hc_dim(c.n_embd))?,
                head: self.new_draft_head()?,
            })
        } else {
            None
        };
        let state = State {
            layers,
            n_past: 0,
            context,
            draft,
            kv_dim,
            window: 0,
            qsa_idx_dim: q.idx_dim,
            qsa_kpool: q.kpool,
            mtp,
            verify: None,
        };
        debug_assert_eq!(
            state.memory().allocated(),
            self.shape().cpu_session(context, draft, 1).allocated()
        );
        Ok(state)
    }

    pub(super) fn run_qwen4exp(
        &self,
        m: &Qwen4Exp<'_>,
        state: &mut State,
        tokens: &[TokenId],
        pass: Pass,
    ) -> Vec<Vec<f32>> {
        let c = &self.cfg;
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let (n, e, hc) = (tokens.len(), c.n_embd, q.hc);
        let hcd = hc * e;
        assert!(n > 0);
        let pos0 = state.n_past;
        assert!(
            pos0 + n <= state.context,
            "context overflow ({pos0} + {n} > {})",
            state.context
        );
        assert!(
            pass != Pass::Verify || n <= state.draft + 1,
            "verify of {n} tokens, {} at most",
            state.draft + 1
        );

        self.observe_draft_head(state, tokens, pass);

        // the streams start as copies of the embedding
        let mut res = vec![0.0f32; n * hcd];
        for (t, &tok) in tokens.iter().enumerate() {
            let (first, rest) = res[t * hcd..(t + 1) * hcd].split_at_mut(e);
            self.tok_embd.dequantize_row(tok as usize, first);
            for s in rest.chunks_exact_mut(e) {
                s.copy_from_slice(first);
            }
        }

        // the n-gram embeddings of the pass's tokens, from the sequence's tokens
        let ple_emb = match (&q.ple, &m.table) {
            (Some(p), Some(table)) => {
                let LayerState::Ple { tokens: seq, .. } = &mut state.layers[p.layer] else {
                    unreachable!("the n-gram layer's state")
                };
                seq.truncate(pos0);
                seq.extend_from_slice(tokens);
                let rows = ngram_rows(p, seq, pos0, n);
                let mut emb = vec![0.0f32; n * e];
                for (r, out) in rows.iter().zip(emb.chunks_exact_mut(p.head_dim)) {
                    table.dequantize_row(*r as usize, out);
                }
                Some(emb)
            }
            _ => None,
        };

        let save = pass == Pass::Verify;
        for (i, (layer, ls)) in m.layers.iter().zip(state.layers.iter_mut()).enumerate() {
            let ls = match ls {
                LayerState::Ple {
                    inner, conv, saved, ..
                } => {
                    let (p, pc) = (layer.ple.as_ref().unwrap(), q.ple.as_ref().unwrap());
                    let emb = ple_emb.as_ref().expect("n-gram embeddings");
                    self.ple_add(p, pc, emb, &mut res, n, conv, save.then_some(saved));
                    &mut **inner
                }
                ls => ls,
            };

            let (mixed, inject) = self.hc_mix(&layer.attn_hc, &res, n);
            let out = match (&layer.mixer, ls) {
                (Mixer::DeltaNet(d), LayerState::DeltaNet { conv, s, saved }) => {
                    self.delta_net(d, &mixed, n, conv, s, save.then_some(saved))
                }
                (Mixer::Attention(a), LayerState::Qsa { kv, idx, pooled }) => {
                    let LayerState::Attention { k, v } = &mut **kv else {
                        unreachable!("the kv caches of a sparse attention")
                    };
                    let kv_dim = c.kv_dim();
                    k.truncate(pos0 * kv_dim);
                    v.truncate(pos0 * kv_dim);
                    let ix = layer.indexer.as_ref().expect("an indexer");
                    let sel = self.qsa_select(ix, &mixed, n, pos0, idx, pooled);
                    self.attention(a, &mixed, n, pos0, Cache::Full { k, v }, sel.as_deref())
                }
                (Mixer::Attention(a), LayerState::Attention { k, v }) => {
                    let kv_dim = c.kv_dim();
                    k.truncate(pos0 * kv_dim);
                    v.truncate(pos0 * kv_dim);
                    self.attention(a, &mixed, n, pos0, Cache::Full { k, v }, None)
                }
                _ => unreachable!("layer / state kind mismatch"),
            };
            hc_combine(&mut res, &out, inject.as_deref().unwrap(), n, hc);

            let (mixed, inject) = self.hc_mix(&layer.ffn_hc, &res, n);
            let out = match &layer.ffn {
                Ffn::Moe(mo) => self.moe(mo, &mixed, n),
                Ffn::Dense { gate, up, down } => dense_ffn(gate, up, down, &Input::new(&mixed, n)),
            };
            hc_combine(&mut res, &out, inject.as_deref().unwrap(), n, hc);
            // every stream steered
            if let Some(cv) = &self.control {
                cv.apply(i, &mut res);
            }
        }
        state.n_past += n;

        if let (Some(mtp), Some(ms)) = (&m.mtp, &mut state.mtp) {
            self.q4_mtp_enter(mtp, ms, tokens, pos0, &res);
        }

        // the head mixer stands for the output norm: every row for verify, else the last
        let rows = match pass {
            Pass::Prefill => return Vec::new(),
            Pass::Forward => 1,
            Pass::Verify => n,
        };
        let (hidden, _) = self.hc_mix(&m.head_hc, &res[(n - rows) * hcd..], rows);
        let l = matmul_new(&self.output, &Input::new(&hidden, rows));
        if pass == Pass::Verify {
            state.verify = Some(Verify {
                pos0,
                hidden: if state.mtp.is_some() { res } else { Vec::new() },
            });
        }
        l.chunks_exact(c.n_vocab).map(<[f32]>::to_vec).collect()
    }

    pub(super) fn q4_draft(
        &self,
        m: &Qwen4Exp<'_>,
        state: &mut State,
        next: TokenId,
        n: usize,
        pick: &mut dyn FnMut(&DraftLogits<'_>) -> TokenId,
    ) -> Vec<TokenId> {
        let (Some(mtp), Some(ms)) = (&m.mtp, &mut state.mtp) else {
            return Vec::new();
        };
        assert_eq!(
            ms.rows + 1,
            state.n_past,
            "draft must follow a forward pass or keep"
        );
        let base = ms.rows;
        let mut drafts = Vec::with_capacity(n);
        let (mut tok, mut hidden) = (next, ms.last.clone());
        for i in 0..n.min(state.context - base) {
            let row = self.q4_mtp_input(mtp, &[tok], &hidden);
            hidden = self.q4_mtp_block(mtp, &mut ms.kv, &row, 1, base + i);
            let (out, _) = self.hc_mix(&mtp.head_hc, &hidden, 1);
            tok = self.pick_draft(ms, &out, pick);
            drafts.push(tok);
        }
        ms.rows = base + 1;
        drafts
    }

    /// The MTP input rows for `tokens` and the `hc`-stream hidden states before
    /// them: `n * hc` rows of `[enorm(emb) ‖ hnorm(streams)_s]`, where `hnorm`
    /// is one RMS norm over all `hc * n_embd` floats of a token
    fn q4_mtp_input(&self, mtp: &Q4Mtp<'_>, tokens: &[TokenId], hidden: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let (e, hc, hcd) = (c.n_embd, q.hc, q.hc_dim(c.n_embd));
        let mut rows = vec![0.0f32; tokens.len() * hc * 2 * e];
        let mut emb = vec![0.0f32; e];
        let mut hn = vec![0.0f32; hcd];
        for ((out_tok, &tok), h) in rows
            .chunks_exact_mut(hc * 2 * e)
            .zip(tokens)
            .zip(hidden.chunks_exact(hcd))
        {
            self.tok_embd.dequantize_row(tok as usize, &mut emb);
            ops::rms_norm(&mut emb, &mtp.enorm, c.eps);
            hn.copy_from_slice(h);
            ops::rms_norm(&mut hn, &mtp.hnorm, c.eps);
            for (s, row) in out_tok.chunks_exact_mut(2 * e).enumerate() {
                row[..e].copy_from_slice(&emb);
                row[e..].copy_from_slice(&hn[s * e..(s + 1) * e]);
            }
        }
        rows
    }

    /// The MTP layer over `n` tokens from position `pos0`: returns the
    /// `hc`-stream residual `[n][hc][n_embd]` before `head_hc`
    fn q4_mtp_block(
        &self,
        mtp: &Q4Mtp<'_>,
        kv: &mut LayerState,
        input: &[f32],
        n: usize,
        pos0: usize,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let hc = q.hc;
        let mut res = matmul_new(&mtp.eh_proj, &Input::new(input, n * hc));
        let (mixed, inject) = self.hc_mix(&mtp.layer.attn_hc, &res, n);
        let out = match (&mtp.layer.mixer, kv) {
            (Mixer::Attention(a), LayerState::Qsa { kv, idx, pooled }) => {
                let LayerState::Attention { k, v } = &mut **kv else {
                    unreachable!("the kv caches of a sparse attention")
                };
                let kv_dim = c.kv_dim();
                k.truncate(pos0 * kv_dim);
                v.truncate(pos0 * kv_dim);
                let ix = mtp.layer.indexer.as_ref().expect("an indexer");
                let sel = self.qsa_select(ix, &mixed, n, pos0, idx, pooled);
                self.attention(a, &mixed, n, pos0, Cache::Full { k, v }, sel.as_deref())
            }
            (Mixer::Attention(a), LayerState::Attention { k, v }) => {
                let kv_dim = c.kv_dim();
                k.truncate(pos0 * kv_dim);
                v.truncate(pos0 * kv_dim);
                self.attention(a, &mixed, n, pos0, Cache::Full { k, v }, None)
            }
            _ => unreachable!("MTP layer / state kind mismatch"),
        };
        hc_combine(&mut res, &out, inject.as_deref().unwrap(), n, hc);
        let (mixed, inject) = self.hc_mix(&mtp.layer.ffn_hc, &res, n);
        let out = match &mtp.layer.ffn {
            Ffn::Moe(mo) => self.moe(mo, &mixed, n),
            Ffn::Dense { gate, up, down } => dense_ffn(gate, up, down, &Input::new(&mixed, n)),
        };
        hc_combine(&mut res, &out, inject.as_deref().unwrap(), n, hc);
        res
    }

    /// Enter the MTP rows a pass completes, from the trunk's `hc`-stream
    /// residuals `res` before `head_hc`
    fn q4_mtp_enter(
        &self,
        mtp: &Q4Mtp<'_>,
        m: &mut MtpState,
        tokens: &[TokenId],
        pos0: usize,
        res: &[f32],
    ) {
        let c = &self.cfg;
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let hcd = q.hc_dim(c.n_embd);
        let end = pos0 + tokens.len() - 1;
        let first = m.rows;
        debug_assert!(first + 1 >= pos0 && first <= pos0);
        if first < end {
            let mut h = Vec::with_capacity((end - first) * hcd);
            if first < pos0 {
                h.extend_from_slice(&m.last);
            }
            h.extend_from_slice(&res[(first.max(pos0) - pos0) * hcd..(end - pos0) * hcd]);
            let input = self.q4_mtp_input(mtp, &tokens[first + 1 - pos0..], &h);
            self.q4_mtp_block(mtp, &mut m.kv, &input, end - first, first);
            m.rows = end;
        }
        m.last.copy_from_slice(&res[res.len() - hcd..]);
    }

    /// The input of a block from the streams `res` of `n` tokens, and the
    /// logits of the weights its output is added to each stream with
    fn hc_mix(&self, h: &Hc<'_>, res: &[f32], n: usize) -> (Vec<f32>, Option<Vec<f32>>) {
        let c = &self.cfg;
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let (e, hc) = (c.n_embd, q.hc);
        let inv = 1.0 / hc as f32;
        // each stream normed with its own weights
        let mut xn = res.to_vec();
        xn.par_chunks_mut(e)
            .enumerate()
            .for_each(|(i, x)| ops::rms_norm(x, &h.norm[(i % hc) * e..][..e], c.eps));
        let input = Input::new(&xn, n);
        let mut lo = matmul_new(&h.down, &input);
        lo.iter_mut().for_each(|v| *v = ops::silu(*v * inv));
        let gate = matmul_new(&h.up, &Input::new(&lo, n));
        // the mean of the gated streams
        let mut mixed = vec![0.0f32; n * e];
        mixed.par_chunks_mut(e).enumerate().for_each(|(t, out)| {
            for s in 0..hc {
                let at = (t * hc + s) * e;
                for ((o, x), g) in out.iter_mut().zip(&xn[at..at + e]).zip(&gate[at..at + e]) {
                    *o += x * ops::sigmoid(*g);
                }
            }
            out.iter_mut().for_each(|o| *o *= inv);
        });
        let inject = h.inject.as_ref().map(|w| {
            let mut v = matmul_new(w, &input);
            v.iter_mut().for_each(|v| *v *= inv);
            v
        });
        (mixed, inject)
    }

    /// The positions each token of the pass attends to, after the indexer
    /// keys of the pass are cached and the blocks it completes pooled; None
    /// when every token sees few enough blocks to attend to all positions
    fn qsa_select(
        &self,
        ix: &Indexer<'_>,
        x: &[f32],
        n: usize,
        pos0: usize,
        idx: &mut Vec<f32>,
        pooled: &mut Vec<f32>,
    ) -> Option<Vec<Vec<usize>>> {
        let c = &self.cfg;
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let (d, kp) = (q.idx_dim, q.kpool);
        // drop the rows of rejected tokens, and the blocks they completed
        idx.truncate(pos0 * d);
        pooled.truncate(pos0 / kp * d);
        let input = Input::new(x, n);
        idx.extend_from_slice(&matmul_new(&ix.k, &input));
        // a block's pooled key: the mean of its raw keys, normed, rotated
        // to its first position
        let end = pos0 + n;
        for j in pooled.len() / d..end / kp {
            let mut row = vec![0.0f32; d];
            for p in j * kp..(j + 1) * kp {
                row.iter_mut()
                    .zip(&idx[p * d..(p + 1) * d])
                    .for_each(|(r, k)| *r += k);
            }
            row.iter_mut().for_each(|r| *r *= 1.0 / kp as f32);
            ops::rms_norm(&mut row, &ix.k_norm, c.eps);
            ops::rope_neox(&mut row, d, j * kp, &self.inv_freq);
            pooled.extend_from_slice(&row);
        }
        let n_top = q.top_k / kp;
        // the last token sees the most blocks
        if end / kp <= n_top {
            return None;
        }
        let mut qi = matmul_new(&ix.q, &input);
        ops::rms_norm(&mut qi, &ix.q_norm, c.eps);
        let qd = q.idx_heads * d;
        for (t, row) in qi.chunks_exact_mut(qd).enumerate() {
            ops::rope_neox(row, d, pos0 + t, &self.inv_freq);
        }
        let scale = 1.0 / (d as f32).sqrt();
        let pooled = &pooled[..];
        let mut sel = vec![Vec::new(); n];
        sel.par_iter_mut().enumerate().for_each(|(t, positions)| {
            let p = pos0 + t;
            let visible = (p + 1) / kp;
            if visible <= n_top {
                *positions = (0..=p).collect();
                return;
            }
            let qt = &qi[t * qd..(t + 1) * qd];
            // the rectified scores of the heads, summed
            let score: Vec<f32> = (0..visible)
                .map(|j| {
                    let k = &pooled[j * d..(j + 1) * d];
                    qt.chunks_exact(d)
                        .map(|qh| quant::dot_f32(qh, k).max(0.0) * scale)
                        .sum()
                })
                .collect();
            let mut top: Vec<usize> = (0..visible).collect();
            top.select_nth_unstable_by(n_top - 1, |&a, &b| {
                score[b].total_cmp(&score[a]).then(a.cmp(&b))
            });
            top.truncate(n_top);
            top.sort_unstable();
            positions.reserve(n_top * kp + kp);
            for j in top {
                positions.extend(j * kp..(j + 1) * kp);
            }
            // the incomplete block, its own position the last
            positions.extend(visible * kp..=p);
        });
        Some(sel)
    }

    /// Add the n-gram embeddings `emb` of `n` tokens to their streams `res`;
    /// with `saved`, keep the conv inputs of the pass to go back to any token
    #[allow(clippy::too_many_arguments)]
    fn ple_add(
        &self,
        p: &Ple<'_>,
        pc: &PleConfig,
        emb: &[f32],
        res: &mut [f32],
        n: usize,
        conv: &mut [f32],
        saved: Option<&mut Vec<f32>>,
    ) {
        let c = &self.cfg;
        let q = c.qwen4exp.as_ref().expect("a qwen4exp config");
        let (e, hc) = (c.n_embd, q.hc);
        let hcd = hc * e;
        let input = Input::new(emb, n);
        let mut key = matmul_new(&p.key, &input);
        let value = matmul_new(&p.value, &input);
        // per stream: the value gated by the stream's match with the key
        let inv_sqrt = 1.0 / (e as f32).sqrt();
        let mut gated = vec![0.0f32; n * hcd];
        let mut normed = vec![0.0f32; n * hcd];
        for t in 0..n {
            for s in 0..hc {
                let at = (t * hc + s) * e;
                let k = &mut key[at..at + e];
                ops::rms_norm(k, &p.norm_key[s * e..][..e], c.eps);
                let mut query = res[at..at + e].to_vec();
                ops::rms_norm(&mut query, &p.norm_query[s * e..][..e], c.eps);
                let sc = quant::dot_f32(k, &query) * inv_sqrt;
                let mag = sc.abs().max(1e-6).sqrt();
                let gate = ops::sigmoid(if sc > 0.0 {
                    mag
                } else if sc < 0.0 {
                    -mag
                } else {
                    0.0
                });
                let g = &mut gated[at..at + e];
                g.iter_mut()
                    .zip(&value[t * e..(t + 1) * e])
                    .for_each(|(g, v)| *g = v * gate);
                let nr = &mut normed[at..at + e];
                nr.copy_from_slice(g);
                ops::rms_norm(nr, &p.norm_conv[s * e..][..e], c.eps);
            }
        }
        // causal depthwise conv dilated by the n-gram size, over the history
        // and the pass's normed values, then silu
        let (hist, taps, dil) = (pc.hist(), pc.conv_kernel, pc.ngram);
        let mut rows = Vec::with_capacity((hist + n) * hcd);
        rows.extend_from_slice(conv);
        rows.extend_from_slice(&normed);
        let mut conv_out = vec![0.0f32; n * hcd];
        conv_out
            .par_chunks_mut(hcd)
            .enumerate()
            .for_each(|(t, out)| {
                for (ch, o) in out.iter_mut().enumerate() {
                    let w = &p.conv[ch * taps..(ch + 1) * taps];
                    let mut acc = 0.0;
                    for (k, wk) in w.iter().enumerate() {
                        acc += wk * rows[(hist + t - (taps - 1 - k) * dil) * hcd + ch];
                    }
                    *o = ops::silu(acc);
                }
            });
        conv.copy_from_slice(&rows[n * hcd..]);
        if let Some(saved) = saved {
            *saved = rows;
        }
        for ((r, g), co) in res.iter_mut().zip(&gated).zip(&conv_out) {
            *r += g + co;
        }
    }
}

/// Add the output `out` of a block, a row of `n_embd` per token, to each of
/// the `hc` streams of `res` with the weight `2 sigmoid(inject)` of the stream
fn hc_combine(res: &mut [f32], out: &[f32], inject: &[f32], n: usize, hc: usize) {
    let e = out.len() / n;
    res.par_chunks_mut(e).enumerate().for_each(|(i, r)| {
        let t = i / hc;
        let w = 2.0 * ops::sigmoid(inject[i]);
        quant::axpy(r, w, &out[t * e..(t + 1) * e]);
    });
}

/// The rows of the n-gram table of the tokens `pos0..pos0 + n` of the
/// sequence `seq`, `n_heads` per token: for each length from 2, the hash of
/// the token and its predecessors (`eos` from an `eos` back, and before the
/// sequence's start) picks a row of each head of that length
pub(crate) fn ngram_rows(p: &PleConfig, seq: &[TokenId], pos0: usize, n: usize) -> Vec<u32> {
    let nh = p.n_heads();
    let mut rows = Vec::with_capacity(n * nh);
    let mut ctx = vec![0u64; p.ngram];
    for pos in pos0..pos0 + n {
        ctx[0] = seq[pos] as u64;
        let mut cut = false;
        for (s, c) in ctx.iter_mut().enumerate().skip(1) {
            let t = (!cut && pos >= s).then(|| seq[pos - s] as u64);
            cut = cut || t.is_none_or(|t| t == p.eos);
            *c = if cut { p.eos } else { t.unwrap() };
        }
        for len in 2..=p.ngram {
            let mut mixed = ctx[0].wrapping_mul(p.multipliers[0]);
            for j in 1..len {
                mixed ^= ctx[j].wrapping_mul(p.multipliers[j]);
            }
            for g in 0..p.per_ngram {
                let h = (len - 2) * p.per_ngram + g;
                rows.push((mixed % p.vocab[h] + p.offsets[h]) as u32);
            }
        }
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ple() -> PleConfig {
        PleConfig {
            layer: 1,
            ngram: 3,
            per_ngram: 2,
            conv_kernel: 4,
            eos: 9,
            multipliers: vec![23703573157769, 20109073645365, 8052911324071],
            offsets: vec![0, 1000, 2000, 3000],
            vocab: vec![1000, 999, 998, 997],
            head_dim: 8,
        }
    }

    /// the hash of llama.cpp's `llm_graph_input_qwen4exp_ple::set_input`
    fn reference(p: &PleConfig, ctx: [u64; 3]) -> Vec<u32> {
        let m = &p.multipliers;
        let two = ctx[0].wrapping_mul(m[0]) ^ ctx[1].wrapping_mul(m[1]);
        let three = two ^ ctx[2].wrapping_mul(m[2]);
        vec![
            (two % p.vocab[0] + p.offsets[0]) as u32,
            (two % p.vocab[1] + p.offsets[1]) as u32,
            (three % p.vocab[2] + p.offsets[2]) as u32,
            (three % p.vocab[3] + p.offsets[3]) as u32,
        ]
    }

    #[test]
    fn ngrams_cut_at_eos_and_the_start() {
        let p = ple();
        let seq = [5, 6, 9, 7, 8];
        let rows = ngram_rows(&p, &seq, 0, seq.len());
        let want: Vec<u32> = [
            [5, 9, 9],
            [6, 5, 9],
            // the token's own eos doesn't cut its n-grams
            [9, 6, 5],
            [7, 9, 9],
            [8, 7, 9],
        ]
        .iter()
        .flat_map(|&c| reference(&p, c))
        .collect();
        assert_eq!(rows, want);
        // a later pass reads the predecessors from the sequence
        assert_eq!(ngram_rows(&p, &seq, 3, 2), want[12..]);
    }
}
