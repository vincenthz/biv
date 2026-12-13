//! The tensor table as nested structs: each `.` of a tensor name is a field
//! access, and a number an index, so `blk.3.attn_q.weight` is
//! `tensors.blk[3].attn_q.weight`.
//!
//! Every tensor is an `Option`, `None` when the file doesn't have it. A tensor
//! with no field here is kept in [`Tensors::extra`].

use core::ops::Index;

use super::TensorInfo;
use crate::prelude::*;

/// blocks past this index go to `extra`, not to a `Vec` of that length
const MAX_BLOCKS: usize = 1 << 16;

/// A node of the name tree: a struct of fields, a list of blocks, or a tensor
pub trait TensorField {
    /// Store `t` under `name`, the rest of its dotted name below this node
    /// (empty for a tensor itself). Gives `t` back when no field has that
    /// name, or the field already holds a tensor.
    fn set(&mut self, name: &str, t: TensorInfo) -> Result<(), TensorInfo>;
    /// The tensor stored under `name`
    fn get(&self, name: &str) -> Option<&TensorInfo>;
}

fn split(name: &str) -> (&str, &str) {
    name.split_once('.').unwrap_or((name, ""))
}

impl TensorField for Option<TensorInfo> {
    fn set(&mut self, name: &str, t: TensorInfo) -> Result<(), TensorInfo> {
        if !name.is_empty() || self.is_some() {
            return Err(t);
        }
        *self = Some(t);
        Ok(())
    }
    fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.as_ref().filter(|_| name.is_empty())
    }
}

/// `blk.<i>`: the number is the index, written without leading zeros
fn index(s: &str) -> Option<usize> {
    let canonical =
        !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) && (s == "0" || !s.starts_with('0'));
    s.parse().ok().filter(|_| canonical)
}

impl<T: TensorField + Default> TensorField for Vec<T> {
    fn set(&mut self, name: &str, t: TensorInfo) -> Result<(), TensorInfo> {
        let (head, rest) = split(name);
        let Some(i) = index(head).filter(|&i| i < MAX_BLOCKS) else {
            return Err(t);
        };
        if i >= self.len() {
            self.resize_with(i + 1, T::default);
        }
        self[i].set(rest, t)
    }
    fn get(&self, name: &str) -> Option<&TensorInfo> {
        let (head, rest) = split(name);
        self.as_slice().get(index(head)?)?.get(rest)
    }
}

/// A struct whose fields are the next component of the name, each one a
/// [`TensorField`]
macro_rules! node {
    ($(
        $(#[$m:meta])*
        pub struct $name:ident {
            $($(#[$fm:meta])* $field:ident: $ty:ty,)*
        }
    )*) => {$(
        $(#[$m])*
        #[derive(Debug, Clone, Default)]
        pub struct $name {
            $($(#[$fm])* pub $field: $ty,)*
        }

        impl TensorField for $name {
            fn set(&mut self, name: &str, t: TensorInfo) -> Result<(), TensorInfo> {
                let (head, rest) = split(name);
                match head {
                    $(stringify!($field) => self.$field.set(rest, t),)*
                    _ => Err(t),
                }
            }

            fn get(&self, name: &str) -> Option<&TensorInfo> {
                let (head, rest) = split(name);
                match head {
                    $(stringify!($field) => self.$field.get(rest),)*
                    _ => None,
                }
            }
        }
    )*};
}

type Tensor = Option<TensorInfo>;

node! {
    /// A linear map or a norm: `<name>.weight`, and `<name>.bias`
    pub struct Param {
        weight: Tensor,
        bias: Tensor,
    }

    /// The tensors of `blk.<i>`: an attention or a delta net layer
    pub struct Block {
        attn_norm: Param,
        /// the norm before the feed-forward: `post_attention_norm` in `qwen35`,
        /// `ffn_norm` in `flint`
        post_attention_norm: Param,
        ffn_norm: Param,
        ffn_gate: Param,
        ffn_up: Param,
        ffn_down: Param,

        /// mixture of experts: the router, `[n_embd, n_expert]`
        ffn_gate_inp: Param,
        /// a bias of the router's probabilities for the choice of the
        /// experts only, `exp_probs_b.bias`
        exp_probs_b: Param,
        /// the experts' matrices, `[cols, rows, n_expert]`; gate and up may
        /// be one, gate rows then up rows
        ffn_gate_exps: Param,
        ffn_up_exps: Param,
        ffn_gate_up_exps: Param,
        ffn_down_exps: Param,
        /// the shared expert, and the vector of its sigmoid gate
        ffn_gate_shexp: Param,
        ffn_up_shexp: Param,
        ffn_down_shexp: Param,
        ffn_gate_inp_shexp: Param,

        /// the queries; in `qwen35`, query and output gate, interleaved per head
        attn_q: Param,
        attn_k: Param,
        attn_v: Param,
        attn_output: Param,
        attn_q_norm: Param,
        attn_k_norm: Param,
        /// a logit per head added to the softmax of its scores, which no
        /// value goes with
        attn_sinks: Param,

        /// q, k, v projection of the delta net
        attn_qkv: Param,
        /// z: output gate of the delta net
        attn_gate: Param,
        /// `attn_qkv` rows then `attn_gate` rows, in one
        attn_qkv_gate: Param,
        ssm_conv1d: Param,
        ssm_dt: Param,
        /// `A_log`
        ssm_a: Tensor,
        ssm_beta: Param,
        ssm_alpha: Param,
        /// `ssm_beta` rows then `ssm_alpha` rows, in one
        ssm_beta_alpha: Param,
        ssm_norm: Param,
        ssm_out: Param,

        /// `inkling2_loop`: the attention's per-channel scales before the
        /// clip of the queries `[n_head][head_dim]` and of the relative
        /// position channels `[n_head][n_rel]`, the projections to the
        /// per-head sink logits and to the relative position channels, and
        /// the bias table `[distance][n_rel]` (`attn_gate` is the sigmoid
        /// output gate)
        attn_q_clip: Param,
        attn_rel_clip: Param,
        attn_sink_proj: Param,
        attn_rel: Param,
        attn_rel_bias: Param,
        /// `inkling2_loop`: taps of the short convs `[channel][tap]`, of the
        /// keys, values, attention output and feed-forward output, and the
        /// projections to the keys' and values' dynamic taps
        /// `[n_head_kv][tap]` (full attention layers)
        attn_k_conv: Param,
        attn_v_conv: Param,
        attn_post_conv: Param,
        ffn_post_conv: Param,
        attn_k_conv_proj: Param,
        attn_v_conv_proj: Param,
        /// `inkling2_loop`: the input norms of the queries, keys and values
        /// of the full attention layers (`attn_norm` for all three in the
        /// others)
        attn_q_inp_norm: Param,
        attn_k_inp_norm: Param,
        attn_v_inp_norm: Param,
        /// `inkling2_loop`: the depth mixes' queries, of the attention inputs
        /// `[n_q][n_embd]` and of the feed-forward input
        attn_res_query: Param,
        ffn_res_query: Param,
        /// `inkling2_loop`, looped layers: the message queries `[4][n_embd]`
        /// (queries, keys, values, feed-forward) and the controllers of each
        loop_msg_query: Param,
        loop_q_ctrl_down: Param,
        loop_q_ctrl_gain: Param,
        loop_q_ctrl_forget: Param,
        loop_k_ctrl_down: Param,
        loop_k_ctrl_gain: Param,
        loop_k_ctrl_forget: Param,
        loop_v_ctrl_down: Param,
        loop_v_ctrl_gain: Param,
        loop_v_ctrl_forget: Param,
        loop_ffn_ctrl_down: Param,
        loop_ffn_ctrl_gain: Param,
        loop_ffn_ctrl_forget: Param,

        /// `qwen4exp`: the hyper-connection mixers before the token mixer
        /// and before the feed-forward: the norm of the streams, the gate's
        /// bottleneck down and up, and the streams' write weights; down and
        /// inject may be one, `down_inject`, down rows then inject rows
        hc_attn_norm: Param,
        hc_attn_down: Param,
        hc_attn_up: Param,
        hc_attn_inject: Param,
        hc_attn_down_inject: Param,
        hc_ffn_norm: Param,
        hc_ffn_down: Param,
        hc_ffn_up: Param,
        hc_ffn_inject: Param,
        hc_ffn_down_inject: Param,
        /// `qwen4exp`: the n-gram embeddings' key and value projections, the
        /// norms of the key, the streams and the gated value, and the conv
        /// `[channel][tap]`
        ple_key: Param,
        ple_value: Param,
        ple_norm_key: Param,
        ple_norm_query: Param,
        ple_norm_conv: Param,
        ple_conv1d: Param,
        /// `qwen4exp`: the indexer of the sparse attention
        indexer: BlockIndexer,

        /// the MTP head on top of this layer
        nextn: Nextn,
    }

    pub struct BlockIndexer {
        q_proj: Param,
        k_proj: Param,
        q_norm: Param,
        k_norm: Param,
    }

    pub struct Nextn {
        enorm: Param,
        hnorm: Param,
        eh_proj: Param,
        shared_head_norm: Param,
        /// `qwen4exp`: the hyper-connection mixer before the output head
        hc_head_norm: Param,
        hc_head_down: Param,
        hc_head_up: Param,
    }
}

/// The root of the name tree
#[derive(Debug, Clone, Default)]
pub struct Tensors {
    pub token_embd: Param,
    /// the norm of the embeddings (`inkling2_loop`)
    pub token_embd_norm: Param,
    pub output_norm: Param,
    /// the query of the depth mix before the output norm (`inkling2_loop`)
    pub output_res_query: Param,
    pub output: Param,
    /// the hyper-connection mixer of the streams before the output head,
    /// which stands for the output norm (`qwen4exp`)
    pub output_hc_norm: Param,
    pub output_hc_down: Param,
    pub output_hc_up: Param,
    /// the n-gram embeddings' table, `[head_dim, rows]` (`qwen4exp`)
    pub per_layer_token_embd: Param,
    pub blk: Vec<Block>,
    /// tensors with no field, or a name already taken, in file order
    pub extra: Vec<TensorInfo>,
}

impl Tensors {
    /// Store `t` under its name, or in `extra`
    pub(crate) fn insert(&mut self, t: TensorInfo) {
        let name = t.name.clone();
        let (head, rest) = split(&name);
        let placed = match head {
            "token_embd" => self.token_embd.set(rest, t),
            "token_embd_norm" => self.token_embd_norm.set(rest, t),
            "output_norm" => self.output_norm.set(rest, t),
            "output_res_query" => self.output_res_query.set(rest, t),
            "output" => self.output.set(rest, t),
            "output_hc_norm" => self.output_hc_norm.set(rest, t),
            "output_hc_down" => self.output_hc_down.set(rest, t),
            "output_hc_up" => self.output_hc_up.set(rest, t),
            "per_layer_token_embd" => self.per_layer_token_embd.set(rest, t),
            "blk" => self.blk.set(rest, t),
            _ => Err(t),
        };
        if let Err(t) = placed {
            self.extra.push(t);
        }
    }

    /// The tensor named `name`, from its field or `extra`
    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        let (head, rest) = split(name);
        let field = match head {
            "token_embd" => self.token_embd.get(rest),
            "token_embd_norm" => self.token_embd_norm.get(rest),
            "output_norm" => self.output_norm.get(rest),
            "output_res_query" => self.output_res_query.get(rest),
            "output" => self.output.get(rest),
            "output_hc_norm" => self.output_hc_norm.get(rest),
            "output_hc_down" => self.output_hc_down.get(rest),
            "output_hc_up" => self.output_hc_up.get(rest),
            "per_layer_token_embd" => self.per_layer_token_embd.get(rest),
            "blk" => TensorField::get(&self.blk, rest),
            _ => None,
        };
        field.or_else(|| self.extra.iter().find(|t| t.name == name))
    }
}

/// `tensors[name]`, panicking when there's no such tensor
impl<K: AsRef<str> + ?Sized> Index<&K> for Tensors {
    type Output = TensorInfo;

    fn index(&self, name: &K) -> &TensorInfo {
        let name = name.as_ref();
        self.get(name).unwrap_or_else(|| panic!("no tensor {name}"))
    }
}

/// The tensor at a field path, or [`Error::MissingTensor`](crate::Error) with
/// its name: `tensor!(t, token_embd.weight)?`, `tensor!(t, blk[i].attn_q.weight)?`
macro_rules! tensor {
    ($t:expr, blk[$i:expr] $(. $p:ident)+) => {{
        let i: usize = $i;
        $t.blk
            .as_slice()
            .get(i)
            .and_then(|b| b $(. $p)+ .as_ref())
            .ok_or_else(|| {
                $crate::Error::MissingTensor(format!(
                    "blk.{i}{}",
                    concat!($(".", stringify!($p)),+)
                ))
            })
    }};
    ($t:expr, $($p:ident).+) => {
        $t.$($p).+.as_ref().ok_or_else(|| {
            $crate::Error::MissingTensor([$(stringify!($p)),+].join("."))
        })
    };
}
pub(crate) use tensor;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;

    fn info(name: &str) -> TensorInfo {
        TensorInfo {
            name: name.into(),
            dims: vec![4],
            ty: GgmlType::F32,
            shard: 0,
            offset: 0,
        }
    }

    #[test]
    fn names_to_fields() {
        let mut t = Tensors::default();
        for n in [
            "blk.2.attn_q.weight",
            "blk.0.ssm_a",
            "blk.1.nextn.eh_proj.weight",
            "output.weight",
            // no field, a non-canonical index, a duplicate
            "blk.0.attn_q.scale",
            "blk.01.attn_q.weight",
            "blk.2.attn_q.weight",
            "rope_freqs.weight",
        ] {
            t.insert(info(n));
        }
        assert_eq!(t.blk.len(), 3);
        assert!(t.blk[2].attn_q.weight.is_some());
        assert!(t.blk[0].ssm_a.is_some());
        assert!(t.blk[1].nextn.eh_proj.weight.is_some());
        assert!(t.output.weight.is_some() && t.token_embd.weight.is_none());
        let extra: Vec<_> = t.extra.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            extra,
            [
                "blk.0.attn_q.scale",
                "blk.01.attn_q.weight",
                "blk.2.attn_q.weight",
                "rope_freqs.weight"
            ]
        );
        assert_eq!(
            t["blk.1.nextn.eh_proj.weight"].name,
            "blk.1.nextn.eh_proj.weight"
        );
        assert_eq!(t["rope_freqs.weight"].name, "rope_freqs.weight");
        assert!(t.get("blk.5.attn_q.weight").is_none());
    }

    #[test]
    fn missing_tensor_names() {
        let t = Tensors::default();
        let name = |r: Result<&TensorInfo, crate::Error>| match r {
            Err(crate::Error::MissingTensor(n)) => n,
            _ => panic!(),
        };
        assert_eq!(name(tensor!(t, token_embd.weight)), "token_embd.weight");
        assert_eq!(name(tensor!(t, blk[7].ssm_a)), "blk.7.ssm_a");
        assert_eq!(
            name(tensor!(t, blk[3].nextn.eh_proj.weight)),
            "blk.3.nextn.eh_proj.weight"
        );
    }
}
