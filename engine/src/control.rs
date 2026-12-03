//! Control vectors: a direction per layer, applied to the residual stream
//! after the layer's feed-forward write, as llama.cpp's `--control-vector`
//! (`llama_adapter_cvec`) and its projection-mode extension do.
//!
//! The vector is read from `controlvector` GGUFs: their `direction.<l>`
//! tensors, each times its file's scale, summed over the files. Layer 0
//! has none. For each layer `l` of the range, with `d` its direction:
//! - add: `h += d`, llama.cpp's stock control vector
//! - project: `h -= |d| (h . v) v`, `v = d / |d|`: `|d| = 1` removes the
//!   component of the stream along `v`, as an abliteration does
//!
//! On a model of parallel residual streams (`qwen4exp`) every stream is
//! steered.

use crate::Error;
use crate::gguf::Gguf;
use crate::par::*;
use crate::prelude::*;
use crate::quant::{self, GgmlType};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlMode {
    Add,
    Project,
}

/// The directions of a control vector, per layer
#[derive(Clone, Debug)]
pub struct ControlVector {
    pub mode: ControlMode,
    /// the steered layers, inclusive
    pub first: usize,
    pub last: usize,
    n_embd: usize,
    /// per layer, `[n_embd]`: the direction (add), the unit direction
    /// (project); empty for a layer not steered
    dir: Vec<Vec<f32>>,
    /// per layer, project: the norm of its direction
    scale: Vec<f32>,
}

impl ControlVector {
    /// The vector of `files` (each with its scale) for a model of `n_layer`
    /// layers of `n_embd`, steering the layers of `range` (default: all but
    /// the first) that have a direction
    pub fn from_ggufs(
        files: &[(&Gguf, f32)],
        n_layer: usize,
        n_embd: usize,
        mode: ControlMode,
        range: Option<(usize, usize)>,
    ) -> Result<Self, Error> {
        let bad = Error::UnsupportedModel;
        let mut sum = vec![Vec::<f32>::new(); n_layer];
        for &(g, s) in files {
            if g.metadata.general.architecture.as_deref() != Some("controlvector") {
                return Err(bad(
                    "not a control vector GGUF (architecture not controlvector)",
                ));
            }
            let mut found = 0;
            for t in g.tensors.extra.iter() {
                let Some(l) = t.name.strip_prefix("direction.") else {
                    continue;
                };
                let Ok(l) = l.parse::<usize>() else {
                    continue;
                };
                // layer 0 has none; those past the model are ignored, as in llama.cpp
                if l == 0 || l >= n_layer {
                    continue;
                }
                if t.n_elements() as usize != n_embd || t.ty != GgmlType::F32 {
                    return Err(Error::TensorShape {
                        tensor: t.name.clone(),
                        dims: t.dims.clone(),
                        expected: vec![n_embd as u64],
                    });
                }
                let mut d = vec![0.0f32; n_embd];
                quant::dequantize_row(t.ty, g.data(t), &mut d);
                let acc = &mut sum[l];
                if acc.is_empty() {
                    acc.resize(n_embd, 0.0);
                }
                acc.iter_mut().zip(&d).for_each(|(a, d)| *a += s * d);
                found += 1;
            }
            if found == 0 {
                return Err(bad("a control vector with no direction.<layer> tensors"));
            }
        }
        let (first, last) = range.unwrap_or((1, n_layer - 1));
        let (first, last) = (first.max(1), last.min(n_layer - 1));
        let mut dir = vec![Vec::new(); n_layer];
        let mut scale = vec![0.0f32; n_layer];
        for l in first..=last {
            let d = core::mem::take(&mut sum[l]);
            if d.is_empty() {
                continue;
            }
            match mode {
                ControlMode::Add => (dir[l], scale[l]) = (d, 1.0),
                ControlMode::Project => {
                    let norm = d.iter().map(|&v| v as f64 * v as f64).sum::<f64>().sqrt();
                    if norm <= 0.0 {
                        continue;
                    }
                    scale[l] = norm as f32;
                    dir[l] = d.iter().map(|&v| (v as f64 / norm) as f32).collect();
                }
            }
        }
        if dir.iter().all(Vec::is_empty) {
            return Err(bad(
                "the control vector has no direction in its layer range",
            ));
        }
        Ok(ControlVector {
            mode,
            first,
            last,
            n_embd,
            dir,
            scale,
        })
    }

    /// The direction of layer `l` (unit, for project) and its scale, if
    /// it is steered
    pub(crate) fn layer(&self, l: usize) -> Option<(&[f32], f32)> {
        let d = self.dir.get(l).filter(|d| !d.is_empty())?;
        Some((d, self.scale[l]))
    }

    /// Layers steered
    pub fn steered(&self) -> usize {
        self.dir.iter().filter(|d| !d.is_empty()).count()
    }

    /// Steer the rows of `n_embd` floats of `h` (every stream of every
    /// token) after layer `layer`
    pub(crate) fn apply(&self, layer: usize, h: &mut [f32]) {
        let Some(d) = self.dir.get(layer).filter(|d| !d.is_empty()) else {
            return;
        };
        let s = self.scale[layer];
        h.par_chunks_mut(self.n_embd)
            .for_each(|row| match self.mode {
                ControlMode::Add => row.iter_mut().zip(d).for_each(|(h, d)| *h += d),
                ControlMode::Project => {
                    let p = quant::dot_f32(row, d);
                    quant::axpy(row, -s * p, d);
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cv(mode: ControlMode, d: Vec<f32>) -> ControlVector {
        let norm = d.iter().map(|v| v * v).sum::<f32>().sqrt();
        let (dir, scale) = match mode {
            ControlMode::Add => (d, 1.0),
            ControlMode::Project => (d.iter().map(|v| v / norm).collect(), norm),
        };
        ControlVector {
            mode,
            first: 1,
            last: 1,
            n_embd: 4,
            dir: vec![Vec::new(), dir],
            scale: vec![0.0, scale],
        }
    }

    #[test]
    fn project_removes_the_component_at_scale_one() {
        // a unit direction: the streams lose their component along it
        let c = cv(ControlMode::Project, vec![0.6, 0.8, 0.0, 0.0]);
        let mut h = vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 0.0, 2.0];
        c.apply(1, &mut h);
        for row in h.chunks(4) {
            assert!((0.6 * row[0] + 0.8 * row[1]).abs() < 1e-6);
        }
        assert_eq!(&h[2..4], &[3.0, 4.0]);
        // layer 0 and the layers past the range are left alone
        let mut g = vec![1.0, 2.0, 3.0, 4.0];
        c.apply(0, &mut g);
        c.apply(2, &mut g);
        assert_eq!(g, [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn project_scales_by_the_norm_and_add_adds() {
        // |d| = 2: the component is reflected
        let c = cv(ControlMode::Project, vec![2.0, 0.0, 0.0, 0.0]);
        let mut h = vec![3.0, 1.0, 1.0, 1.0];
        c.apply(1, &mut h);
        assert_eq!(h, [-3.0, 1.0, 1.0, 1.0]);
        let c = cv(ControlMode::Add, vec![1.0, -1.0, 0.0, 0.5]);
        let mut h = vec![3.0, 1.0, 1.0, 1.0];
        c.apply(1, &mut h);
        assert_eq!(h, [4.0, 0.0, 1.0, 1.5]);
    }
}
