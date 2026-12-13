//! GGUF container reader: metadata key/values and tensors, over the bytes of
//! the file (typically a memory mapping, owned by the [`Gguf`]).
//!
//! The metadata is read into the nested structs of [`Metadata`], and the
//! tensor table into those of [`Tensors`], one level per component of the
//! dotted keys and names.
//!
//! Split files (`-00001-of-0000N.gguf`) are parsed together; tensor data of
//! each shard stays in its own buffer.

mod metadata;
mod tensors;

pub use metadata::*;
pub use tensors::*;

use crate::Error;
use crate::prelude::*;
use crate::quant::GgmlType;

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little endian
const DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match *self {
            Value::U8(v) => v as u64,
            Value::I8(v) => v as u64,
            Value::U16(v) => v as u64,
            Value::I16(v) => v as u64,
            Value::U32(v) => v as u64,
            Value::I32(v) => v as u64,
            Value::U64(v) => v,
            Value::I64(v) => v as u64,
            Value::Bool(v) => v as u64,
            _ => return None,
        })
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Value::F32(v) => Some(v),
            Value::F64(v) => Some(v as f32),
            _ => self.as_u64().map(|v| v as f32),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: `dims[0]` is the contiguous (row) dimension
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    shard: usize,
    /// absolute offset in the shard file
    offset: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }

    pub fn n_bytes(&self) -> usize {
        self.ty.row_size(self.n_elements() as usize)
    }
}

/// The bytes of one GGUF file
pub type Shard = Box<dyn AsRef<[u8]> + Send + Sync>;

pub struct Gguf {
    pub metadata: Metadata,
    /// the keys with no field in [`Metadata`], or a value of another type
    /// than their field's, in file order
    pub extra: Vec<(String, Value)>,
    pub tensors: Tensors,
    /// tensor names in file order
    pub tensor_order: Vec<String>,
    shards: Vec<Shard>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        if self.pos + n > self.buf.len() {
            return Err(Error::Truncated);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, Error> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String, Error> {
        let len = self.u64()? as usize;
        let bytes = self.take(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn value(&mut self, ty: u32) -> Result<Value, Error> {
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let elem_ty = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value(elem_ty)?);
                }
                Value::Array(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            _ => return Err(Error::UnknownValueType(ty)),
        })
    }

    /// Step over a value of type `ty` without building it
    fn skip(&mut self, ty: u32) -> Result<(), Error> {
        match ty {
            8 => {
                let len = self.u64()?;
                self.skip_bytes(len)
            }
            9 => {
                let elem_ty = self.u32()?;
                let n = self.u64()?;
                match fixed_size(elem_ty) {
                    Some(size) => self.skip_bytes(n.checked_mul(size).ok_or(Error::Truncated)?),
                    None => (0..n).try_for_each(|_| self.skip(elem_ty)),
                }
            }
            _ => self.skip_bytes(fixed_size(ty).ok_or(Error::UnknownValueType(ty))?),
        }
    }

    fn skip_bytes(&mut self, n: u64) -> Result<(), Error> {
        self.take(usize::try_from(n).map_err(|_| Error::Truncated)?)
            .map(|_| ())
    }

    /// The header, up to the key/values: their count, and the tensors'
    fn header(&mut self) -> Result<(u64, u64), Error> {
        if self.u32()? != GGUF_MAGIC {
            return Err(Error::BadMagic);
        }
        let version = self.u32()?;
        if version < 2 {
            return Err(Error::UnsupportedVersion(version));
        }
        let n_tensors = self.u64()?;
        let n_kv = self.u64()?;
        Ok((n_tensors, n_kv))
    }
}

/// The size of a value of type `ty`, for the types of a fixed size
fn fixed_size(ty: u32) -> Option<u64> {
    Some(match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return None,
    })
}

/// The metadata of a GGUF file, from its first bytes: up to the end of the
/// key/values, the tensor table and data are not needed. Only the keys
/// `keep` accepts are read, the values of the others are skipped over. The
/// keys with no field in [`Metadata`] are dropped.
pub fn read_metadata(buf: &[u8], keep: impl Fn(&str) -> bool) -> Result<Metadata, Error> {
    let mut c = Cursor { buf, pos: 0 };
    let (_, n_kv) = c.header()?;
    let mut metadata = Metadata::default();
    for _ in 0..n_kv {
        let key = c.string()?;
        let ty = c.u32()?;
        if keep(&key) && !metadata.contains(&key) {
            let _ = metadata.set(&key, c.value(ty)?);
        } else {
            c.skip(ty)?;
        }
    }
    Ok(metadata)
}

impl Gguf {
    /// Parse a GGUF from the contents of its shard files, in order
    pub fn from_shards(shards: Vec<Shard>) -> Result<Self, Error> {
        let mut gguf = Gguf {
            metadata: Metadata::default(),
            extra: Vec::new(),
            tensors: Tensors::default(),
            tensor_order: Vec::new(),
            shards: Vec::new(),
        };
        for (i, shard) in shards.into_iter().enumerate() {
            gguf.parse_shard(i, (*shard).as_ref())?;
            gguf.shards.push(shard);
        }
        Ok(gguf)
    }

    /// Attach a standalone MTP GGUF file (such as `mtp-Qwen4-35B-A3B-*.gguf`)
    /// to this model: its `blk.*` tensors are added (replacing an existing
    /// MTP block of the same index), while shared tensors like `token_embd`
    /// and `output` and the base model's metadata stay the base model's.
    pub fn add_mtp(&mut self, shard: Shard) -> Result<(), Error> {
        let shard_idx = self.shards.len();
        let buf = (*shard).as_ref();
        let mut c = Cursor { buf, pos: 0 };
        let (n_tensors, n_kv) = c.header()?;

        let mut alignment = DEFAULT_ALIGNMENT;
        let mut arch: Option<String> = None;
        for _ in 0..n_kv {
            let key = c.string()?;
            let ty = c.u32()?;
            match key.as_str() {
                "general.alignment" => {
                    if let Some(a) = c.value(ty)?.as_u64() {
                        alignment = a;
                    }
                }
                "general.architecture" => {
                    if let Some(s) = c.value(ty)?.as_str() {
                        arch = Some(String::from(s));
                    }
                }
                _ => c.skip(ty)?,
            }
        }
        if let (Some(base), Some(mtp)) = (&self.metadata.general.architecture, &arch)
            && base != mtp
        {
            return Err(Error::UnsupportedModel("MTP file architecture mismatch"));
        }

        let mut infos = Vec::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = c.string()?;
            let n_dims = c.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(c.u64()?);
            }
            let raw_ty = c.u32()?;
            let Some(ty) = GgmlType::from_u32(raw_ty) else {
                return Err(Error::UnknownTensorType {
                    tensor: name,
                    ty: raw_ty,
                });
            };
            let offset = c.u64()?;
            infos.push(TensorInfo {
                name,
                dims,
                ty,
                shard: shard_idx,
                offset,
            });
        }

        let data_start = (c.pos as u64).div_ceil(alignment) * alignment;
        for info in &mut infos {
            info.offset += data_start;
            if info.offset as usize + info.n_bytes() > buf.len() {
                return Err(Error::TensorOutOfBounds(info.name.clone()));
            }
        }

        let mut mtp_blocks = Vec::new();
        for info in &infos {
            if let Some(rest) = info.name.strip_prefix("blk.")
                && let Some((idx, tail)) = rest.split_once('.')
                && tail == "nextn.eh_proj.weight"
                && let Ok(i) = idx.parse::<usize>()
            {
                mtp_blocks.push(i);
            }
        }
        if mtp_blocks.is_empty() {
            return Err(Error::UnsupportedModel(
                "MTP file has no nextn.eh_proj.weight tensor",
            ));
        }
        for i in mtp_blocks {
            if self
                .tensors
                .blk
                .as_slice()
                .get(i)
                .is_some_and(|b| b.nextn.eh_proj.weight.is_some())
            {
                self.tensors.blk[i] = Block::default();
                let prefix = format!("blk.{i}.");
                self.tensor_order.retain(|n| !n.starts_with(&prefix));
                self.tensors.extra.retain(|t| !t.name.starts_with(&prefix));
            }
        }

        for info in infos {
            if !info.name.starts_with("blk.") || self.tensors.get(&info.name).is_some() {
                continue;
            }
            self.tensor_order.push(info.name.clone());
            self.tensors.insert(info);
        }
        self.shards.push(shard);
        Ok(())
    }

    fn parse_shard(&mut self, shard: usize, buf: &[u8]) -> Result<(), Error> {
        let mut c = Cursor { buf, pos: 0 };
        let (n_tensors, n_kv) = c.header()?;

        for _ in 0..n_kv {
            let key = c.string()?;
            let ty = c.u32()?;
            let value = c.value(ty)?;
            // split shards repeat `split.*` keys; the first shard holds the real metadata
            if self.contains(&key) {
                continue;
            }
            if let Err(value) = self.metadata.set(&key, value) {
                self.extra.push((key, value));
            }
        }

        let mut infos = Vec::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = c.string()?;
            let n_dims = c.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(c.u64()?);
            }
            let raw_ty = c.u32()?;
            let Some(ty) = GgmlType::from_u32(raw_ty) else {
                return Err(Error::UnknownTensorType {
                    tensor: name,
                    ty: raw_ty,
                });
            };
            let offset = c.u64()?;
            infos.push(TensorInfo {
                name,
                dims,
                ty,
                shard,
                offset,
            });
        }

        let alignment = self
            .metadata
            .general
            .alignment
            .map_or(DEFAULT_ALIGNMENT, u64::from);
        let data_start = (c.pos as u64).div_ceil(alignment) * alignment;

        for mut info in infos {
            info.offset += data_start;
            if info.offset as usize + info.n_bytes() > buf.len() {
                return Err(Error::TensorOutOfBounds(info.name));
            }
            self.tensor_order.push(info.name.clone());
            self.tensors.insert(info);
        }
        Ok(())
    }

    /// A hash of what makes the model what it is, without reading its
    /// weights whole: the metadata, each tensor's name, shape, type and
    /// offset, and its first bytes (two quantizations of the same model, or
    /// two fine-tunes of the same layout, differ there). FNV-1a, 64 bits.
    pub fn fingerprint(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut eat = |bytes: &[u8]| {
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
        };
        for (k, v) in self.entries() {
            eat(k.as_bytes());
            eat(format!("{v:?}").as_bytes());
        }
        for name in &self.tensor_order {
            let Some(info) = self.tensors.get(name) else {
                continue;
            };
            eat(name.as_bytes());
            for d in &info.dims {
                eat(&d.to_le_bytes());
            }
            eat(format!("{:?}", info.ty).as_bytes());
            eat(&info.offset.to_le_bytes());
            let data = self.data(info);
            eat(&data[..data.len().min(64)]);
        }
        h
    }

    /// Whether the file has `key`
    pub fn contains(&self, key: &str) -> bool {
        self.metadata.contains(key) || self.extra.iter().any(|(k, _)| k == key)
    }

    /// The value of `key`, from [`Metadata`] or `extra`
    pub fn get(&self, key: &str) -> Option<Value> {
        self.metadata.get(key).or_else(|| {
            self.extra
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.clone())
        })
    }

    /// Every key and its value: those of [`Metadata`], then `extra`
    pub fn entries(&self) -> Vec<(String, Value)> {
        let mut out = Vec::new();
        self.metadata
            .visit("", &mut |k, v| out.push((String::from(k), v)));
        out.extend(self.extra.iter().cloned());
        out
    }

    pub fn tensor(&self, name: &str) -> Option<(&TensorInfo, &[u8])> {
        let info = self.tensors.get(name)?;
        Some((info, self.data(info)))
    }

    /// The bytes of a tensor of this file
    pub fn data(&self, info: &TensorInfo) -> &[u8] {
        let start = info.offset as usize;
        &(*self.shards[info.shard]).as_ref()[start..start + info.n_bytes()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn make_gguf(arch: &str, block_count: u32, tensors: &[(&str, &[f32])]) -> Shard {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes()); // 2 kv pairs

        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, arch);

        push_str(&mut buf, &format!("{arch}.block_count"));
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&block_count.to_le_bytes());

        let mut offset = 0u64;
        for (name, vals) in tensors {
            push_str(&mut buf, name);
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&offset.to_le_bytes());
            offset += (vals.len() * 4) as u64;
        }
        let align = DEFAULT_ALIGNMENT as usize;
        let pad = (align - (buf.len() % align)) % align;
        buf.resize(buf.len() + pad, 0);
        for (_, vals) in tensors {
            for v in *vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        Box::new(buf)
    }

    #[test]
    fn add_mtp_attaches_and_overrides_without_duplicating_shared_tensors() {
        let base_shard = make_gguf(
            "qwen4exp",
            2,
            &[
                ("token_embd.weight", &[1.0, 2.0]),
                ("output.weight", &[3.0, 4.0]),
                ("blk.0.attn_q.weight", &[5.0]),
                ("blk.1.attn_q.weight", &[6.0]),
            ],
        );
        let mut g = Gguf::from_shards(vec![base_shard]).unwrap();
        let fp_base = g.fingerprint();

        let mtp1 = make_gguf(
            "qwen4exp",
            3,
            &[
                ("token_embd.weight", &[99.0, 99.0]),
                ("output.weight", &[99.0, 99.0]),
                ("blk.2.nextn.eh_proj.weight", &[10.0, 11.0]),
                ("blk.2.nextn.hc_head_norm.weight", &[12.0]),
            ],
        );
        g.add_mtp(mtp1).unwrap();
        assert_eq!(g.metadata.qwen4exp.block_count, Some(2));
        assert!(g.tensors.extra.is_empty());
        assert_eq!(g.tensor_order.len(), 6);
        // token_embd stays the base model's
        assert_eq!(g.data(g.tensors.get("token_embd.weight").unwrap()), &[1.0f32.to_le_bytes(), 2.0f32.to_le_bytes()].concat()[..]);
        assert!(g.tensors.blk[2].nextn.eh_proj.weight.is_some());
        assert!(g.tensors.blk[2].nextn.hc_head_norm.weight.is_some());
        assert_ne!(g.fingerprint(), fp_base);

        // overriding with another standalone MTP file replaces blk.2 cleanly
        let mtp2 = make_gguf(
            "qwen4exp",
            3,
            &[
                ("blk.2.nextn.eh_proj.weight", &[20.0, 21.0]),
                ("blk.2.nextn.hc_head_norm.weight", &[22.0]),
            ],
        );
        g.add_mtp(mtp2).unwrap();
        assert_eq!(g.tensor_order.len(), 6);
        assert!(g.tensors.extra.is_empty());
        let eh = g.tensors.blk[2].nextn.eh_proj.weight.as_ref().unwrap();
        assert_eq!(g.data(eh), &[20.0f32.to_le_bytes(), 21.0f32.to_le_bytes()].concat()[..]);
    }

    #[test]
    fn add_mtp_rejects_wrong_arch_or_non_mtp() {
        let base = make_gguf("qwen4exp", 2, &[("token_embd.weight", &[1.0])]);
        let mut g = Gguf::from_shards(vec![base]).unwrap();

        let wrong_arch = make_gguf("qwen35", 3, &[("blk.2.nextn.eh_proj.weight", &[1.0])]);
        assert!(g.add_mtp(wrong_arch).is_err());

        let no_mtp = make_gguf("qwen4exp", 2, &[("blk.0.attn_q.weight", &[1.0])]);
        assert!(g.add_mtp(no_mtp).is_err());
    }
}
