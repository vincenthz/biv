//! A sequence's state in parts that can be kept apart, and their bytes.
//!
//! A sequence's caches are of two kinds. Those of the layers that attend to
//! every position, and the MTP head's history, only grow: the rows of the
//! tokens `a..b` never change once processed, so they can be copied out
//! ([`Rows`]) as the conversation goes and put back in order. The others
//! (the recurrent states of the delta net layers, the rows a sliding window
//! still sees, the MTP head's last hidden state) are rewritten by each
//! token: they are copied out whole at a point of the sequence
//! ([`Checkpoint`]). The rows `0..n` and a checkpoint at `n` are the state
//! after `n` tokens: see [`crate::chat::Chat::restore_state`].
//!
//! Both are in the layout of the backend that made them (Metal's caches are
//! f16, the CPU's f32), and are checked against the session they go to by
//! their [`crate::engine::Engine::state_id`] and sizes.
//!
//! A record's bytes, all little-endian: a fixed prefix of [`PREFIX`]
//! bytes, the rest of the header, then the data.
//!
//! | offset | bytes | field |
//! |---|---|---|
//! | 0 | 4 | `BIVS` |
//! | 4 | 1 | version: 1 |
//! | 5 | 1 | kind: 0 for [`Rows`], 1 for [`Checkpoint`] |
//! | 6 | 1 | 1 when it has the MTP head's parts, else 0 |
//! | 7 | 1 | 0 |
//! | 8 | 4 | bytes of the header, the prefix included |
//! | 12 | 8 | bytes of the data |
//! | 20 | 8 | rows: the first token; a checkpoint: the tokens before it |
//! | 28 | 8 | rows: the token after the last; a checkpoint: a hash of its tokens |
//! | 36 | 2 | bytes of the state id |
//! | 38 | | the state id (UTF-8) |
//! | | 4 | parts |
//! | | 8 each | bytes of each part |
//!
//! The data follows: the parts one after the other, and nothing after them.

use crate::Error;
use crate::prelude::*;

const MAGIC: [u8; 4] = *b"BIVS";
const VERSION: u8 = 1;
/// Bytes of a record before what [`record_size`] needs to know the rest
pub const PREFIX: usize = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Rows,
    Checkpoint,
}

/// What rows and checkpoints share: parts of bytes, one after the other
#[derive(Debug, Clone, PartialEq, Eq)]
struct Record {
    kind: Kind,
    /// [`crate::engine::Engine::state_id`] of the engine that made it
    id: String,
    a: u64,
    b: u64,
    /// with the MTP head's parts
    mtp: bool,
    /// bytes of each part
    parts: Vec<usize>,
    data: Vec<u8>,
}

impl Record {
    fn header(&self) -> Vec<u8> {
        let len = PREFIX + 16 + 2 + self.id.len() + 4 + 8 * self.parts.len();
        let mut out = Vec::with_capacity(len);
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&[
            VERSION,
            match self.kind {
                Kind::Rows => 0,
                Kind::Checkpoint => 1,
            },
            self.mtp as u8,
            0,
        ]);
        out.extend_from_slice(&(len as u32).to_le_bytes());
        out.extend_from_slice(&(self.data.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.a.to_le_bytes());
        out.extend_from_slice(&self.b.to_le_bytes());
        out.extend_from_slice(&(self.id.len() as u16).to_le_bytes());
        out.extend_from_slice(self.id.as_bytes());
        out.extend_from_slice(&(self.parts.len() as u32).to_le_bytes());
        for &p in &self.parts {
            out.extend_from_slice(&(p as u64).to_le_bytes());
        }
        debug_assert_eq!(out.len(), len);
        out
    }

    /// The part `i`
    #[cfg(test)]
    fn part(&self, i: usize) -> &[u8] {
        let start: usize = self.parts[..i].iter().sum();
        &self.data[start..start + self.parts[i]]
    }
}

/// Builds a record's data part by part
pub(crate) struct Parts {
    parts: Vec<usize>,
    data: Vec<u8>,
}

impl Parts {
    /// Room for `bytes` of parts, allocated up front
    pub(crate) fn with_capacity(bytes: usize) -> Result<Self, Error> {
        let mut data = Vec::new();
        data.try_reserve_exact(bytes)
            .map_err(|_| Error::OutOfMemory { bytes })?;
        Ok(Parts {
            parts: Vec::new(),
            data,
        })
    }

    /// A part, its bytes appended by `fill`
    pub(crate) fn push(&mut self, fill: impl FnOnce(&mut Vec<u8>)) {
        let start = self.data.len();
        fill(&mut self.data);
        self.parts.push(self.data.len() - start);
    }

    /// A part of f32, as their bytes
    pub(crate) fn push_f32(&mut self, v: &[f32]) {
        self.push(|d| {
            for x in v {
                d.extend_from_slice(&x.to_le_bytes());
            }
        })
    }
}

/// Reads a record's parts in order, see [`Rows::reader`]
pub(crate) struct PartReader<'a> {
    rec: &'a Record,
    next: usize,
    at: usize,
}

impl<'a> PartReader<'a> {
    /// The next part, which must be `len` bytes
    pub(crate) fn next(&mut self, len: usize) -> Result<&'a [u8], Error> {
        let Some(&n) = self.rec.parts.get(self.next) else {
            return Err(Error::Snapshot("fewer parts than the session's layers"));
        };
        if n != len {
            return Err(Error::Snapshot("a part of another size than the session's"));
        }
        let part = &self.rec.data[self.at..self.at + n];
        self.next += 1;
        self.at += n;
        Ok(part)
    }

    /// The next part as f32, into `out` (its length is the part's)
    pub(crate) fn next_f32(&mut self, out: &mut [f32]) -> Result<(), Error> {
        let part = self.next(4 * out.len())?;
        for (x, b) in out.iter_mut().zip(part.chunks_exact(4)) {
            *x = f32::from_le_bytes(b.try_into().expect("4 bytes"));
        }
        Ok(())
    }

    /// Every part read
    pub(crate) fn done(&self) -> Result<(), Error> {
        if self.next == self.rec.parts.len() {
            Ok(())
        } else {
            Err(Error::Snapshot("more parts than the session's layers"))
        }
    }
}

/// The rows of tokens `from..to` of a sequence's caches that only grow: the
/// layers attending to every position, then the MTP head's history (whose
/// rows lag one behind: `from - 1..to - 1`, from 0). See the module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rows(Record);

/// What else a sequence's state holds after its first tokens: the
/// recurrent states, the rows the sliding windows see, the MTP head's last
/// hidden state. See the module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Checkpoint(Record);

/// The MTP head's history rows of the tokens `from..to`
pub(crate) fn mtp_rows(from: usize, to: usize) -> (usize, usize) {
    (from.saturating_sub(1), to.saturating_sub(1))
}

impl Rows {
    pub(crate) fn new(from: usize, to: usize, mtp: bool, parts: Parts) -> Self {
        Rows(Record {
            kind: Kind::Rows,
            id: String::new(),
            a: from as u64,
            b: to as u64,
            mtp,
            parts: parts.parts,
            data: parts.data,
        })
    }

    /// The first token
    pub fn from(&self) -> usize {
        self.0.a as usize
    }

    /// The token after the last
    pub fn to(&self) -> usize {
        self.0.b as usize
    }

    /// Whether it has the MTP head's history
    pub fn has_mtp(&self) -> bool {
        self.0.mtp
    }

    /// The [`crate::engine::Engine::state_id`] of the engine that made it
    pub fn id(&self) -> &str {
        &self.0.id
    }

    pub(crate) fn set_id(&mut self, id: &str) {
        self.0.id = id.into();
    }

    /// Bytes of its data
    pub fn bytes(&self) -> usize {
        self.0.data.len()
    }

    /// The record's header, which its [`Rows::data`] follows
    pub fn header(&self) -> Vec<u8> {
        self.0.header()
    }

    pub fn data(&self) -> &[u8] {
        &self.0.data
    }

    pub(crate) fn reader(&self) -> PartReader<'_> {
        PartReader {
            rec: &self.0,
            next: 0,
            at: 0,
        }
    }

    /// The part `i`
    #[cfg(test)]
    pub(crate) fn part(&self, i: usize) -> &[u8] {
        self.0.part(i)
    }
}

impl Checkpoint {
    pub(crate) fn new(n_past: usize, mtp: bool, parts: Parts) -> Self {
        Checkpoint(Record {
            kind: Kind::Checkpoint,
            id: String::new(),
            a: n_past as u64,
            b: 0,
            mtp,
            parts: parts.parts,
            data: parts.data,
        })
    }

    /// The tokens before it
    pub fn n_past(&self) -> usize {
        self.0.a as usize
    }

    /// Whether it has the MTP head's last hidden state
    pub fn has_mtp(&self) -> bool {
        self.0.mtp
    }

    /// The hash of its tokens, see [`tokens_hash`]
    pub fn tokens_hash(&self) -> u64 {
        self.0.b
    }

    pub(crate) fn set_tokens_hash(&mut self, h: u64) {
        self.0.b = h;
    }

    /// The [`crate::engine::Engine::state_id`] of the engine that made it
    pub fn id(&self) -> &str {
        &self.0.id
    }

    pub(crate) fn set_id(&mut self, id: &str) {
        self.0.id = id.into();
    }

    pub fn bytes(&self) -> usize {
        self.0.data.len()
    }

    /// The record's header, which its [`Checkpoint::data`] follows
    pub fn header(&self) -> Vec<u8> {
        self.0.header()
    }

    pub fn data(&self) -> &[u8] {
        &self.0.data
    }

    pub(crate) fn reader(&self) -> PartReader<'_> {
        PartReader {
            rec: &self.0,
            next: 0,
            at: 0,
        }
    }
}

/// A record read back: rows or a checkpoint
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateRecord {
    Rows(Rows),
    Checkpoint(Checkpoint),
}

/// The bytes of the header (the prefix included) and of the data of the
/// record whose first [`PREFIX`] bytes are `prefix`
pub fn record_size(prefix: &[u8; PREFIX]) -> Result<(usize, usize), Error> {
    if prefix[..4] != MAGIC {
        return Err(Error::Snapshot("not a state record"));
    }
    if prefix[4] != VERSION {
        return Err(Error::Snapshot("a state record of another version"));
    }
    let header = u32::from_le_bytes(prefix[8..12].try_into().expect("4 bytes")) as usize;
    let data = u64::from_le_bytes(prefix[12..20].try_into().expect("8 bytes"));
    if header < PREFIX + 16 + 2 + 4 {
        return Err(Error::Snapshot("a state record's header too short"));
    }
    Ok((
        header,
        usize::try_from(data).map_err(|_| Error::Snapshot("a state record too large"))?,
    ))
}

/// What a record is, from its header alone: see [`peek`]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Peek {
    Rows { from: usize, to: usize },
    Checkpoint { n_past: usize },
}

/// What the record of `header` (whole, of the size [`record_size`] says)
/// is, without its data
pub fn peek(header: &[u8]) -> Result<Peek, Error> {
    let (rec, _) = parse_header(header)?;
    Ok(match rec.kind {
        Kind::Rows => Peek::Rows {
            from: rec.a as usize,
            to: rec.b as usize,
        },
        Kind::Checkpoint => Peek::Checkpoint {
            n_past: rec.a as usize,
        },
    })
}

/// A record's header, its data left empty, and the bytes of its data
fn parse_header(header: &[u8]) -> Result<(Record, usize), Error> {
    let bad = Error::Snapshot("a state record's header doesn't hold together");
    let prefix: &[u8; PREFIX] = header
        .first_chunk()
        .ok_or(Error::Snapshot("a state record's header too short"))?;
    let (len, data_len) = record_size(prefix)?;
    if len != header.len() || header[7] != 0 {
        return Err(bad);
    }
    let kind = match header[5] {
        0 => Kind::Rows,
        1 => Kind::Checkpoint,
        _ => return Err(Error::Snapshot("a state record of an unknown kind")),
    };
    let mtp = match header[6] {
        0 => false,
        1 => true,
        _ => return Err(bad),
    };
    let mut b = &header[PREFIX..];
    let u64_ = |b: &mut &[u8]| -> Result<u64, Error> {
        let (h, rest) = b
            .split_first_chunk::<8>()
            .ok_or(Error::Snapshot("a state record's header too short"))?;
        *b = rest;
        Ok(u64::from_le_bytes(*h))
    };
    let (a, bb) = (u64_(&mut b)?, u64_(&mut b)?);
    let (n, rest) = b
        .split_first_chunk::<2>()
        .ok_or(Error::Snapshot("truncated"))?;
    let n = u16::from_le_bytes(*n) as usize;
    if rest.len() < n {
        return Err(bad);
    }
    let id = core::str::from_utf8(&rest[..n])
        .map_err(|_| Error::Snapshot("a state id not UTF-8"))?
        .to_string();
    b = &rest[n..];
    let (n, rest) = b
        .split_first_chunk::<4>()
        .ok_or(Error::Snapshot("truncated"))?;
    let n = u32::from_le_bytes(*n) as usize;
    if rest.len() != 8 * n {
        return Err(bad);
    }
    let parts: Vec<usize> = rest
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().expect("8 bytes")) as usize)
        .collect();
    if parts.iter().try_fold(0usize, |s, &p| s.checked_add(p)) != Some(data_len) {
        return Err(bad);
    }
    if kind == Kind::Rows && a > bb {
        return Err(bad);
    }
    let rec = Record {
        kind,
        id,
        a,
        b: bb,
        mtp,
        parts,
        data: Vec::new(),
    };
    Ok((rec, data_len))
}

impl StateRecord {
    /// A record from its whole header (of the size [`record_size`] says)
    /// and its data
    pub fn from_parts(header: &[u8], data: Vec<u8>) -> Result<Self, Error> {
        let (mut rec, data_len) = parse_header(header)?;
        if data_len != data.len() {
            return Err(Error::Snapshot(
                "a state record's data of another size than its header says",
            ));
        }
        rec.data = data;
        Ok(match rec.kind {
            Kind::Rows => StateRecord::Rows(Rows(rec)),
            Kind::Checkpoint => StateRecord::Checkpoint(Checkpoint(rec)),
        })
    }
}

/// A hash of `tokens` (FNV-1a over their ids, little-endian), to tell
/// whether a checkpoint was taken after them
pub fn tokens_hash(tokens: &[crate::tokenizer::TokenId]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows() -> Rows {
        let mut p = Parts::with_capacity(16).unwrap();
        p.push(|d| d.extend_from_slice(&[1, 2, 3]));
        p.push_f32(&[1.5, -2.0]);
        p.push(|_| {});
        let mut r = Rows::new(4, 9, true, p);
        r.set_id("metal f16 0123");
        r
    }

    fn read(header: &[u8], data: &[u8]) -> Result<StateRecord, Error> {
        StateRecord::from_parts(header, data.to_vec())
    }

    #[test]
    fn round_trip() {
        let r = rows();
        let h = r.header();
        let (hl, dl) = record_size(h[..PREFIX].try_into().unwrap()).unwrap();
        assert_eq!((hl, dl), (h.len(), 11));
        let StateRecord::Rows(back) = read(&h, r.data()).unwrap() else {
            panic!("rows");
        };
        assert_eq!(back, r);
        assert_eq!(peek(&h).unwrap(), Peek::Rows { from: 4, to: 9 });
        assert_eq!((back.from(), back.to(), back.has_mtp()), (4, 9, true));
        assert_eq!(back.id(), "metal f16 0123");
        assert_eq!(back.part(0), &[1, 2, 3]);
        let mut rd = back.reader();
        rd.next(3).unwrap();
        let mut f = [0.0; 2];
        rd.next_f32(&mut f).unwrap();
        assert_eq!(f, [1.5, -2.0]);
        assert!(rd.done().is_err());
        rd.next(0).unwrap();
        rd.done().unwrap();

        let mut p = Parts::with_capacity(4).unwrap();
        p.push(|d| d.extend_from_slice(&[9; 4]));
        let mut c = Checkpoint::new(9, false, p);
        c.set_tokens_hash(tokens_hash(&[1, 2, 3]));
        let StateRecord::Checkpoint(back) = read(&c.header(), c.data()).unwrap() else {
            panic!("a checkpoint");
        };
        assert_eq!(back, c);
        assert_eq!(peek(&c.header()).unwrap(), Peek::Checkpoint { n_past: 9 });
        assert_eq!(back.tokens_hash(), tokens_hash(&[1, 2, 3]));
        assert_ne!(tokens_hash(&[1, 2, 3]), tokens_hash(&[1, 2]));
    }

    #[test]
    fn refused() {
        let r = rows();
        let h = r.header();
        // cut short, or with another size
        assert!(read(&h, &r.data()[..10]).is_err());
        assert!(read(&h[..h.len() - 1], r.data()).is_err());
        let mut bad = h.clone();
        bad[0] = b'X';
        assert!(read(&bad, r.data()).is_err());
        let mut bad = h.clone();
        bad[4] = 2;
        assert!(record_size(bad[..PREFIX].try_into().unwrap()).is_err());
        // a part's size past the data
        let mut bad = h.clone();
        let n = bad.len();
        bad[n - 8] = 200;
        assert!(read(&bad, r.data()).is_err());
        // the rows' bounds backwards
        let mut bad = h;
        bad[20] = 10;
        assert!(read(&bad, r.data()).is_err());
    }
}
