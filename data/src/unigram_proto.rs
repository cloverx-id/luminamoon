//! Pure-Rust SentencePiece `.model` (Proto2 wire format) parser and serializer.

use crate::error::{DataLoaderError, Result};

const MAX_PROTO_DEPTH: usize = 16;
pub(crate) const METASPACE: char = '\u{2581}';

/// SentencePiece `ModelProto.SentencePiece.Type` enum values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PieceType {
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
}

impl PieceType {
    pub fn from_proto(v: i32) -> Self {
        match v {
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            _ => Self::Normal,
        }
    }
}

/// Configuration for SentencePiece / Unigram LM normalization and encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnigramConfig {
    pub add_dummy_prefix: bool,
    pub remove_extra_whitespaces: bool,
    pub escape_whitespaces: bool,
    pub lowercase: bool,
    pub byte_fallback: bool,
    pub split_digits: bool,
    pub unk_id: Option<u32>,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    pub pad_id: Option<u32>,
}

impl Default for UnigramConfig {
    fn default() -> Self {
        Self {
            add_dummy_prefix: true,
            remove_extra_whitespaces: false,
            escape_whitespaces: true,
            lowercase: false,
            byte_fallback: true,
            split_digits: true,
            unk_id: Some(0),
            bos_id: None,
            eos_id: None,
            pad_id: None,
        }
    }
}

/// Parsed vocabulary entry `(piece, score, piece_type)`.
#[derive(Clone, Debug)]
pub struct UnigramPiece {
    pub piece: String,
    pub score: f64,
    pub kind: PieceType,
}

/// Parsed Unigram model ready for `UnigramTokenizer::from_parsed`.
pub struct ParsedUnigramModel {
    pub pieces: Vec<UnigramPiece>,
    pub cfg: UnigramConfig,
}

/// Parses `<0xXX>` hex byte-fallback token strings (e.g. `"<0xE3>"` -> `Some(0xE3)`).
#[inline]
pub(crate) fn parse_hex_byte_piece(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    if b.len() == 6 && b[0] == b'<' && b[1] == b'0' && b[2] == b'x' && b[5] == b'>' {
        let hi = hex_nibble(b[3])?;
        let lo = hex_nibble(b[4])?;
        return Some((hi << 4) | lo);
    }
    None
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Proto2 Wire Helpers (bounded varints, zero-overflow slicing, depth guard)
// ---------------------------------------------------------------------------
fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    for i in 0..10 {
        let b = *buf
            .get(*pos)
            .ok_or_else(|| DataLoaderError::InvalidConfig("Truncated protobuf varint".into()))?;
        *pos += 1;
        if i == 9 && b > 1 {
            return Err(DataLoaderError::InvalidConfig(
                "Overflowing protobuf varint".into(),
            ));
        }
        val |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
    Err(DataLoaderError::InvalidConfig(
        "Protobuf varint exceeded 10 bytes".into(),
    ))
}

fn read_bytes<'a>(buf: &'a [u8], pos: &mut usize) -> Result<&'a [u8]> {
    let raw_len = read_varint(buf, pos)?;
    let len = usize::try_from(raw_len)
        .map_err(|_| DataLoaderError::InvalidConfig("Protobuf length overflow".into()))?;
    let rem = buf
        .get(*pos..)
        .ok_or_else(|| DataLoaderError::InvalidConfig("Protobuf offset out of bounds".into()))?;
    let slice = rem
        .get(..len)
        .ok_or_else(|| DataLoaderError::InvalidConfig("Truncated protobuf field".into()))?;
    *pos += len;
    Ok(slice)
}

fn skip_field(buf: &[u8], pos: &mut usize, wire_type: u64) -> Result<()> {
    match wire_type {
        0 => {
            let _ = read_varint(buf, pos)?;
            Ok(())
        }
        1 => {
            if buf.get(*pos..).and_then(|r| r.get(..8)).is_none() {
                return Err(DataLoaderError::InvalidConfig(
                    "Truncated protobuf fixed64".into(),
                ));
            }
            *pos += 8;
            Ok(())
        }
        2 => {
            let _ = read_bytes(buf, pos)?;
            Ok(())
        }
        5 => {
            if buf.get(*pos..).and_then(|r| r.get(..4)).is_none() {
                return Err(DataLoaderError::InvalidConfig(
                    "Truncated protobuf fixed32".into(),
                ));
            }
            *pos += 4;
            Ok(())
        }
        _ => Err(DataLoaderError::InvalidConfig(format!(
            "Unsupported protobuf wire type {wire_type}"
        ))),
    }
}

fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
            out.push(b);
        } else {
            out.push(b);
            break;
        }
    }
}

fn write_tag(out: &mut Vec<u8>, field: u32, wire_type: u32) {
    write_varint(out, ((field as u64) << 3) | (wire_type as u64));
}

fn write_len_delimited(out: &mut Vec<u8>, field: u32, payload: &[u8]) {
    write_tag(out, field, 2);
    write_varint(out, payload.len() as u64);
    out.extend_from_slice(payload);
}

fn parse_sentence_piece_msg(buf: &[u8], depth: usize) -> Result<UnigramPiece> {
    if depth > MAX_PROTO_DEPTH {
        return Err(DataLoaderError::InvalidConfig(
            "Protobuf nesting depth exceeded".into(),
        ));
    }
    let mut pos = 0usize;
    let mut piece = String::new();
    let mut score = 0.0f64;
    let mut kind = PieceType::Normal; // Proto2 default = NORMAL (1)

    while pos < buf.len() {
        let tag = read_varint(buf, &mut pos)?;
        let (field, wtype) = (tag >> 3, tag & 7);
        match (field, wtype) {
            (1, 2) => {
                let raw = read_bytes(buf, &mut pos)?;
                piece = std::str::from_utf8(raw)
                    .map_err(|_| DataLoaderError::InvalidConfig("Non-UTF8 piece in .model".into()))?
                    .to_owned();
            }
            (2, 5) => {
                let raw = buf
                    .get(pos..pos + 4)
                    .ok_or_else(|| DataLoaderError::InvalidConfig("Truncated f32 score".into()))?;
                pos += 4;
                score = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as f64;
            }
            (3, 0) => {
                kind = PieceType::from_proto(read_varint(buf, &mut pos)? as i32);
            }
            _ => skip_field(buf, &mut pos, wtype)?,
        }
    }
    Ok(UnigramPiece { piece, score, kind })
}

struct ProtoTrainerSpec {
    byte_fallback: bool,
    split_digits: bool,
    unk_id: i32,
    bos_id: i32,
    eos_id: i32,
    pad_id: i32,
}

impl ProtoTrainerSpec {
    fn proto2_defaults() -> Self {
        Self {
            byte_fallback: false,
            split_digits: false,
            unk_id: 0,
            bos_id: 1,
            eos_id: 2,
            pad_id: -1,
        }
    }
}

fn parse_trainer_spec(buf: &[u8], spec: &mut ProtoTrainerSpec, depth: usize) -> Result<()> {
    if depth > MAX_PROTO_DEPTH {
        return Err(DataLoaderError::InvalidConfig(
            "Protobuf nesting depth exceeded".into(),
        ));
    }
    let mut pos = 0usize;
    while pos < buf.len() {
        let tag = read_varint(buf, &mut pos)?;
        let (field, wtype) = (tag >> 3, tag & 7);
        match (field, wtype) {
            (25, 0) => spec.split_digits = read_varint(buf, &mut pos)? != 0,
            (35, 0) => spec.byte_fallback = read_varint(buf, &mut pos)? != 0,
            (40, 0) => spec.unk_id = read_varint(buf, &mut pos)? as i32,
            (41, 0) => spec.bos_id = read_varint(buf, &mut pos)? as i32,
            (42, 0) => spec.eos_id = read_varint(buf, &mut pos)? as i32,
            (43, 0) => spec.pad_id = read_varint(buf, &mut pos)? as i32,
            _ => skip_field(buf, &mut pos, wtype)?,
        }
    }
    Ok(())
}

struct ProtoNormalizerSpec {
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
}

impl ProtoNormalizerSpec {
    fn proto2_defaults() -> Self {
        Self {
            add_dummy_prefix: true,
            remove_extra_whitespaces: true,
            escape_whitespaces: true,
        }
    }
}

fn parse_normalizer_spec(buf: &[u8], spec: &mut ProtoNormalizerSpec, depth: usize) -> Result<()> {
    if depth > MAX_PROTO_DEPTH {
        return Err(DataLoaderError::InvalidConfig(
            "Protobuf nesting depth exceeded".into(),
        ));
    }
    let mut pos = 0usize;
    while pos < buf.len() {
        let tag = read_varint(buf, &mut pos)?;
        let (field, wtype) = (tag >> 3, tag & 7);
        match (field, wtype) {
            (3, 0) => spec.add_dummy_prefix = read_varint(buf, &mut pos)? != 0,
            (4, 0) => spec.remove_extra_whitespaces = read_varint(buf, &mut pos)? != 0,
            (5, 0) => spec.escape_whitespaces = read_varint(buf, &mut pos)? != 0,
            _ => skip_field(buf, &mut pos, wtype)?,
        }
    }
    Ok(())
}

fn checked_opt_id(id: i32, vocab_len: usize, name: &str) -> Result<Option<u32>> {
    if id < 0 {
        return Ok(None);
    }
    let u = id as usize;
    if u >= vocab_len {
        return Err(DataLoaderError::InvalidConfig(format!(
            "{name} ({id}) out of range for vocab_size={vocab_len}"
        )));
    }
    Ok(Some(id as u32))
}

/// Parses a SentencePiece `.model` Proto2 binary buffer into `ParsedUnigramModel`.
pub fn parse_spm_model_bytes(buf: &[u8]) -> Result<ParsedUnigramModel> {
    let mut pos = 0usize;
    let mut pieces = Vec::new();
    let mut tspec = ProtoTrainerSpec::proto2_defaults();
    let mut nspec = ProtoNormalizerSpec::proto2_defaults();

    while pos < buf.len() {
        let tag = read_varint(buf, &mut pos)?;
        let (field, wtype) = (tag >> 3, tag & 7);
        match (field, wtype) {
            (1, 2) => {
                let sub = read_bytes(buf, &mut pos)?;
                pieces.push(parse_sentence_piece_msg(sub, 1)?);
            }
            (2, 2) => {
                let sub = read_bytes(buf, &mut pos)?;
                parse_trainer_spec(sub, &mut tspec, 1)?;
            }
            (3, 2) => {
                let sub = read_bytes(buf, &mut pos)?;
                parse_normalizer_spec(sub, &mut nspec, 1)?;
            }
            _ => skip_field(buf, &mut pos, wtype)?,
        }
    }

    if pieces.is_empty() {
        return Err(DataLoaderError::InvalidConfig(
            "SentencePiece .model contains zero pieces".into(),
        ));
    }

    let n = pieces.len();
    let cfg = UnigramConfig {
        add_dummy_prefix: nspec.add_dummy_prefix,
        remove_extra_whitespaces: nspec.remove_extra_whitespaces,
        escape_whitespaces: nspec.escape_whitespaces,
        lowercase: false,
        byte_fallback: tspec.byte_fallback,
        split_digits: tspec.split_digits,
        unk_id: checked_opt_id(tspec.unk_id, n, "unk_id")?,
        bos_id: checked_opt_id(tspec.bos_id, n, "bos_id")?,
        eos_id: checked_opt_id(tspec.eos_id, n, "eos_id")?,
        pad_id: checked_opt_id(tspec.pad_id, n, "pad_id")?,
    };
    Ok(ParsedUnigramModel { pieces, cfg })
}

/// Serializes pieces and config into a valid SentencePiece `.model` Proto2 binary buffer.
pub fn encode_spm_model_bytes(pieces: &[UnigramPiece], cfg: UnigramConfig) -> Vec<u8> {
    let mut out = Vec::with_capacity(pieces.len() * 24 + 64);
    let mut sub = Vec::with_capacity(64);

    for p in pieces {
        sub.clear();
        write_len_delimited(&mut sub, 1, p.piece.as_bytes());
        write_tag(&mut sub, 2, 5);
        sub.extend_from_slice(&(p.score as f32).to_le_bytes());
        write_tag(&mut sub, 3, 0);
        write_varint(&mut sub, p.kind as u64);
        write_len_delimited(&mut out, 1, &sub);
    }

    // TrainerSpec (field 2)
    sub.clear();
    write_tag(&mut sub, 3, 0);
    write_varint(&mut sub, 1); // ModelType::UNIGRAM = 1
    write_tag(&mut sub, 4, 0);
    write_varint(&mut sub, pieces.len() as u64);
    write_tag(&mut sub, 25, 0);
    write_varint(&mut sub, cfg.split_digits as u64);
    write_tag(&mut sub, 35, 0);
    write_varint(&mut sub, cfg.byte_fallback as u64);
    for (field, id) in [
        (40u32, cfg.unk_id.map_or(-1i32, |v| v as i32)),
        (41u32, cfg.bos_id.map_or(-1i32, |v| v as i32)),
        (42u32, cfg.eos_id.map_or(-1i32, |v| v as i32)),
        (43u32, cfg.pad_id.map_or(-1i32, |v| v as i32)),
    ] {
        write_tag(&mut sub, field, 0);
        write_varint(&mut sub, id as i64 as u64);
    }
    write_len_delimited(&mut out, 2, &sub);

    // NormalizerSpec (field 3)
    sub.clear();
    write_len_delimited(&mut sub, 1, b"identity");
    write_tag(&mut sub, 3, 0);
    write_varint(&mut sub, cfg.add_dummy_prefix as u64);
    write_tag(&mut sub, 4, 0);
    write_varint(&mut sub, cfg.remove_extra_whitespaces as u64);
    write_tag(&mut sub, 5, 0);
    write_varint(&mut sub, cfg.escape_whitespaces as u64);
    write_len_delimited(&mut out, 3, &sub);

    out
}
