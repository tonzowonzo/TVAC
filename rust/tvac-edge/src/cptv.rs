//! Pure-Rust `.cptv` (v1 & v2) thermal video decoder with TVAC's automatic
//! endianness fix for TC2 `bit_width == 16` delta-delta frames.

use anyhow::{bail, Context, Result};
use flate2::read::MultiGzDecoder;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct CptvClip {
    pub width: usize,
    pub height: usize,
    pub fps: f32,
    pub model: String,
    /// UTC hour in `[0, 24)` parsed from the header timestamp (microseconds).
    pub utc_hour: f64,
    pub frames: Vec<Vec<u16>>,
    pub ffc_frames: Vec<usize>,
}

#[allow(dead_code)]
#[derive(Debug)]
enum FieldVal {
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    F32(f32),
    Str(String),
    Bytes(Vec<u8>),
}

struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            bail!("unexpected EOF reading {n} bytes at offset {}", self.pos);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }
}

fn read_section(r: &mut ByteReader<'_>) -> Result<Option<(u8, HashMap<u8, FieldVal>)>> {
    if r.remaining() < 2 {
        return Ok(None);
    }
    let sec_type = r.read_u8()?;
    let field_count = r.read_u8()? as usize;
    let mut fields = HashMap::with_capacity(field_count);
    for _ in 0..field_count {
        let len = r.read_u8()? as usize;
        let ftype = r.read_u8()?;
        let raw = r.read_bytes(len)?;
        let val = match ftype {
            b'C' | b'w' | b'P' | b'Z' | b'g' if len >= 1 => FieldVal::U8(raw[0]),
            b'Q' | b'K' | b'J' if len >= 2 => {
                FieldVal::U16(u16::from_le_bytes([raw[0], raw[1]]))
            }
            b'X' | b'Y' | b'f' | b't' | b'c' | b'I' | b'N' => {
                let mut b = [0u8; 4];
                let n = len.min(4);
                b[..n].copy_from_slice(&raw[..n]);
                FieldVal::U32(u32::from_le_bytes(b))
            }
            b'L' | b'O' | b'A' | b'U' | b'b' | b'a' if len >= 4 => {
                FieldVal::F32(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
            }
            b'D' | b'M' | b'E' | b'B' | b'V' => {
                FieldVal::Str(String::from_utf8_lossy(raw).into_owned())
            }
            b'T' | b'S' => {
                let mut b = [0u8; 8];
                let n = len.min(8);
                b[..n].copy_from_slice(&raw[..n]);
                FieldVal::U64(u64::from_le_bytes(b))
            }
            _ => FieldVal::Bytes(raw.to_vec()),
        };
        fields.insert(ftype, val);
    }
    Ok(Some((sec_type, fields)))
}

fn build_snake_map(width: usize, height: usize) -> Vec<usize> {
    let n = width * height;
    let mut snake = Vec::with_capacity(n);
    for i in 0..n {
        let row = i / width;
        let col = i % width;
        snake.push(if row & 1 == 1 {
            row * width + (width - 1 - col)
        } else {
            i
        });
    }
    snake
}

fn decompress_frame(
    current_frame: &mut [i32],
    source: &[u8],
    bit_width: u8,
    snake: &[usize],
) -> Result<Vec<u16>> {
    let n_pix = snake.len();
    if source.len() < 4 {
        bail!("compressed CPTV frame too short ({} bytes)", source.len());
    }
    let s0 = i32::from_le_bytes([source[0], source[1], source[2], source[3]]);

    if bit_width == 16 && source.len() >= 4 + 2 * (n_pix - 1) {
        // TVAC auto-endianness fix: compare BE (>i2) vs LE (<i2) dynamic range.
        let mut be = vec![0i32; n_pix];
        let mut le = vec![0i32; n_pix];
        be[0] = s0;
        le[0] = s0;
        let (mut be_min, mut be_max, mut be_acc) = (s0, s0, s0);
        let (mut le_min, mut le_max, mut le_acc) = (s0, s0, s0);
        for i in 1..n_pix {
            let off = 4 + 2 * (i - 1);
            let b0 = source[off];
            let b1 = source[off + 1];
            be_acc = be_acc.wrapping_add(i16::from_be_bytes([b0, b1]) as i32);
            le_acc = le_acc.wrapping_add(i16::from_le_bytes([b0, b1]) as i32);
            be[i] = be_acc;
            le[i] = le_acc;
            be_min = be_min.min(be_acc);
            be_max = be_max.max(be_acc);
            le_min = le_min.min(le_acc);
            le_max = le_max.max(le_acc);
        }
        let chosen = if (le_max - le_min) < (be_max - be_min) {
            &le
        } else {
            &be
        };
        for i in 0..n_pix {
            current_frame[i] = current_frame[i].wrapping_add(chosen[i]) as i16 as i32;
        }
    } else if bit_width == 8 {
        let mut acc = s0;
        current_frame[0] = current_frame[0].wrapping_add(acc) as i16 as i32;
        for i in 1..n_pix {
            let d = source[4 + i - 1] as i8 as i32;
            acc = acc.wrapping_add(d);
            current_frame[i] = current_frame[i].wrapping_add(acc) as i16 as i32;
        }
    } else {
        let bw = bit_width as usize;
        let mut padded = Vec::with_capacity(source.len() + 4);
        padded.extend_from_slice(source);
        padded.extend_from_slice(&[0u8; 4]);
        let mask = (1i32 << bw) - 1;
        let half = 1i32 << (bw - 1);
        let max_shift = 24 - bw;
        let mut acc = s0;
        current_frame[0] = current_frame[0].wrapping_add(acc) as i16 as i32;
        for i in 0..(n_pix - 1) {
            let bit_pos = i * bw;
            let byte_pos = (bit_pos >> 3) + 4;
            let shift = max_shift - (bit_pos & 7);
            let word = ((padded[byte_pos] as i32) << 16)
                | ((padded[byte_pos + 1] as i32) << 8)
                | (padded[byte_pos + 2] as i32);
            let d = (((word >> shift) + half) & mask) - half;
            acc = acc.wrapping_add(d);
            current_frame[i + 1] = current_frame[i + 1].wrapping_add(acc) as i16 as i32;
        }
    }

    let mut pix = vec![0u16; n_pix];
    for (i, &sidx) in snake.iter().enumerate() {
        pix[i] = (current_frame[sidx] & 0xffff) as u16;
    }
    Ok(pix)
}

/// Decodes a `.cptv` file (gzip-compressed) from disk.
pub fn decode_cptv_file(path: &Path) -> Result<CptvClip> {
    let f = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut gz = MultiGzDecoder::new(f);
    let mut raw = Vec::new();
    gz.read_to_end(&mut raw)
        .with_context(|| format!("failed to gunzip {}", path.display()))?;
    decode_cptv_raw(&raw)
}

/// Decodes an uncompressed CPTV byte stream.
pub fn decode_cptv_raw(raw: &[u8]) -> Result<CptvClip> {
    let mut r = ByteReader::new(raw);
    let magic = r.read_bytes(4)?;
    if magic != b"CPTV" {
        bail!("not a valid CPTV file (magic={magic:?})");
    }
    let version = r.read_u8()?;
    if version != 1 && version != 2 {
        bail!("unsupported CPTV version {version}");
    }
    let (hdr_type, hdr) = read_section(&mut r)?.context("missing CPTV header")?;
    if hdr_type != b'H' {
        bail!("expected header section 'H', got {}", hdr_type as char);
    }

    let width = match hdr.get(&b'X') {
        Some(FieldVal::U32(v)) => *v as usize,
        _ => 160,
    };
    let height = match hdr.get(&b'Y') {
        Some(FieldVal::U32(v)) => *v as usize,
        _ => 120,
    };
    let fps = match hdr.get(&b'Z') {
        Some(FieldVal::U8(v)) if *v > 0 => *v as f32,
        _ => 9.0,
    };
    let model = match hdr.get(&b'E') {
        Some(FieldVal::Str(s)) => s.trim().to_string(),
        _ => String::new(),
    };
    let utc_hour = match hdr.get(&b'T') {
        Some(FieldVal::U64(us)) if *us > 0 => {
            let secs = (*us / 1_000_000) % 86_400;
            (secs as f64) / 3600.0
        }
        _ => 21.5,
    };

    let snake = build_snake_map(width, height);
    let mut current_frame = vec![0i32; width * height];
    let mut frames = Vec::new();
    let mut ffc_frames = Vec::new();

    while r.remaining() > 2 {
        let Some((sec_type, fields)) = read_section(&mut r)? else {
            break;
        };
        if sec_type != b'F' {
            continue;
        }
        let frame_size = match fields.get(&b'f') {
            Some(FieldVal::U32(v)) => *v as usize,
            _ => 0,
        };
        let bit_width = match fields.get(&b'w') {
            Some(FieldVal::U8(v)) => *v,
            _ => 8,
        };
        let packed = r.read_bytes(frame_size)?;
        let pix = decompress_frame(&mut current_frame, packed, bit_width, &snake)?;
        let is_bg = version >= 2
            && matches!(fields.get(&b'g'), Some(FieldVal::U8(v)) if *v > 0);
        if is_bg {
            continue;
        }
        let idx = frames.len();
        if version >= 2 {
            let time_on = match fields.get(&b't') {
                Some(FieldVal::U32(v)) => *v,
                _ => 0,
            };
            let last_ffc = match fields.get(&b'c') {
                Some(FieldVal::U32(v)) => *v,
                _ => 0,
            };
            if time_on > 0 && last_ffc > 0 && time_on.saturating_sub(last_ffc) < 10_000 {
                ffc_frames.push(idx);
            }
        }
        frames.push(pix);
    }

    Ok(CptvClip {
        width,
        height,
        fps,
        model,
        utc_hour,
        frames,
        ffc_frames,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snake_map_even_and_odd_rows() {
        let s = build_snake_map(4, 2);
        assert_eq!(s, vec![0, 1, 2, 3, 7, 6, 5, 4]);
    }
}
