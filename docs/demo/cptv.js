/**
 * Pure-JS browser decoder for The Cacophony Project's `.cptv` thermal video
 * format (v1 & v2), including TVAC's automatic endianness detection for
 * `bit_width == 16` delta-delta frames (TC2 camera firmware fix).
 */

const UINT8_FIELDS = new Set(["C", "w", "P", "Z", "g"]);
const UINT16_FIELDS = new Set(["Q", "K", "J"]);
const UINT32_FIELDS = new Set(["X", "Y", "f", "t", "c", "I", "N"]);
const STRING_FIELDS = new Set(["D", "M", "E", "B", "V"]);
const FLOAT_FIELDS = new Set(["L", "O", "A", "U", "b", "a"]);
const TIMESTAMP_FIELDS = new Set(["T", "S"]);

async function gunzipBytes(buffer) {
  const ds = new DecompressionStream("gzip");
  const writer = ds.writable.getWriter();
  writer.write(new Uint8Array(buffer));
  writer.close();
  const chunks = [];
  const reader = ds.readable.getReader();
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    total += value.byteLength;
  }
  const out = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.byteLength;
  }
  return out;
}

class ByteReader {
  constructor(bytes) {
    this.bytes = bytes;
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    this.pos = 0;
  }
  remaining() {
    return this.bytes.byteLength - this.pos;
  }
  readU8() {
    if (this.pos >= this.bytes.byteLength) throw new Error("EOF");
    return this.bytes[this.pos++];
  }
  readU16LE() {
    const v = this.view.getUint16(this.pos, true);
    this.pos += 2;
    return v;
  }
  readU32LE() {
    const v = this.view.getUint32(this.pos, true);
    this.pos += 4;
    return v;
  }
  readU64LE() {
    const lo = this.view.getUint32(this.pos, true);
    const hi = this.view.getUint32(this.pos + 4, true);
    this.pos += 8;
    return hi * 4294967296 + lo;
  }
  readF32LE() {
    const v = this.view.getFloat32(this.pos, true);
    this.pos += 4;
    return v;
  }
  readBytes(n) {
    const slice = this.bytes.subarray(this.pos, this.pos + n);
    this.pos += n;
    return slice;
  }
  readString(n) {
    return new TextDecoder("utf-8").decode(this.readBytes(n));
  }
}

function readSection(r) {
  if (r.remaining() < 2) return null;
  const type = String.fromCharCode(r.readU8());
  const fieldCount = r.readU8();
  const fields = {};
  for (let i = 0; i < fieldCount; i++) {
    const len = r.readU8();
    const ftype = String.fromCharCode(r.readU8());
    let val;
    if (UINT8_FIELDS.has(ftype)) {
      val = r.readU8();
    } else if (UINT16_FIELDS.has(ftype)) {
      val = r.readU16LE();
    } else if (UINT32_FIELDS.has(ftype)) {
      val = r.readU32LE();
    } else if (FLOAT_FIELDS.has(ftype)) {
      val = r.readF32LE();
    } else if (STRING_FIELDS.has(ftype)) {
      val = r.readString(len);
    } else if (TIMESTAMP_FIELDS.has(ftype)) {
      val = r.readU64LE(); // microseconds since epoch
    } else {
      val = r.readBytes(len);
    }
    fields[ftype] = val;
  }
  return { type, fields };
}

function buildSnakeMap(width, height) {
  const n = width * height;
  const snake = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const row = Math.floor(i / width);
    const col = i % width;
    snake[i] = row & 1 ? row * width + (width - 1 - col) : i;
  }
  return snake;
}

function decompressFrame(currentFrame, source, bitWidth, width, height, snake) {
  const nPix = width * height;
  const view = new DataView(source.buffer, source.byteOffset, source.byteLength);
  const s0 = view.getInt32(0, true);
  const deltas = new Int32Array(nPix);
  deltas[0] = s0;

  if (bitWidth === 16 && source.byteLength >= 4 + 2 * (nPix - 1)) {
    // TVAC auto-endianness fix: compare BE (>i2) vs LE (<i2) dynamic range.
    const be = new Int32Array(nPix);
    const le = new Int32Array(nPix);
    be[0] = s0;
    le[0] = s0;
    let beMin = s0, beMax = s0, leMin = s0, leMax = s0;
    let beAcc = s0, leAcc = s0;
    for (let i = 1; i < nPix; i++) {
      const off = 4 + 2 * (i - 1);
      beAcc += view.getInt16(off, false);
      leAcc += view.getInt16(off, true);
      be[i] = beAcc;
      le[i] = leAcc;
      if (beAcc < beMin) beMin = beAcc;
      if (beAcc > beMax) beMax = beAcc;
      if (leAcc < leMin) leMin = leAcc;
      if (leAcc > leMax) leMax = leAcc;
    }
    const chosen = leMax - leMin < beMax - beMin ? le : be;
    for (let i = 0; i < nPix; i++) {
      currentFrame[i] = (currentFrame[i] + chosen[i]) | 0;
    }
  } else if (bitWidth === 8) {
    let acc = s0;
    currentFrame[0] = (currentFrame[0] + acc) | 0;
    for (let i = 1; i < nPix; i++) {
      const b = source[4 + i - 1];
      acc += b >= 128 ? b - 256 : b;
      currentFrame[i] = (currentFrame[i] + acc) | 0;
    }
  } else {
    const padded = new Uint8Array(source.byteLength + 4);
    padded.set(source);
    const mask = (1 << bitWidth) - 1;
    const half = 1 << (bitWidth - 1);
    const maxShift = 24 - bitWidth;
    let acc = s0;
    currentFrame[0] = (currentFrame[0] + acc) | 0;
    for (let i = 0; i < nPix - 1; i++) {
      const bitPos = i * bitWidth;
      const bytePos = (bitPos >> 3) + 4;
      const shift = maxShift - (bitPos & 7);
      const word =
        (padded[bytePos] << 16) |
        (padded[bytePos + 1] << 8) |
        padded[bytePos + 2];
      const d = (((word >> shift) + half) & mask) - half;
      acc += d;
      currentFrame[i + 1] = (currentFrame[i + 1] + acc) | 0;
    }
  }

  const pix = new Uint16Array(nPix);
  for (let i = 0; i < nPix; i++) {
    pix[i] = currentFrame[snake[i]] & 0xffff;
  }
  return pix;
}

/**
 * Decodes a raw `.cptv` ArrayBuffer into `{ width, height, fps, model, startTime, frames, ffcFrames }`.
 */
export async function decodeCPTV(arrayBuffer) {
  const raw = await gunzipBytes(arrayBuffer);
  const r = new ByteReader(raw);
  const magic = r.readString(4);
  if (magic !== "CPTV") {
    throw new Error(`Not a valid CPTV file (magic=${JSON.stringify(magic)})`);
  }
  const version = r.readU8();
  if (version !== 1 && version !== 2) {
    throw new Error(`Unsupported CPTV version: ${version}`);
  }
  const hdr = readSection(r);
  if (!hdr || hdr.type !== "H") {
    throw new Error("Missing CPTV header section");
  }
  const f = hdr.fields;
  const width = f.X || 160;
  const height = f.Y || 120;
  const fps = f.Z || 9;
  const model = (f.E || "").trim();
  const tsMicros = f.T || 0;
  const startTime = tsMicros
    ? new Date(Math.floor(tsMicros / 1000)).toISOString()
    : "2024-06-01T21:30:00Z";

  const snake = buildSnakeMap(width, height);
  const currentFrame = new Int16Array(width * height);
  const frames = [];
  const ffcFrames = [];

  while (r.remaining() > 2) {
    const sec = readSection(r);
    if (!sec) break;
    if (sec.type !== "F") continue;
    const frameSize = sec.fields.f || 0;
    const bitWidth = sec.fields.w || 8;
    const packed = r.readBytes(frameSize);
    const pix = decompressFrame(
      currentFrame,
      packed,
      bitWidth,
      width,
      height,
      snake
    );
    const isBg = version >= 2 && (sec.fields.g || 0) > 0;
    if (isBg) continue; // skip prepended CPTV v2 background frame
    const idx = frames.length;
    if (version >= 2) {
      const timeOn = sec.fields.t || 0;
      const lastFfc = sec.fields.c || 0;
      if (timeOn > 0 && lastFfc > 0 && timeOn - lastFfc < 10000) {
        ffcFrames.push(idx);
      }
    }
    frames.push(pix);
  }

  return { width, height, fps, model, startTime, frames, ffcFrames };
}

/**
 * Parses a Cacophony `.txt` / `.json` metadata file into track region arrays.
 * Each track has `{ id, humanTags, regions: Array<[x1, y1, x2, y2, frame, mass, blank]> }`.
 */
export function parseMetadataJSON(text) {
  const meta = JSON.parse(text);
  const rawTracks = meta.tracks || meta.Tracks || [];
  const tracks = [];
  for (let idx = 0; idx < rawTracks.length; idx++) {
    const tr = rawTracks[idx];
    const id = tr.id ?? tr.track_id ?? idx + 1;
    const tags = (tr.tags || [])
      .filter((t) => !t.automatic)
      .map((t) => t.what || t.animal || "")
      .filter(Boolean);
    const positions = tr.positions || [];
    const regions = [];
    for (const p of positions) {
      if (Array.isArray(p) && p.length >= 2 && Array.isArray(p[1])) {
        const frame = Number(p[0]);
        const [x1, y1, x2, y2] = p[1].map(Number);
        regions.push([x1, y1, x2, y2, frame, 0, 0]);
      } else if (p && typeof p === "object") {
        const frame = Number(p.frame ?? p.frame_num ?? 0);
        const rect = p.rect || p.box || [p.x1, p.y1, p.x2, p.y2];
        if (rect && rect.length >= 4) {
          regions.push([
            Number(rect[0]),
            Number(rect[1]),
            Number(rect[2]),
            Number(rect[3]),
            frame,
            Number(p.mass || 0),
            p.blank ? 1 : 0,
          ]);
        }
      }
    }
    if (regions.length > 0) {
      tracks.push({ id, humanTags: tags, regions });
    }
  }
  return {
    clipId: meta.id ?? meta.clip_id ?? 0,
    startTime: meta.recordingDateTime || meta.start_time || "",
    model: meta.camera?.model || meta.model || "",
    tracks,
  };
}
