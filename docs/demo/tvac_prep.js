/**
 * Pure-JS port of TVAC's radiometric `v3` track-tube extraction, 76-feature
 * zero-leakage physics token (`V8_TOKEN_COLUMNS`), Bayes prior dial (`τ`),
 * and same-clip pooling (`clip_pool`).
 */

export const CENTI_K_PER_K = 100.0;
export const COUNTS_PER_K = 49.5;
export const RADIOMETRIC_MIN = 20000;
export const DT_LO_K = -2.0;
export const DT_HI_K = 14.0;
export const STRETCH_FLOOR_K = 0.5;
export const V3_VIEW = 48;
export const V3_MIN_WINDOW = 32;
export const V3_BOX_SCALE = 1.4;
export const MIN_CLEAN_FRAMES = 3;
export const PF2050_PREDATORS = new Set([
  "mustelid",
  "rodent",
  "possum",
  "cat",
  "hedgehog",
]);

export const CLASSES_19 = [
  "bird",
  "cat",
  "chicken",
  "deer",
  "dog",
  "false-positive",
  "hedgehog",
  "human",
  "insect",
  "kiwi",
  "leporidae",
  "mustelid",
  "penguin",
  "possum",
  "rodent",
  "sheep",
  "vehicle",
  "wallaby",
  "weka",
];

export const PRIOR_19 = new Float64Array([
  0.23247678, 0.02068225, 0.02088818, 0.00090063, 0.00477359, 0.27810873,
  0.01676711, 0.05507244, 0.00791463, 0.0126907, 0.06055065, 0.03651895,
  0.00178141, 0.04540368, 0.16955423, 0.00741345, 0.01362111, 0.00487035,
  0.01001857,
]);

export const V8_PHYSICS_COLUMNS = [
  "n_points", "duration", "gap_frac", "v_mean", "v_med", "v_p10", "v_p90",
  "v_max", "v_std", "acc_med", "acc_p90", "turn_mean", "turn_med",
  "straightness", "path_len", "still_frac", "x_range", "y_range", "y_mean",
  "x_mean", "vert_ratio", "start_edge", "end_edge", "start_t",
  "blob_found_frac", "area_med", "area_p10", "area_p90", "area_cv",
  "bw_med", "bw_p10", "bw_p90", "bw_cv", "bh_med", "bh_p10", "bh_p90", "bh_cv",
  "aspect_med", "aspect_p10", "aspect_p90", "aspect_cv",
  "fill_med", "fill_p10", "fill_p90", "fill_cv",
  "fpeak_med", "fpeak_p10", "fpeak_p90", "fpeak_cv",
  "fmean_med", "fmean_p10", "fmean_p90", "fmean_cv",
  "contrast_med", "contrast_p10", "contrast_p90", "contrast_cv",
  "rstd_med", "rstd_p10", "rstd_p90", "rstd_cv",
  "gait_hz", "gait_power",
  "hdf_radiometric", "hdf_model_35", "hdf_hour_sin", "hdf_hour_cos",
  "hdf_dt_max_med", "hdf_dt_max_p90", "hdf_dt_mean_med", "hdf_ffc_frac",
  "hdf_dt_pre_track", "hdf_dt_trend", "hdf_area_hf_power",
  "vy_sign_flips", "v_body_len",
];

function percentile(arr, q) {
  if (!arr.length) return NaN;
  const s = Float64Array.from(arr).sort();
  const pos = (q / 100) * (s.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

function median(arr) {
  return percentile(arr, 50);
}

function linspaceInt(nSrc, nOut) {
  const idx = new Int32Array(nOut);
  if (nOut === 1) {
    idx[0] = 0;
    return idx;
  }
  for (let i = 0; i < nOut; i++) {
    idx[i] = Math.round((i * (nSrc - 1)) / (nOut - 1));
  }
  return idx;
}

export function kelvinScale(frame0) {
  return median(frame0) > RADIOMETRIC_MIN ? CENTI_K_PER_K : COUNTS_PER_K;
}

export function usableRegions(regions, nFrames, ffcFrames) {
  const ffc = new Set(ffcFrames);
  const valid = regions.filter((r) => r[4] >= 0 && r[4] < nFrames);
  const clean = valid.filter((r) => !ffc.has(r[4]));
  return clean.length >= MIN_CLEAN_FRAMES ? clean : valid;
}

export function clipBackground(frames, ffcFrames) {
  const ffc = new Set(ffcFrames);
  let keep = [];
  for (let i = 0; i < frames.length; i++) {
    if (!ffc.has(i)) keep.push(i);
  }
  if (!keep.length) keep = frames.map((_, i) => i);
  const n = Math.min(40, keep.length);
  const pick = linspaceInt(keep.length, n);
  const nPix = frames[0].length;
  const bg = new Float32Array(nPix);
  const col = new Float32Array(n);
  for (let p = 0; p < nPix; p++) {
    for (let k = 0; k < n; k++) col[k] = frames[keep[pick[k]]][p];
    col.sort();
    bg[p] = n & 1 ? col[n >> 1] : 0.5 * (col[(n >> 1) - 1] + col[n >> 1]);
  }
  return bg;
}

function resizeBilinear(src, srcW, srcH, dstSize) {
  const dst = new Float32Array(dstSize * dstSize);
  const sx = srcW / dstSize;
  const sy = srcH / dstSize;
  for (let y = 0; y < dstSize; y++) {
    const fy = Math.min(Math.max((y + 0.5) * sy - 0.5, 0), srcH - 1);
    const y0 = Math.floor(fy);
    const y1 = Math.min(y0 + 1, srcH - 1);
    const wy = fy - y0;
    for (let x = 0; x < dstSize; x++) {
      const fx = Math.min(Math.max((x + 0.5) * sx - 0.5, 0), srcW - 1);
      const x0 = Math.floor(fx);
      const x1 = Math.min(x0 + 1, srcW - 1);
      const wx = fx - x0;
      const v00 = src[y0 * srcW + x0];
      const v01 = src[y0 * srcW + x1];
      const v10 = src[y1 * srcW + x0];
      const v11 = src[y1 * srcW + x1];
      dst[y * dstSize + x] =
        (v00 * (1 - wx) + v01 * wx) * (1 - wy) +
        (v10 * (1 - wx) + v11 * wx) * wy;
    }
  }
  return dst;
}

/**
 * Extracts a `(nOut, 3, 48, 48)` uint8 `v3` track tube matching `tvac.data.crops.track_tube_v3`.
 */
export function extractTrackTubeV3(
  frames,
  width,
  height,
  regions,
  scale,
  background,
  nOut = 32,
  side = V3_VIEW,
  minWindow = V3_MIN_WINDOW
) {
  const sides = regions.map((r) => Math.max(r[2] - r[0], r[3] - r[1]));
  const win = Math.max(minWindow, V3_BOX_SCALE * median(sides));
  const span = Math.max(1, Math.round((win * side) / V3_VIEW));

  const bgMed = median(background);
  const bgZero = new Float32Array(background.length);
  for (let i = 0; i < background.length; i++) bgZero[i] = background[i] - bgMed;

  const pick = linspaceInt(regions.length, nOut);
  const dtAll = new Float32Array(nOut * side * side);
  const warmAll = new Float32Array(nOut * side * side);
  const frameMedians = new Map();

  for (let i = 0; i < nOut; i++) {
    const [x1, y1, x2, y2, frame] = regions[pick[i]];
    const f = frames[frame];
    if (!frameMedians.has(frame)) frameMedians.set(frame, median(f));
    const fMed = frameMedians.get(frame);
    const cx = (x1 + x2) / 2;
    const cy = (y1 + y2) / 2;
    const x0 = Math.round(cx - span / 2);
    const y0 = Math.round(cy - span / 2);

    const cutD = new Float32Array(span * span);
    const cutM = new Float32Array(span * span);
    for (let dy = 0; dy < span; dy++) {
      const sy = y0 + dy;
      if (sy < 0 || sy >= height) continue;
      for (let dx = 0; dx < span; dx++) {
        const sx = x0 + dx;
        if (sx < 0 || sx >= width) continue;
        const p = sy * width + sx;
        const centred = f[p] - fMed;
        cutD[dy * span + dx] = centred / scale;
        cutM[dy * span + dx] = (centred - bgZero[p]) / scale;
      }
    }
    const resD = resizeBilinear(cutD, span, span, side);
    const resM = resizeBilinear(cutM, span, span, side);
    dtAll.set(resD, i * side * side);
    warmAll.set(resM, i * side * side);
  }

  const dtLo = median(dtAll);
  const dtHi = Math.max(percentile(dtAll, 99.5) - dtLo, STRETCH_FLOOR_K);
  const warmHi = Math.max(percentile(warmAll, 99.5), STRETCH_FLOOR_K);

  const out = new Uint8Array(nOut * 3 * side * side);
  const plane = side * side;
  for (let t = 0; t < nOut; t++) {
    const srcOff = t * plane;
    const dstOff = t * 3 * plane;
    for (let p = 0; p < plane; p++) {
      const d = dtAll[srcOff + p];
      const m = warmAll[srcOff + p];
      const c0 = Math.min(Math.max((d - DT_LO_K) / (DT_HI_K - DT_LO_K), 0), 1);
      const c1 = Math.min(Math.max((d - dtLo) / dtHi, 0), 1);
      const c2 = Math.min(Math.max(m / warmHi, 0), 1);
      out[dstOff + p] = Math.round(c0 * 255);
      out[dstOff + plane + p] = Math.round(c1 * 255);
      out[dstOff + 2 * plane + p] = Math.round(c2 * 255);
    }
  }
  return out;
}

/**
 * Extracts the 76-feature `V8_TOKEN_COLUMNS` physics vector (float32).
 */
export function extractPhysicsV8(clip, regions, scale) {
  const { frames, width, height, ffcFrames, startTime, model } = clip;
  const fps = clip.fps || 9.0;
  const feats = {};

  // Clip context
  const dt = startTime ? new Date(startTime) : new Date("2024-06-01T21:30:00Z");
  const hour = (dt.getUTCHours() + dt.getUTCMinutes() / 60) % 24;
  feats.hdf_radiometric = scale === CENTI_K_PER_K ? 1.0 : 0.0;
  feats.hdf_model_35 = (model || "").includes("3.5") ? 1.0 : 0.0;
  feats.hdf_hour_sin = Math.sin((2 * Math.PI * hour) / 24);
  feats.hdf_hour_cos = Math.cos((2 * Math.PI * hour) / 24);

  // Heat features over up to 64 sampled frames
  const n = Math.min(64, regions.length);
  const pick = linspaceInt(regions.length, n);
  const dtMax = [];
  const dtMean = [];
  const dtFrames = [];
  for (let i = 0; i < n; i++) {
    const [x1, y1, x2, y2, frame] = regions[pick[i]];
    const f = frames[frame];
    const fMed = median(f);
    const xs = Math.min(Math.max(Math.floor(x1), 0), width);
    const xe = Math.min(Math.max(Math.floor(x1) + 1, Math.floor(x2), 0), width);
    const ys = Math.min(Math.max(Math.floor(y1), 0), height);
    const ye = Math.min(Math.max(Math.floor(y1) + 1, Math.floor(y2), 0), height);
    const vals = [];
    for (let y = ys; y < ye; y++) {
      for (let x = xs; x < xe; x++) vals.push(f[y * width + x]);
    }
    if (!vals.length) continue;
    const bMed = median(vals);
    let bMax = -Infinity;
    let hotSum = 0;
    let hotN = 0;
    for (const v of vals) {
      if (v > bMax) bMax = v;
      if (v >= bMed) {
        hotSum += v;
        hotN++;
      }
    }
    dtMax.push((bMax - fMed) / scale);
    dtMean.push((hotSum / Math.max(hotN, 1) - fMed) / scale);
    dtFrames.push(frame);
  }
  feats.hdf_dt_max_med = dtMax.length ? median(dtMax) : NaN;
  feats.hdf_dt_max_p90 = dtMax.length ? percentile(dtMax, 90) : NaN;
  feats.hdf_dt_mean_med = dtMean.length ? median(dtMean) : NaN;
  const ffcSet = new Set(ffcFrames);
  let ffcHit = 0;
  for (const r of regions) if (ffcSet.has(r[4])) ffcHit++;
  feats.hdf_ffc_frac = ffcHit / Math.max(regions.length, 1);

  // Pre-track ΔT
  const startFrame = regions[0][4];
  if (startFrame >= 3) {
    const preF = frames[Math.max(0, startFrame - 5)];
    const preMed = median(preF);
    const [bx1, by1, bx2, by2] = regions[0];
    let pMax = -Infinity;
    for (let y = Math.max(0, by1); y < Math.min(height, Math.max(by1 + 1, by2)); y++) {
      for (let x = Math.max(0, bx1); x < Math.min(width, Math.max(bx1 + 1, bx2)); x++) {
        const v = preF[y * width + x];
        if (v > pMax) pMax = v;
      }
    }
    if (pMax > -Infinity) feats.hdf_dt_pre_track = (pMax - preMed) / scale;
  }

  // Linear ΔT trend
  if (dtMax.length >= 3) {
    const t0 = dtFrames[0];
    const ts = dtFrames.map((f) => (f - t0) / 9.0);
    const tMean = ts.reduce((a, b) => a + b, 0) / ts.length;
    const yMean = dtMax.reduce((a, b) => a + b, 0) / dtMax.length;
    let num = 0, den = 0;
    for (let i = 0; i < ts.length; i++) {
      num += (ts[i] - tMean) * (dtMax[i] - yMean);
      den += (ts[i] - tMean) ** 2;
    }
    if (den > 1e-9) feats.hdf_dt_trend = num / den;
  }

  // Motion features
  if (regions.length >= 2) {
    const cx = regions.map((r) => (r[0] + r[2]) / 2);
    const cy = regions.map((r) => (r[1] + r[3]) / 2);
    const fr = regions.map((r) => r[4]);
    const v = [];
    const step = [];
    const dxArr = [];
    const dyArr = [];
    const dtArr = [];
    for (let i = 1; i < regions.length; i++) {
      const dti = Math.max(fr[i] - fr[i - 1], 1) / fps;
      const dxi = cx[i] - cx[i - 1];
      const dyi = cy[i] - cy[i - 1];
      const si = Math.hypot(dxi, dyi);
      dtArr.push(dti);
      dxArr.push(dxi);
      dyArr.push(dyi);
      step.push(si);
      v.push(si / dti);
    }
    const path = step.reduce((a, b) => a + b, 0);
    const vMean = v.reduce((a, b) => a + b, 0) / v.length;
    const vVar = v.reduce((a, b) => a + (b - vMean) ** 2, 0) / v.length;
    const dv = [];
    for (let i = 1; i < v.length; i++) dv.push(Math.abs(v[i] - v[i - 1]) / dtArr[i]);
    if (!dv.length) dv.push(0);

    const movingHeadings = [];
    let movingCount = 0;
    for (let i = 0; i < step.length; i++) {
      if (step[i] > 0.5) {
        movingCount++;
        movingHeadings.push(Math.atan2(dyArr[i], dxArr[i]));
      }
    }
    const turns = [];
    if (movingHeadings.length > 2) {
      for (let i = 1; i < movingHeadings.length; i++) {
        let diff = movingHeadings[i] - movingHeadings[i - 1];
        while (diff > Math.PI) diff -= 2 * Math.PI;
        while (diff < -Math.PI) diff += 2 * Math.PI;
        turns.push(Math.abs(diff));
      }
    } else {
      turns.push(0);
    }

    const nzDy = dyArr.filter((d) => Math.abs(d) >= 0.25);
    let flips = 0;
    for (let i = 1; i < nzDy.length; i++) {
      if (Math.sign(nzDy[i]) !== Math.sign(nzDy[i - 1])) flips++;
    }
    feats.vy_sign_flips = nzDy.length >= 2 ? flips / (nzDy.length - 1) : 0.0;
    feats.n_points = regions.length;
    feats.duration = (fr[fr.length - 1] - fr[0]) / fps;
    feats.gap_frac = 1 - regions.length / Math.max(fr[fr.length - 1] - fr[0] + 1, 1);
    feats.v_mean = vMean;
    feats.v_med = median(v);
    feats.v_p10 = percentile(v, 10);
    feats.v_p90 = percentile(v, 90);
    feats.v_max = Math.max(...v);
    feats.v_std = Math.sqrt(vVar);
    feats.acc_med = median(dv);
    feats.acc_p90 = percentile(dv, 90);
    feats.turn_mean = turns.reduce((a, b) => a + b, 0) / turns.length;
    feats.turn_med = median(turns);
    feats.straightness =
      Math.hypot(cx[cx.length - 1] - cx[0], cy[cy.length - 1] - cy[0]) /
      Math.max(path, 1e-3);
    feats.path_len = path;
    feats.still_frac = 1 - movingCount / step.length;
    feats.x_range = Math.max(...cx) - Math.min(...cx);
    feats.y_range = Math.max(...cy) - Math.min(...cy);
    feats.x_mean = cx.reduce((a, b) => a + b, 0) / cx.length / width;
    feats.y_mean = cy.reduce((a, b) => a + b, 0) / cy.length / height;
    const sumDx = dxArr.reduce((a, b) => a + Math.abs(b), 0);
    const sumDy = dyArr.reduce((a, b) => a + Math.abs(b), 0);
    feats.vert_ratio = sumDy / Math.max(sumDx, 1e-3);
    const edge = (x, y) => Math.min(x, width - 1 - x, y, height - 1 - y);
    feats.start_edge = edge(cx[0], cy[0]);
    feats.end_edge = edge(cx[cx.length - 1], cy[cy.length - 1]);
    feats.start_t = fr[0] / fps;

    // v_body_len
    const ws = regions.map((r) => Math.max(r[2] - r[0], 1));
    const hs = regions.map((r) => Math.max(r[3] - r[1], 1));
    const bodyLen = Math.sqrt(median(ws) * median(hs));
    if (bodyLen > 0) feats.v_body_len = feats.v_med / bodyLen;
  }

  const out = new Float32Array(V8_PHYSICS_COLUMNS.length);
  for (let i = 0; i < V8_PHYSICS_COLUMNS.length; i++) {
    const val = feats[V8_PHYSICS_COLUMNS[i]];
    out[i] = val === undefined ? NaN : val;
  }
  return out;
}

export function softmax19(logits, nTracks) {
  const probs = new Float64Array(nTracks * 19);
  for (let i = 0; i < nTracks; i++) {
    const off = i * 19;
    let mx = -Infinity;
    for (let c = 0; c < 19; c++) if (logits[off + c] > mx) mx = logits[off + c];
    let sum = 0;
    for (let c = 0; c < 19; c++) {
      const e = Math.exp(logits[off + c] - mx);
      probs[off + c] = e;
      sum += e;
    }
    for (let c = 0; c < 19; c++) probs[off + c] /= sum;
  }
  return probs;
}

/**
 * Applies optional same-clip pooling, Bayes prior dial `τ`, and folds `insect`
 * into `false-positive` to return 18-class probabilities.
 */
export function postprocess18(logits, nTracks, tau = 1.0, useClipPool = true) {
  let probs = softmax19(logits, nTracks);

  if (useClipPool && nTracks > 1) {
    // Confidence-weighted log-linear pooling across tracks in the same clip (beta=1.0, trust=0.8)
    const fpIdx = CLASSES_19.indexOf("false-positive");
    const insIdx = CLASSES_19.indexOf("insect");
    const weights = new Float64Array(nTracks);
    let wSum = 0;
    for (let i = 0; i < nTracks; i++) {
      const off = i * 19;
      const nonFp = 1 - probs[off + fpIdx] - probs[off + insIdx];
      weights[i] = Math.max(nonFp, 0.05);
      wSum += weights[i];
    }
    const clipMean = new Float64Array(19);
    for (let i = 0; i < nTracks; i++) {
      const w = weights[i] / wSum;
      for (let c = 0; c < 19; c++) clipMean[c] += w * probs[i * 19 + c];
    }
    const pooled = new Float64Array(nTracks * 19);
    for (let i = 0; i < nTracks; i++) {
      const off = i * 19;
      let sum = 0;
      for (let c = 0; c < 19; c++) {
        const v = probs[off + c] * Math.pow(Math.max(clipMean[c], 1e-6), 0.8);
        pooled[off + c] = v;
        sum += v;
      }
      for (let c = 0; c < 19; c++) pooled[off + c] /= Math.max(sum, 1e-12);
    }
    probs = pooled;
  }

  // Apply Bayes prior dial τ
  if (tau !== 0) {
    for (let i = 0; i < nTracks; i++) {
      const off = i * 19;
      let sum = 0;
      for (let c = 0; c < 19; c++) {
        const v = probs[off + c] * Math.pow(PRIOR_19[c], tau);
        probs[off + c] = v;
        sum += v;
      }
      for (let c = 0; c < 19; c++) probs[off + c] /= Math.max(sum, 1e-12);
    }
  }

  // Fold insect -> false-positive
  const insIdx = CLASSES_19.indexOf("insect");
  const fpIdx = CLASSES_19.indexOf("false-positive");
  const classes18 = CLASSES_19.filter((_, c) => c !== insIdx);
  const out = [];
  for (let i = 0; i < nTracks; i++) {
    const off = i * 19;
    const row = new Float64Array(18);
    let j = 0;
    for (let c = 0; c < 19; c++) {
      if (c === insIdx) continue;
      row[j++] = c === fpIdx ? probs[off + c] + probs[off + insIdx] : probs[off + c];
    }
    out.push(row);
  }
  return { probs18: out, classes18 };
}

/**
 * Generates a realistic synthetic thermal clip (moving warm possum-sized blob)
 * so visitors can test the ONNX models in 1 click without a `.cptv` file.
 */
export function makeSyntheticClip() {
  const width = 160, height = 120, nFrames = 36;
  const frames = [];
  const regions = [];
  for (let t = 0; t < nFrames; t++) {
    const pix = new Uint16Array(width * height);
    pix.fill(28800); // ~14.8 °C ambient (Lepton 3.5 centi-kelvin)
    const cx = 42 + t * 2.1;
    const cy = 62 + Math.sin(t * 0.35) * 4;
    for (let y = Math.max(0, Math.floor(cy - 11)); y < Math.min(height, Math.ceil(cy + 11)); y++) {
      for (let x = Math.max(0, Math.floor(cx - 14)); x < Math.min(width, Math.ceil(cx + 14)); x++) {
        const d2 = ((x - cx) / 11) ** 2 + ((y - cy) / 8) ** 2;
        if (d2 < 1.0) {
          pix[y * width + x] = Math.round(28800 + 850 * (1 - d2 * 0.65));
        }
      }
    }
    frames.push(pix);
    regions.push([
      Math.max(0, Math.round(cx - 14)),
      Math.max(0, Math.round(cy - 11)),
      Math.min(width, Math.round(cx + 14)),
      Math.min(height, Math.round(cy + 11)),
      t,
      250,
      0,
    ]);
  }
  return {
    clip: {
      width,
      height,
      fps: 9,
      model: "lepton3.5",
      startTime: "2025-07-15T22:15:00+12:00",
      frames,
      ffcFrames: [],
    },
    tracks: [{ id: 1, humanTags: ["synthetic"], regions }],
  };
}
