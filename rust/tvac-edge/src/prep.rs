//! Radiometric `v3` 32-frame 3-channel 48x48 track-tube extraction, 76-feature
//! zero-leakage physics vector (`V8_PHYSICS_COLUMNS`), and 18-class Bayes prior
//! + clip-pooling post-processing.

use crate::cptv::CptvClip;
use crate::detect::median_u16;
use std::collections::{HashMap, HashSet};

pub const CENTI_K_PER_K: f32 = 100.0;
pub const COUNTS_PER_K: f32 = 49.5;
pub const RADIOMETRIC_MIN: f32 = 20_000.0;
pub const DT_LO_K: f32 = -2.0;
pub const DT_HI_K: f32 = 14.0;
pub const STRETCH_FLOOR_K: f32 = 0.5;
pub const V3_VIEW: usize = 48;
pub const V3_MIN_WINDOW: f32 = 32.0;
pub const V3_BOX_SCALE: f32 = 1.4;
pub const N_PHYSICS: usize = 76;

pub const CLASSES_18: [&str; 18] = [
    "bird",
    "cat",
    "chicken",
    "deer",
    "dog",
    "false-positive",
    "hedgehog",
    "human",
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

pub const PRIOR_19: [f64; 19] = [
    0.23247678, 0.02068225, 0.02088818, 0.00090063, 0.00477359, 0.27810873,
    0.01676711, 0.05507244, 0.00791463, 0.01269070, 0.06055065, 0.03651895,
    0.00178141, 0.04540368, 0.16955423, 0.00741345, 0.01362111, 0.00487035,
    0.01001857,
];

fn percentile_f64(vals: &[f64], q: f64) -> f64 {
    if vals.is_empty() {
        return f64::NAN;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let pos = (q / 100.0) * (s.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    s[lo] + (s[hi] - s[lo]) * (pos - lo as f64)
}

fn percentile_f32(vals: &[f32], q: f32) -> f32 {
    if vals.is_empty() {
        return f32::NAN;
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let pos = (q / 100.0) * (s.len() - 1) as f32;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    s[lo] + (s[hi] - s[lo]) * (pos - lo as f32)
}

fn median_f64(vals: &[f64]) -> f64 {
    percentile_f64(vals, 50.0)
}

fn linspace_idx(n_src: usize, n_out: usize) -> Vec<usize> {
    if n_out == 0 {
        return Vec::new();
    }
    if n_out == 1 {
        return vec![0];
    }
    (0..n_out)
        .map(|i| (((i * (n_src - 1)) as f64) / ((n_out - 1) as f64)).round() as usize)
        .collect()
}

pub fn kelvin_scale(frame0: &[u16]) -> f32 {
    if median_u16(frame0) > RADIOMETRIC_MIN {
        CENTI_K_PER_K
    } else {
        COUNTS_PER_K
    }
}

/// Computes the per-pixel temporal median background across up to 40 non-FFC frames.
pub fn clip_background(frames: &[Vec<u16>], ffc_frames: &[usize]) -> Vec<f32> {
    let ffc: HashSet<usize> = ffc_frames.iter().copied().collect();
    let mut keep: Vec<usize> = (0..frames.len()).filter(|i| !ffc.contains(i)).collect();
    if keep.is_empty() {
        keep = (0..frames.len()).collect();
    }
    let n = keep.len().min(40);
    let pick = linspace_idx(keep.len(), n);
    let n_pix = frames[0].len();
    let mut bg = vec![0.0f32; n_pix];
    let mut col = vec![0u16; n];
    for p in 0..n_pix {
        for (k, &pk) in pick.iter().enumerate() {
            col[k] = frames[keep[pk]][p];
        }
        col.sort_unstable();
        bg[p] = if n & 1 == 1 {
            col[n / 2] as f32
        } else {
            0.5 * (col[n / 2 - 1] as f32 + col[n / 2] as f32)
        };
    }
    bg
}

pub fn background_zero(bg: &[f32]) -> Vec<f32> {
    let med = percentile_f32(bg, 50.0);
    bg.iter().map(|&v| v - med).collect()
}

fn resize_bilinear(src: &[f32], src_side: usize, dst_side: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; dst_side * dst_side];
    let s = src_side as f32 / dst_side as f32;
    let max_idx = (src_side - 1) as f32;
    for y in 0..dst_side {
        let fy = ((y as f32 + 0.5) * s - 0.5).clamp(0.0, max_idx);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_side - 1);
        let wy = fy - y0 as f32;
        for x in 0..dst_side {
            let fx = ((x as f32 + 0.5) * s - 0.5).clamp(0.0, max_idx);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_side - 1);
            let wx = fx - x0 as f32;
            let v00 = src[y0 * src_side + x0];
            let v01 = src[y0 * src_side + x1];
            let v10 = src[y1 * src_side + x0];
            let v11 = src[y1 * src_side + x1];
            dst[y * dst_side + x] =
                (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy) + (v10 * (1.0 - wx) + v11 * wx) * wy;
        }
    }
    dst
}

/// Extracts a `(n_out, 3, 48, 48)` uint8 `v3` radiometric track tube.
pub fn extract_track_tube_v3(
    clip: &CptvClip,
    regions: &[[i32; 5]],
    scale: f32,
    bg_zero: &[f32],
    n_out: usize,
) -> Vec<u8> {
    let sides: Vec<f32> = regions
        .iter()
        .map(|r| (r[2] - r[0]).max(r[3] - r[1]) as f32)
        .collect();
    let win = V3_MIN_WINDOW.max(V3_BOX_SCALE * percentile_f32(&sides, 50.0));
    let span = (win.round() as usize).max(1);
    let pick = linspace_idx(regions.len(), n_out);
    let plane = V3_VIEW * V3_VIEW;

    let mut dt_all = vec![0.0f32; n_out * plane];
    let mut warm_all = vec![0.0f32; n_out * plane];
    let mut f_meds: HashMap<usize, f32> = HashMap::new();
    let mut cut_d = vec![0.0f32; span * span];
    let mut cut_m = vec![0.0f32; span * span];

    for (t, &pi) in pick.iter().enumerate() {
        let r = regions[pi];
        let frame = (r[4] as usize).min(clip.frames.len() - 1);
        let f = &clip.frames[frame];
        let f_med = *f_meds.entry(frame).or_insert_with(|| median_u16(f));
        let cx = 0.5 * (r[0] + r[2]) as f32;
        let cy = 0.5 * (r[1] + r[3]) as f32;
        let x0 = (cx - 0.5 * span as f32).round() as i32;
        let y0 = (cy - 0.5 * span as f32).round() as i32;

        cut_d.fill(0.0);
        cut_m.fill(0.0);
        let inv_scale = 1.0 / scale;
        for dy in 0..span {
            let sy = y0 + dy as i32;
            if sy < 0 || sy >= clip.height as i32 {
                continue;
            }
            let sy_u = sy as usize;
            for dx in 0..span {
                let sx = x0 + dx as i32;
                if sx < 0 || sx >= clip.width as i32 {
                    continue;
                }
                let p = sy_u * clip.width + sx as usize;
                let centred = f[p] as f32 - f_med;
                cut_d[dy * span + dx] = centred * inv_scale;
                cut_m[dy * span + dx] = (centred - bg_zero[p]) * inv_scale;
            }
        }
        let res_d = resize_bilinear(&cut_d, span, V3_VIEW);
        let res_m = resize_bilinear(&cut_m, span, V3_VIEW);
        dt_all[t * plane..(t + 1) * plane].copy_from_slice(&res_d);
        warm_all[t * plane..(t + 1) * plane].copy_from_slice(&res_m);
    }

    let dt_lo = percentile_f32(&dt_all, 50.0);
    let dt_hi = (percentile_f32(&dt_all, 99.5) - dt_lo).max(STRETCH_FLOOR_K);
    let warm_hi = percentile_f32(&warm_all, 99.5).max(STRETCH_FLOOR_K);

    let mut out = vec![0u8; n_out * 3 * plane];
    for t in 0..n_out {
        let src_off = t * plane;
        let dst_off = t * 3 * plane;
        for p in 0..plane {
            let d = dt_all[src_off + p];
            let m = warm_all[src_off + p];
            let c0 = ((d - DT_LO_K) / (DT_HI_K - DT_LO_K)).clamp(0.0, 1.0);
            let c1 = ((d - dt_lo) / dt_hi).clamp(0.0, 1.0);
            let c2 = (m / warm_hi).clamp(0.0, 1.0);
            out[dst_off + p] = (c0 * 255.0).round() as u8;
            out[dst_off + plane + p] = (c1 * 255.0).round() as u8;
            out[dst_off + 2 * plane + p] = (c2 * 255.0).round() as u8;
        }
    }
    out
}

/// Extracts the 76-feature `V8_PHYSICS_COLUMNS` vector matching `tvac_prep.js`.
pub fn extract_physics_v8(clip: &CptvClip, regions: &[[i32; 5]], scale: f32) -> [f32; N_PHYSICS] {
    let mut out = [f32::NAN; N_PHYSICS];
    let fps = if clip.fps > 0.0 { clip.fps as f64 } else { 9.0 };
    let w = clip.width as f64;
    let h = clip.height as f64;

    // Context features (indices 63..67)
    out[63] = if (scale - CENTI_K_PER_K).abs() < 1e-3 { 1.0 } else { 0.0 };
    out[64] = if clip.model.contains("3.5") { 1.0 } else { 0.0 };
    let angle = 2.0 * std::f64::consts::PI * clip.utc_hour / 24.0;
    out[65] = angle.sin() as f32;
    out[66] = angle.cos() as f32;

    // Heat features over up to 64 sampled frames (indices 67..74)
    let n_samp = regions.len().min(64);
    let pick = linspace_idx(regions.len(), n_samp);
    let mut dt_max = Vec::with_capacity(n_samp);
    let mut dt_mean = Vec::with_capacity(n_samp);
    let mut dt_frames = Vec::with_capacity(n_samp);
    for &pi in &pick {
        let r = regions[pi];
        let frame = (r[4] as usize).min(clip.frames.len() - 1);
        let f = &clip.frames[frame];
        let f_med = median_u16(f) as f64;
        let xs = r[0].clamp(0, clip.width as i32) as usize;
        let xe = r[2].max(r[0] + 1).clamp(0, clip.width as i32) as usize;
        let ys = r[1].clamp(0, clip.height as i32) as usize;
        let ye = r[3].max(r[1] + 1).clamp(0, clip.height as i32) as usize;
        let mut vals = Vec::new();
        for y in ys..ye {
            for x in xs..xe {
                vals.push(f[y * clip.width + x]);
            }
        }
        if vals.is_empty() {
            continue;
        }
        let b_med = median_u16(&vals);
        let mut b_max = 0u16;
        let mut hot_sum = 0.0f64;
        let mut hot_n = 0usize;
        for &v in &vals {
            if v > b_max {
                b_max = v;
            }
            if v as f32 >= b_med {
                hot_sum += v as f64;
                hot_n += 1;
            }
        }
        dt_max.push((b_max as f64 - f_med) / scale as f64);
        dt_mean.push((hot_sum / hot_n.max(1) as f64 - f_med) / scale as f64);
        dt_frames.push(frame as f64);
    }
    if !dt_max.is_empty() {
        out[67] = median_f64(&dt_max) as f32;
        out[68] = percentile_f64(&dt_max, 90.0) as f32;
        out[69] = median_f64(&dt_mean) as f32;
    }
    let ffc_set: HashSet<usize> = clip.ffc_frames.iter().copied().collect();
    let ffc_hits = regions
        .iter()
        .filter(|r| ffc_set.contains(&(r[4] as usize)))
        .count();
    out[70] = (ffc_hits as f64 / regions.len().max(1) as f64) as f32;

    // Pre-track ΔT (index 71)
    let start_frame = regions[0][4].max(0) as usize;
    if start_frame >= 3 {
        let pre_f = &clip.frames[start_frame.saturating_sub(5)];
        let pre_med = median_u16(pre_f) as f64;
        let r0 = regions[0];
        let xs = r0[0].clamp(0, clip.width as i32) as usize;
        let xe = r0[2].max(r0[0] + 1).clamp(0, clip.width as i32) as usize;
        let ys = r0[1].clamp(0, clip.height as i32) as usize;
        let ye = r0[3].max(r0[1] + 1).clamp(0, clip.height as i32) as usize;
        let mut p_max: Option<u16> = None;
        for y in ys..ye {
            for x in xs..xe {
                let v = pre_f[y * clip.width + x];
                p_max = Some(p_max.map_or(v, |m| m.max(v)));
            }
        }
        if let Some(m) = p_max {
            out[71] = ((m as f64 - pre_med) / scale as f64) as f32;
        }
    }

    // Linear ΔT trend (index 72)
    if dt_max.len() >= 3 {
        let t0 = dt_frames[0];
        let ts: Vec<f64> = dt_frames.iter().map(|&f| (f - t0) / 9.0).collect();
        let t_mean = ts.iter().sum::<f64>() / ts.len() as f64;
        let y_mean = dt_max.iter().sum::<f64>() / dt_max.len() as f64;
        let (mut num, mut den) = (0.0, 0.0);
        for i in 0..ts.len() {
            let dt = ts[i] - t_mean;
            num += dt * (dt_max[i] - y_mean);
            den += dt * dt;
        }
        if den > 1e-9 {
            out[72] = (num / den) as f32;
        }
    }

    // Motion features (indices 0..24, 74, 75)
    if regions.len() >= 2 {
        let cx: Vec<f64> = regions.iter().map(|r| 0.5 * (r[0] + r[2]) as f64).collect();
        let cy: Vec<f64> = regions.iter().map(|r| 0.5 * (r[1] + r[3]) as f64).collect();
        let fr: Vec<f64> = regions.iter().map(|r| r[4] as f64).collect();
        let m = regions.len() - 1;
        let (mut v, mut step, mut dx_a, mut dy_a, mut dt_a) = (
            Vec::with_capacity(m),
            Vec::with_capacity(m),
            Vec::with_capacity(m),
            Vec::with_capacity(m),
            Vec::with_capacity(m),
        );
        for i in 1..regions.len() {
            let dti = (fr[i] - fr[i - 1]).max(1.0) / fps;
            let dxi = cx[i] - cx[i - 1];
            let dyi = cy[i] - cy[i - 1];
            let si = dxi.hypot(dyi);
            dt_a.push(dti);
            dx_a.push(dxi);
            dy_a.push(dyi);
            step.push(si);
            v.push(si / dti);
        }
        let path: f64 = step.iter().sum();
        let v_mean = v.iter().sum::<f64>() / v.len() as f64;
        let v_var = v.iter().map(|&x| (x - v_mean).powi(2)).sum::<f64>() / v.len() as f64;
        let mut dv = Vec::new();
        for i in 1..v.len() {
            dv.push((v[i] - v[i - 1]).abs() / dt_a[i]);
        }
        if dv.is_empty() {
            dv.push(0.0);
        }

        let mut headings = Vec::new();
        let mut moving = 0usize;
        for i in 0..step.len() {
            if step[i] > 0.5 {
                moving += 1;
                headings.push(dy_a[i].atan2(dx_a[i]));
            }
        }
        let mut turns = Vec::new();
        if headings.len() > 2 {
            for i in 1..headings.len() {
                let mut diff = headings[i] - headings[i - 1];
                while diff > std::f64::consts::PI {
                    diff -= 2.0 * std::f64::consts::PI;
                }
                while diff < -std::f64::consts::PI {
                    diff += 2.0 * std::f64::consts::PI;
                }
                turns.push(diff.abs());
            }
        } else {
            turns.push(0.0);
        }

        let nz_dy: Vec<f64> = dy_a.iter().copied().filter(|&d| d.abs() >= 0.25).collect();
        let mut flips = 0usize;
        for i in 1..nz_dy.len() {
            if nz_dy[i].signum() != nz_dy[i - 1].signum() {
                flips += 1;
            }
        }
        out[74] = if nz_dy.len() >= 2 {
            (flips as f64 / (nz_dy.len() - 1) as f64) as f32
        } else {
            0.0
        };

        out[0] = regions.len() as f32;
        out[1] = ((fr[fr.len() - 1] - fr[0]) / fps) as f32;
        out[2] = (1.0 - regions.len() as f64 / (fr[fr.len() - 1] - fr[0] + 1.0).max(1.0)) as f32;
        out[3] = v_mean as f32;
        let v_med = median_f64(&v);
        out[4] = v_med as f32;
        out[5] = percentile_f64(&v, 10.0) as f32;
        out[6] = percentile_f64(&v, 90.0) as f32;
        out[7] = v.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32;
        out[8] = v_var.sqrt() as f32;
        out[9] = median_f64(&dv) as f32;
        out[10] = percentile_f64(&dv, 90.0) as f32;
        out[11] = (turns.iter().sum::<f64>() / turns.len() as f64) as f32;
        out[12] = median_f64(&turns) as f32;
        out[13] = ((cx[cx.len() - 1] - cx[0]).hypot(cy[cy.len() - 1] - cy[0]) / path.max(1e-3))
            as f32;
        out[14] = path as f32;
        out[15] = (1.0 - moving as f64 / step.len() as f64) as f32;
        let cx_min = cx.iter().copied().fold(f64::INFINITY, f64::min);
        let cx_max = cx.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let cy_min = cy.iter().copied().fold(f64::INFINITY, f64::min);
        let cy_max = cy.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        out[16] = (cx_max - cx_min) as f32;
        out[17] = (cy_max - cy_min) as f32;
        out[18] = (cy.iter().sum::<f64>() / cy.len() as f64 / h) as f32;
        out[19] = (cx.iter().sum::<f64>() / cx.len() as f64 / w) as f32;
        let sum_dx: f64 = dx_a.iter().map(|d| d.abs()).sum();
        let sum_dy: f64 = dy_a.iter().map(|d| d.abs()).sum();
        out[20] = (sum_dy / sum_dx.max(1e-3)) as f32;
        let edge = |x: f64, y: f64| x.min(w - 1.0 - x).min(y).min(h - 1.0 - y);
        out[21] = edge(cx[0], cy[0]) as f32;
        out[22] = edge(cx[cx.len() - 1], cy[cy.len() - 1]) as f32;
        out[23] = (fr[0] / fps) as f32;

        let ws: Vec<f64> = regions
            .iter()
            .map(|r| ((r[2] - r[0]).max(1)) as f64)
            .collect();
        let hs: Vec<f64> = regions
            .iter()
            .map(|r| ((r[3] - r[1]).max(1)) as f64)
            .collect();
        let body_len = (median_f64(&ws) * median_f64(&hs)).sqrt();
        if body_len > 0.0 {
            out[75] = (v_med / body_len) as f32;
        }
    }

    out
}

pub fn softmax19(logits: &[f32], n_tracks: usize) -> Vec<f64> {
    let mut probs = vec![0.0f64; n_tracks * 19];
    for i in 0..n_tracks {
        let off = i * 19;
        let mx = logits[off..off + 19]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut sum = 0.0f64;
        for c in 0..19 {
            let e = ((logits[off + c] as f64) - mx).exp();
            probs[off + c] = e;
            sum += e;
        }
        for c in 0..19 {
            probs[off + c] /= sum.max(1e-12);
        }
    }
    probs
}

/// Applies optional same-clip pooling, Bayes prior dial `tau`, and folds
/// `insect` (index 8) into `false-positive` (index 5) -> 18-class probabilities.
pub fn postprocess18(
    logits: &[f32],
    n_tracks: usize,
    tau: f64,
    use_clip_pool: bool,
) -> Vec<[f64; 18]> {
    let mut probs = softmax19(logits, n_tracks);
    const FP_IDX: usize = 5;
    const INS_IDX: usize = 8;

    if use_clip_pool && n_tracks > 1 {
        let mut weights = vec![0.0f64; n_tracks];
        let mut w_sum = 0.0f64;
        for i in 0..n_tracks {
            let off = i * 19;
            let non_fp = 1.0 - probs[off + FP_IDX] - probs[off + INS_IDX];
            weights[i] = non_fp.max(0.05);
            w_sum += weights[i];
        }
        let mut clip_mean = [0.0f64; 19];
        for i in 0..n_tracks {
            let w = weights[i] / w_sum;
            for c in 0..19 {
                clip_mean[c] += w * probs[i * 19 + c];
            }
        }
        for i in 0..n_tracks {
            let off = i * 19;
            let mut sum = 0.0f64;
            for c in 0..19 {
                let v = probs[off + c] * clip_mean[c].max(1e-6).powf(0.8);
                probs[off + c] = v;
                sum += v;
            }
            for c in 0..19 {
                probs[off + c] /= sum.max(1e-12);
            }
        }
    }

    if tau != 0.0 {
        for i in 0..n_tracks {
            let off = i * 19;
            let mut sum = 0.0f64;
            for c in 0..19 {
                let v = probs[off + c] * PRIOR_19[c].powf(tau);
                probs[off + c] = v;
                sum += v;
            }
            for c in 0..19 {
                probs[off + c] /= sum.max(1e-12);
            }
        }
    }

    let mut out = Vec::with_capacity(n_tracks);
    for i in 0..n_tracks {
        let off = i * 19;
        let mut row = [0.0f64; 18];
        let mut j = 0;
        for c in 0..19 {
            if c == INS_IDX {
                continue;
            }
            row[j] = if c == FP_IDX {
                probs[off + c] + probs[off + INS_IDX]
            } else {
                probs[off + c]
            };
            j += 1;
        }
        out.push(row);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn postprocess_folds_insect_and_sums_to_one() {
        let logits = vec![0.0f32; 19];
        let p18 = postprocess18(&logits, 1, 1.0, false);
        let sum: f64 = p18[0].iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }
}
