//! Radiometric 3-channel frame tensor builder, stride-4 CenterNet heatmap
//! peak decoder, optional keyframe interpolation (`--stride`), and constant-
//! velocity multi-object tracker.

use std::collections::HashSet;

pub const IN_H: usize = 120;
pub const IN_W: usize = 160;
pub const STRIDE: usize = 4;
pub const OUT_H: usize = IN_H / STRIDE; // 30
pub const OUT_W: usize = IN_W / STRIDE; // 40

#[derive(Debug, Clone, Copy)]
pub struct Detection {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
    pub score: f32,
}

#[derive(Debug, Clone)]
pub struct Track {
    pub id: usize,
    /// `[x1, y1, x2, y2, frame_idx]`
    pub regions: Vec<[i32; 5]>,
    pub mean_score: f32,
}

pub fn median_u16(vals: &[u16]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s: Vec<u16> = vals.to_vec();
    let mid = s.len() / 2;
    s.select_nth_unstable(mid);
    if s.len() & 1 == 1 {
        s[mid] as f32
    } else {
        let hi = s[mid] as f32;
        let lo = *s[..mid].iter().max().unwrap_or(&s[mid]) as f32;
        0.5 * (lo + hi)
    }
}

/// Builds a `(3, 120, 160)` float32 radiometric tensor matching
/// `tvac.detect.centernet.build_frame_tensor`.
pub fn build_frame_tensor(
    frames: &[Vec<u16>],
    frame_idx: usize,
    bg_zero: &[f32],
    scale: f32,
    diff_lag: usize,
) -> Vec<f32> {
    let f = &frames[frame_idx];
    let n_pix = f.len();
    let f_med = median_u16(f);
    let prev_idx = frame_idx.saturating_sub(diff_lag);
    let fp = &frames[prev_idx];
    let fp_med = median_u16(fp);

    let mut out = vec![0.0f32; 3 * n_pix];
    let inv_s14 = 1.0 / (scale * 14.0);
    let inv_s6 = 1.0 / (scale * 6.0);
    for i in 0..n_pix {
        let centred = f[i] as f32 - f_med;
        let fp_centred = fp[i] as f32 - fp_med;
        out[i] = (centred * inv_s14).clamp(-0.5, 1.5);
        out[n_pix + i] = ((centred - bg_zero[i]) * inv_s14).clamp(-0.5, 1.5);
        out[2 * n_pix + i] = ((centred - fp_centred) * inv_s6).clamp(-1.0, 1.0);
    }
    out
}

/// Decodes one frame's `(hm_logits: 30x40, wh: 2x30x40, off: 2x30x40)` outputs
/// into bounding-box detections via 3x3 max-pool peak NMS.
pub fn decode_heatmap(
    hm_logits: &[f32],
    wh: &[f32],
    off: &[f32],
    score_thresh: f32,
    max_dets: usize,
) -> Vec<Detection> {
    let plane = OUT_H * OUT_W;
    let mut probs = vec![0.0f32; plane];
    for i in 0..plane {
        probs[i] = 1.0 / (1.0 + (-hm_logits[i]).exp());
    }

    let mut dets = Vec::new();
    for y in 0..OUT_H {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(OUT_H - 1);
        for x in 0..OUT_W {
            let idx = y * OUT_W + x;
            let p = probs[idx];
            if p < score_thresh {
                continue;
            }
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(OUT_W - 1);
            let mut is_peak = true;
            'nbr: for ny in y0..=y1 {
                for nx in x0..=x1 {
                    if probs[ny * OUT_W + nx] > p {
                        is_peak = false;
                        break 'nbr;
                    }
                }
            }
            if !is_peak {
                continue;
            }
            let ox = off[idx];
            let oy = off[plane + idx];
            let bw = wh[idx] * STRIDE as f32;
            let bh = wh[plane + idx] * STRIDE as f32;
            let cx = (x as f32 + ox) * STRIDE as f32;
            let cy = (y as f32 + oy) * STRIDE as f32;
            let bx1 = (cx - 0.5 * bw).round().clamp(0.0, (IN_W - 1) as f32) as i32;
            let by1 = (cy - 0.5 * bh).round().clamp(0.0, (IN_H - 1) as f32) as i32;
            let bx2 = (cx + 0.5 * bw)
                .round()
                .clamp((bx1 + 1) as f32, IN_W as f32) as i32;
            let by2 = (cy + 0.5 * bh)
                .round()
                .clamp((by1 + 1) as f32, IN_H as f32) as i32;
            dets.push(Detection {
                x1: bx1,
                y1: by1,
                x2: bx2,
                y2: by2,
                score: p,
            });
        }
    }
    dets.sort_by(|a, b| b.score.total_cmp(&a.score));
    dets.truncate(max_dets);
    dets
}

fn box_iou(a: (f32, f32, f32, f32), b: Detection) -> f32 {
    let ix1 = a.0.max(b.x1 as f32);
    let iy1 = a.1.max(b.y1 as f32);
    let ix2 = a.2.min(b.x2 as f32);
    let iy2 = a.3.min(b.y2 as f32);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = ((a.2 - a.0) * (a.3 - a.1)).max(0.0);
    let area_b = (((b.x2 - b.x1) * (b.y2 - b.y1)) as f32).max(0.0);
    inter / (area_a + area_b - inter).max(1e-6)
}

/// Linearly interpolates detections onto skipped frames when `stride > 1`.
pub fn interpolate_strided(
    n_frames: usize,
    key_indices: &[usize],
    key_dets: &[Vec<Detection>],
    ffc_frames: &[usize],
) -> Vec<Vec<Detection>> {
    let ffc: HashSet<usize> = ffc_frames.iter().copied().collect();
    let mut out = vec![Vec::new(); n_frames];
    for (&f, d) in key_indices.iter().zip(key_dets.iter()) {
        out[f] = d.clone();
    }
    for w in 0..key_indices.len().saturating_sub(1) {
        let f0 = key_indices[w];
        let f1 = key_indices[w + 1];
        if f1 <= f0 + 1 {
            continue;
        }
        let d0 = &key_dets[w];
        let d1 = &key_dets[w + 1];
        if d0.is_empty() || d1.is_empty() {
            continue;
        }
        let mut pairs = Vec::new();
        for (i, a) in d0.iter().enumerate() {
            let acx = 0.5 * (a.x1 + a.x2) as f32;
            let acy = 0.5 * (a.y1 + a.y2) as f32;
            let mut best: Option<(usize, f32)> = None;
            for (j, b) in d1.iter().enumerate() {
                let bcx = 0.5 * (b.x1 + b.x2) as f32;
                let bcy = 0.5 * (b.y1 + b.y2) as f32;
                let dist = (acx - bcx).hypot(acy - bcy);
                let iou = box_iou((a.x1 as f32, a.y1 as f32, a.x2 as f32, a.y2 as f32), *b);
                if iou >= 0.05 || dist <= 32.0 {
                    let cost = dist - 20.0 * iou;
                    if best.map_or(true, |(_, c)| cost < c) {
                        best = Some((j, cost));
                    }
                }
            }
            if let Some((j, _)) = best {
                pairs.push((i, j));
            }
        }
        let span = (f1 - f0) as f32;
        for f in (f0 + 1)..f1 {
            if ffc.contains(&f) {
                continue;
            }
            let alpha = (f - f0) as f32 / span;
            let mut interp = Vec::with_capacity(pairs.len());
            for &(i, j) in &pairs {
                let a = d0[i];
                let b = d1[j];
                let lerp = |u: i32, v: i32| ((1.0 - alpha) * u as f32 + alpha * v as f32).round() as i32;
                interp.push(Detection {
                    x1: lerp(a.x1, b.x1),
                    y1: lerp(a.y1, b.y1),
                    x2: lerp(a.x2, b.x2),
                    y2: lerp(a.y2, b.y2),
                    score: (1.0 - alpha) * a.score + alpha * b.score,
                });
            }
            out[f] = interp;
        }
    }
    out
}

struct ActiveTrack {
    id: usize,
    box_f: (f32, f32, f32, f32),
    vx: f32,
    vy: f32,
    age: usize,
    hits: usize,
    regions: Vec<[i32; 5]>,
    scores: Vec<f32>,
}

/// Associates per-frame detections into multi-object tracks via constant-
/// velocity IoU + centroid distance matching (mirrors `tvac.detect.tracker`).
pub fn associate_detections(
    per_frame: &[Vec<Detection>],
    max_age: usize,
    min_hits: usize,
    max_dist_px: f32,
    min_iou: f32,
) -> Vec<Track> {
    let mut active: Vec<ActiveTrack> = Vec::new();
    let mut finished: Vec<ActiveTrack> = Vec::new();
    let mut next_id = 1usize;

    for (frame_idx, dets) in per_frame.iter().enumerate() {
        let pred_boxes: Vec<(f32, f32, f32, f32)> = active
            .iter()
            .map(|t| {
                (
                    t.box_f.0 + t.vx,
                    t.box_f.1 + t.vy,
                    t.box_f.2 + t.vx,
                    t.box_f.3 + t.vy,
                )
            })
            .collect();

        // Build candidate (cost, track_idx, det_idx) edges and greedily assign
        // lowest-cost pairs (exact for small N animals/frame).
        let mut edges: Vec<(f32, usize, usize)> = Vec::new();
        for (ti, &pb) in pred_boxes.iter().enumerate() {
            let pcx = 0.5 * (pb.0 + pb.2);
            let pcy = 0.5 * (pb.1 + pb.3);
            for (di, &det) in dets.iter().enumerate() {
                let dcx = 0.5 * (det.x1 + det.x2) as f32;
                let dcy = 0.5 * (det.y1 + det.y2) as f32;
                let dist = (pcx - dcx).hypot(pcy - dcy);
                let iou = box_iou(pb, det);
                if iou >= min_iou || dist <= max_dist_px {
                    let cost = (1.0 - iou) + dist / max_dist_px.max(1.0);
                    edges.push((cost, ti, di));
                }
            }
        }
        edges.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut matched_t = vec![false; active.len()];
        let mut matched_d = vec![false; dets.len()];
        for &(_, ti, di) in &edges {
            if matched_t[ti] || matched_d[di] {
                continue;
            }
            matched_t[ti] = true;
            matched_d[di] = true;
            let det = dets[di];
            let tr = &mut active[ti];
            let old_cx = 0.5 * (tr.box_f.0 + tr.box_f.2);
            let old_cy = 0.5 * (tr.box_f.1 + tr.box_f.3);
            let new_cx = 0.5 * (det.x1 + det.x2) as f32;
            let new_cy = 0.5 * (det.y1 + det.y2) as f32;
            tr.vx = 0.6 * tr.vx + 0.4 * (new_cx - old_cx);
            tr.vy = 0.6 * tr.vy + 0.4 * (new_cy - old_cy);
            tr.box_f = (det.x1 as f32, det.y1 as f32, det.x2 as f32, det.y2 as f32);
            tr.age = 0;
            tr.hits += 1;
            tr.regions
                .push([det.x1, det.y1, det.x2, det.y2, frame_idx as i32]);
            tr.scores.push(det.score);
        }

        let mut still_active = Vec::with_capacity(active.len());
        for (ti, mut tr) in active.into_iter().enumerate() {
            if !matched_t[ti] {
                tr.age += 1;
                tr.box_f = (
                    tr.box_f.0 + tr.vx,
                    tr.box_f.1 + tr.vy,
                    tr.box_f.2 + tr.vx,
                    tr.box_f.3 + tr.vy,
                );
            }
            if tr.age <= max_age {
                still_active.push(tr);
            } else {
                finished.push(tr);
            }
        }
        active = still_active;

        for (di, &det) in dets.iter().enumerate() {
            if matched_d[di] {
                continue;
            }
            active.push(ActiveTrack {
                id: next_id,
                box_f: (det.x1 as f32, det.y1 as f32, det.x2 as f32, det.y2 as f32),
                vx: 0.0,
                vy: 0.0,
                age: 0,
                hits: 1,
                regions: vec![[det.x1, det.y1, det.x2, det.y2, frame_idx as i32]],
                scores: vec![det.score],
            });
            next_id += 1;
        }
    }

    finished.extend(active);
    finished
        .into_iter()
        .filter(|t| t.hits >= min_hits)
        .map(|t| {
            let mean_score =
                t.scores.iter().copied().sum::<f32>() / (t.scores.len().max(1) as f32);
            Track {
                id: t.id,
                regions: t.regions,
                mean_score,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_single_peak() {
        let mut hm = vec![-10.0f32; OUT_H * OUT_W];
        let mut wh = vec![0.0f32; 2 * OUT_H * OUT_W];
        let mut off = vec![0.5f32; 2 * OUT_H * OUT_W];
        let idx = 10 * OUT_W + 15;
        hm[idx] = 5.0; // sigmoid(5) ~= 0.993
        wh[idx] = 6.0;
        wh[OUT_H * OUT_W + idx] = 5.0;
        off[idx] = 0.0;
        off[OUT_H * OUT_W + idx] = 0.0;
        let dets = decode_heatmap(&hm, &wh, &off, 0.3, 8);
        assert_eq!(dets.len(), 1);
        assert!(dets[0].score > 0.99);
        assert_eq!(dets[0].x1, 48);
        assert_eq!(dets[0].x2, 72);
    }

    #[test]
    fn associate_moving_target() {
        let mut frames = Vec::new();
        for t in 0..8 {
            frames.push(vec![Detection {
                x1: 20 + t * 2,
                y1: 30,
                x2: 40 + t * 2,
                y2: 50,
                score: 0.9,
            }]);
        }
        let tracks = associate_detections(&frames, 6, 5, 28.0, 0.05);
        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks[0].regions.len(), 8);
    }
}
