//! TVAC v8.3 self-contained Rust end-to-end edge CLI.
//!
//! Pipeline:
//! `.cptv` -> pure-Rust decode -> `ThermalCenterNet` ONNX -> constant-velocity
//! tracker -> `v3` tubes + 76 physics -> `convnext-atto` ONNX -> optional
//! `ClipCrossTrackTransformer` ONNX -> Bayes prior dial `tau` -> JSON output.

mod cptv;
mod detect;
mod prep;

use anyhow::Result;
use clap::Parser;
use ort::environment::Environment;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};
use ort::session::Session;
use ort::value::Tensor;
use serde::Serialize;
use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(name = "tvac-edge", about = "TVAC v8.3 Rust end-to-end edge runner")]
struct Args {
    /// Path to ThermalCenterNet ONNX (`detector.onnx` or `detector_int8.onnx`).
    #[arg(long)]
    detector: PathBuf,

    /// Path to student classifier ONNX (`atto.onnx` or `atto_int8.onnx`).
    #[arg(long)]
    classifier: PathBuf,

    /// Optional path to ClipCrossTrackTransformer ONNX (`cross_track.onnx`).
    #[arg(long)]
    cross_track: Option<PathBuf>,

    /// Run ThermalCenterNet every Nth frame and linearly interpolate in between.
    #[arg(long, default_value_t = 1)]
    stride: usize,

    /// CenterNet heatmap peak score threshold.
    #[arg(long, default_value_t = 0.30)]
    score_thresh: f32,

    /// Minimum matched frames to keep a track.
    #[arg(long, default_value_t = 5)]
    min_hits: usize,

    /// Maximum missed frames before closing an active track.
    #[arg(long, default_value_t = 6)]
    max_age: usize,

    /// Detector ONNX batch size (frames per inference call).
    #[arg(long, default_value_t = 16)]
    det_batch: usize,

    /// Number of tube frames expected by classifier (16 for atto/nano, 32 for ViT).
    #[arg(long, default_value_t = 16)]
    tube_frames: usize,

    /// Bayes prior exponent tau (1.0 = calibrated prior, 0.0 = balanced).
    #[arg(long, default_value_t = 1.0)]
    tau: f64,

    /// Intra-op CPU threads for ONNX Runtime.
    #[arg(long, default_value_t = 4)]
    threads: usize,

    /// Number of warmup passes before timed benchmark runs.
    #[arg(long, default_value_t = 0)]
    warmup: usize,

    /// Number of timed repetitions per clip (for benchmarking).
    #[arg(long, default_value_t = 1)]
    repeats: usize,

    /// One or more `.cptv` thermal clips to process end-to-end.
    #[arg(required = true)]
    clips: Vec<PathBuf>,
}

#[derive(Debug, Serialize)]
struct ClassProb {
    label: &'static str,
    prob: f64,
}

#[derive(Debug, Serialize)]
struct TrackResult {
    track_id: usize,
    n_frames: usize,
    det_score: f32,
    label: &'static str,
    confidence: f64,
    top3: Vec<ClassProb>,
}

#[derive(Debug, Serialize)]
struct TimingsMs {
    decode_ms: f64,
    bg_ms: f64,
    detect_ms: f64,
    track_ms: f64,
    prep_ms: f64,
    classify_ms: f64,
    xtrack_ms: f64,
    total_ms: f64,
}

#[derive(Debug, Serialize)]
struct ClipResult {
    clip: String,
    n_frames: usize,
    n_keyframes: usize,
    tracks: Vec<TrackResult>,
    timings: TimingsMs,
}

fn load_session(env: &Environment, path: &PathBuf, threads: usize) -> Result<Session> {
    let sess = Session::builder(env)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_auto_device(AutoDevicePolicy::PreferCPU)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_execution_providers([ort::ep::CPU::default().with_arena_allocator(true).build()])
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_intra_threads(threads)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_inter_threads(1)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .commit_from_file(path)
        .map_err(|e| anyhow::anyhow!("failed to load ONNX model {}: {e}", path.display()))?;
    Ok(sess)
}

fn build_xtrack_inputs(logits: &[f32], phys_all: &[[f32; prep::N_PHYSICS]]) -> (Vec<f32>, Vec<f32>) {
    let n = phys_all.len();
    let probs = prep::softmax19(logits, n);
    let mut logp = vec![0.0f32; n * 19];
    let mut geo = vec![0.0f32; n * 8];
    let ln19 = (19.0f64).ln();

    // Column indices in V8_PHYSICS_COLUMNS for GEO_COLUMNS:
    // start_t(23), duration(1), x_mean(19), y_mean(18), x_range(16), y_range(17), n_points(0)
    const GEO_IDX: [usize; 7] = [23, 1, 19, 18, 16, 17, 0];

    for i in 0..n {
        let off = i * 19;
        let mut lp = [0.0f64; 19];
        let mut lp_mean = 0.0f64;
        let mut ent = 0.0f64;
        for c in 0..19 {
            let p = probs[off + c].clamp(1e-7, 1.0);
            lp[c] = p.ln();
            lp_mean += lp[c];
            ent -= p * lp[c];
        }
        lp_mean /= 19.0;
        for c in 0..19 {
            logp[off + c] = (lp[c] - lp_mean) as f32;
        }
        let goff = i * 8;
        for (k, &pi) in GEO_IDX.iter().enumerate() {
            let v = phys_all[i][pi];
            geo[goff + k] = if v.is_finite() { v } else { 0.0 };
        }
        geo[goff + 7] = (ent / ln19) as f32;
    }

    // Clip-relative normalization for start_t (col 0) and log1p for duration/n_points
    let min_t = (0..n)
        .map(|i| geo[i * 8])
        .fold(f32::INFINITY, f32::min);
    for i in 0..n {
        let goff = i * 8;
        geo[goff] = ((geo[goff] - min_t) / 30.0).clamp(0.0, 2.0);
        geo[goff + 1] = (geo[goff + 1].max(0.0) + 1.0).ln() / 4.0;
        geo[goff + 4] /= 160.0;
        geo[goff + 5] /= 120.0;
        geo[goff + 6] = (geo[goff + 6].max(0.0) + 1.0).ln() / 6.0;
    }

    (logp, geo)
}

fn run_clip(
    path: &PathBuf,
    args: &Args,
    det_sess: &mut Session,
    cls_sess: &mut Session,
    xt_sess: &mut Option<Session>,
) -> Result<ClipResult> {
    let t_total = Instant::now();

    let t0 = Instant::now();
    let clip = cptv::decode_cptv_file(path)?;
    let decode_ms = t0.elapsed().as_secs_f64() * 1e3;

    if clip.frames.is_empty() {
        return Ok(ClipResult {
            clip: path.display().to_string(),
            n_frames: 0,
            n_keyframes: 0,
            tracks: Vec::new(),
            timings: TimingsMs {
                decode_ms,
                bg_ms: 0.0,
                detect_ms: 0.0,
                track_ms: 0.0,
                prep_ms: 0.0,
                classify_ms: 0.0,
                xtrack_ms: 0.0,
                total_ms: t_total.elapsed().as_secs_f64() * 1e3,
            },
        });
    }

    let t1 = Instant::now();
    let scale = prep::kelvin_scale(&clip.frames[0]);
    let bg = prep::clip_background(&clip.frames, &clip.ffc_frames);
    let bg_zero = prep::background_zero(&bg);
    let bg_ms = t1.elapsed().as_secs_f64() * 1e3;

    // 1. Detect on keyframes (every `stride` non-FFC frames)
    let t2 = Instant::now();
    let ffc: HashSet<usize> = clip.ffc_frames.iter().copied().collect();
    let stride = args.stride.max(1);
    let mut key_indices = Vec::new();
    for i in (0..clip.frames.len()).step_by(stride) {
        if !ffc.contains(&i) {
            key_indices.push(i);
        }
    }
    if let Some(last) = (0..clip.frames.len()).rev().find(|i| !ffc.contains(i)) {
        if key_indices.last() != Some(&last) {
            key_indices.push(last);
        }
    }

    let mut key_dets = Vec::with_capacity(key_indices.len());
    let frame_elems = 3 * detect::IN_H * detect::IN_W;
    let out_plane = detect::OUT_H * detect::OUT_W;
    for chunk in key_indices.chunks(args.det_batch.max(1)) {
        let b = chunk.len();
        let mut batch = Vec::with_capacity(b * frame_elems);
        for &fi in chunk {
            batch.extend_from_slice(&detect::build_frame_tensor(
                &clip.frames,
                fi,
                &bg_zero,
                scale,
                2,
            ));
        }
        let inp = Tensor::from_array(([b, 3, detect::IN_H, detect::IN_W], batch))?;
        let outputs = det_sess.run(ort::inputs!["frames" => inp])?;
        let (_, hm_slice) = outputs["hm_logits"].try_extract_tensor::<f32>()?;
        let (_, wh_slice) = outputs["wh"].try_extract_tensor::<f32>()?;
        let (_, off_slice) = outputs["off"].try_extract_tensor::<f32>()?;
        for bi in 0..b {
            let hm_b = &hm_slice[bi * out_plane..(bi + 1) * out_plane];
            let wh_b = &wh_slice[bi * 2 * out_plane..(bi + 1) * 2 * out_plane];
            let off_b = &off_slice[bi * 2 * out_plane..(bi + 1) * 2 * out_plane];
            key_dets.push(detect::decode_heatmap(
                hm_b,
                wh_b,
                off_b,
                args.score_thresh,
                8,
            ));
        }
    }
    let detect_ms = t2.elapsed().as_secs_f64() * 1e3;

    // 2. Interpolate (if stride > 1) & associate into tracks
    let t3 = Instant::now();
    let per_frame = detect::interpolate_strided(
        clip.frames.len(),
        &key_indices,
        &key_dets,
        &clip.ffc_frames,
    );
    let tracks = detect::associate_detections(
        &per_frame,
        args.max_age,
        args.min_hits,
        28.0,
        0.05,
    );
    let track_ms = t3.elapsed().as_secs_f64() * 1e3;

    // 3. Extract v3 tubes + 76 physics features
    let t4 = Instant::now();
    let mut tubes = Vec::with_capacity(tracks.len());
    let mut phys_all = Vec::with_capacity(tracks.len());
    for tr in &tracks {
        tubes.push(prep::extract_track_tube_v3(
            &clip,
            &tr.regions,
            scale,
            &bg_zero,
            args.tube_frames,
        ));
        phys_all.push(prep::extract_physics_v8(&clip, &tr.regions, scale));
    }
    let prep_ms = t4.elapsed().as_secs_f64() * 1e3;

    // 4. Classify each track with convnext-atto ONNX
    let t5 = Instant::now();
    let mut logits_all = Vec::with_capacity(tracks.len() * 19);
    for (tube, phys) in tubes.into_iter().zip(phys_all.iter()) {
        let crop_t = Tensor::from_array((
            [1usize, args.tube_frames, 3, prep::V3_VIEW, prep::V3_VIEW],
            tube,
        ))?;
        let phys_t = Tensor::from_array(([1usize, prep::N_PHYSICS], phys.to_vec()))?;
        let outputs = cls_sess.run(ort::inputs!["crops" => crop_t, "physics" => phys_t])?;
        let (_, lg) = outputs["logits"].try_extract_tensor::<f32>()?;
        logits_all.extend_from_slice(&lg[..19]);
    }
    let classify_ms = t5.elapsed().as_secs_f64() * 1e3;

    // 5. Optional ClipCrossTrackTransformer ONNX + postprocess18
    let t6 = Instant::now();
    let mut use_clip_pool = true;
    if let Some(xt) = xt_sess.as_mut() {
        if !tracks.is_empty() {
            let (logp, geo) = build_xtrack_inputs(&logits_all, &phys_all);
            let n = tracks.len();
            let lp_t = Tensor::from_array(([1usize, n, 19], logp))?;
            let geo_t = Tensor::from_array(([1usize, n, 8], geo))?;
            let outputs = xt.run(ort::inputs!["logp" => lp_t, "geo" => geo_t])?;
            let (_, refined) = outputs["logits"].try_extract_tensor::<f32>()?;
            logits_all.clear();
            logits_all.extend_from_slice(&refined[..n * 19]);
            use_clip_pool = false;
        }
    }
    let probs18 = prep::postprocess18(&logits_all, tracks.len(), args.tau, use_clip_pool);
    let xtrack_ms = t6.elapsed().as_secs_f64() * 1e3;

    let mut track_results = Vec::with_capacity(tracks.len());
    for (tr, p18) in tracks.iter().zip(probs18.iter()) {
        let mut order: Vec<usize> = (0..18).collect();
        order.sort_by(|&a, &b| p18[b].total_cmp(&p18[a]));
        let best = order[0];
        let top3 = order[..3]
            .iter()
            .map(|&c| ClassProb {
                label: prep::CLASSES_18[c],
                prob: (p18[c] * 10_000.0).round() / 10_000.0,
            })
            .collect();
        track_results.push(TrackResult {
            track_id: tr.id,
            n_frames: tr.regions.len(),
            det_score: (tr.mean_score * 1_000.0).round() / 1_000.0,
            label: prep::CLASSES_18[best],
            confidence: (p18[best] * 10_000.0).round() / 10_000.0,
            top3,
        });
    }

    Ok(ClipResult {
        clip: path.display().to_string(),
        n_frames: clip.frames.len(),
        n_keyframes: key_indices.len(),
        tracks: track_results,
        timings: TimingsMs {
            decode_ms,
            bg_ms,
            detect_ms,
            track_ms,
            prep_ms,
            classify_ms,
            xtrack_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1e3,
        },
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    let env = ort::init()
        .with_execution_providers([ort::ep::CPU::default().build()])
        .build()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut det_sess = load_session(&env, &args.detector, args.threads)?;
    let mut cls_sess = load_session(&env, &args.classifier, args.threads)?;
    let mut xt_sess = match &args.cross_track {
        Some(p) => Some(load_session(&env, p, args.threads)?),
        None => None,
    };

    for _ in 0..args.warmup {
        for clip in &args.clips {
            let _ = run_clip(clip, &args, &mut det_sess, &mut cls_sess, &mut xt_sess)?;
        }
    }

    let mut results = Vec::new();
    for _ in 0..args.repeats.max(1) {
        for clip in &args.clips {
            results.push(run_clip(
                clip,
                &args,
                &mut det_sess,
                &mut cls_sess,
                &mut xt_sess,
            )?);
        }
    }

    println!("{}", serde_json::to_string_pretty(&results)?);
    Ok(())
}
