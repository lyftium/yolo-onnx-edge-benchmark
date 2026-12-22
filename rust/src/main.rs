#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::hint::black_box;
use std::time::Instant;

use edge_kalman_tracker::{box_iou, BBox, Detection, EdgeKalmanTracker};

struct TargetSpec {
    gt_id: i32,
    class_id: i32,
    cx: f64,
    cy: f64,
    w: f64,
    h: f64,
    vx: f64,
    vy: f64,
}

struct FrameData {
    dets: Vec<Detection>,
    visible_gt: Vec<(i32, BBox)>,
}

/// Deterministic Xorshift64* + Box-Muller Gaussian PRNG (zero external crates).
struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    fn normal(&mut self, std_dev: f64) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos() * std_dev
    }
}

fn build_sequence(
    n_frames: usize,
    n_targets: usize,
    occ_start: usize,
    occ_len: usize,
) -> Vec<FrameData> {
    let mut rng = DeterministicRng::new(7);
    let mut targets = Vec::with_capacity(n_targets);
    for i in 0..n_targets {
        targets.push(TargetSpec {
            gt_id: (i + 1) as i32,
            class_id: (i % 2) as i32,
            cx: 70.0 + (i as f64) * 75.0,
            cy: 90.0 + ((i % 3) as f64) * 140.0,
            w: 46.0,
            h: 34.0,
            vx: if i % 2 == 0 { 3.5 } else { -2.8 },
            vy: if i < 3 { 1.8 } else { -1.5 },
        });
    }

    let mut seq = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let mut frame = FrameData {
            dets: Vec::new(),
            visible_gt: Vec::new(),
        };
        for t in &targets {
            let cx = t.cx + t.vx * (f as f64);
            let cy = t.cy + t.vy * (f as f64);
            let gt = BBox {
                x1: cx - 0.5 * t.w,
                y1: cy - 0.5 * t.h,
                x2: cx + 0.5 * t.w,
                y2: cy + 0.5 * t.h,
            };
            let occluded = (t.gt_id == 1 || t.gt_id == 2) && f >= occ_start && f < occ_start + occ_len;
            if !occluded {
                let noisy = BBox {
                    x1: gt.x1 + rng.normal(0.8),
                    y1: gt.y1 + rng.normal(0.8),
                    x2: gt.x2 + rng.normal(0.8),
                    y2: gt.y2 + rng.normal(0.8),
                };
                frame.dets.push(Detection {
                    class_id: t.class_id,
                    conf: 0.85,
                    bbox: noisy,
                });
                frame.visible_gt.push((t.gt_id, gt));
            }
        }
        seq.push(frame);
    }
    seq
}

fn percentile(mut vals: Vec<f64>, p: f64) -> f64 {
    vals.sort_unstable_by(|a, b| a.total_cmp(b));
    let idx = (p / 100.0) * ((vals.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = (lo + 1).min(vals.len() - 1);
    let frac = idx - (lo as f64);
    vals[lo] * (1.0 - frac) + vals[hi] * frac
}

fn main() {
    const N_FRAMES: usize = 60;
    const N_TARGETS: usize = 6;
    const OCC_START: usize = 24;
    const OCC_LEN: usize = 3;
    const WARMUP_PASSES: usize = 20;
    const TIMED_PASSES: usize = 200;

    let seq = build_sequence(N_FRAMES, N_TARGETS, OCC_START, OCC_LEN);

    let mut verify_tracker = EdgeKalmanTracker::new(0.20, 5, 1);
    let mut gt_to_trk: BTreeMap<i32, i32> = BTreeMap::new();
    let mut id_switches = 0_i32;
    let mut matched_frames = 0_usize;
    let mut total_visible = 0_usize;

    for frame in &seq {
        let tracks = verify_tracker.update(&frame.dets);
        for &(gt_id, gt_box) in &frame.visible_gt {
            total_visible += 1;
            let mut best_iou = 0.0_f64;
            let mut best_tid = -1_i32;
            for trk in &tracks {
                let iou = box_iou(gt_box, trk.bbox);
                if iou > best_iou {
                    best_iou = iou;
                    best_tid = trk.track_id;
                }
            }
            if best_iou >= 0.50 {
                matched_frames += 1;
                if let Some(&prev) = gt_to_trk.get(&gt_id) {
                    if prev != best_tid {
                        id_switches += 1;
                    }
                }
                gt_to_trk.insert(gt_id, best_tid);
            }
        }
    }

    let recall = (matched_frames as f64) / (total_visible.max(1) as f64);
    if id_switches != 0 || recall < 0.999 {
        eprintln!("FAIL: id_switches={id_switches} recall={recall:.4}");
        std::process::exit(1);
    }

    for _ in 0..WARMUP_PASSES {
        let mut trk = EdgeKalmanTracker::new(0.20, 5, 1);
        for frame in &seq {
            black_box(trk.update(&frame.dets));
        }
    }

    let mut frame_us = Vec::with_capacity(TIMED_PASSES * N_FRAMES);
    for _ in 0..TIMED_PASSES {
        let mut trk = EdgeKalmanTracker::new(0.20, 5, 1);
        for frame in &seq {
            let t0 = Instant::now();
            let tracks = trk.update(&frame.dets);
            let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
            black_box(tracks.len());
            frame_us.push(elapsed_us);
        }
    }

    let p50_us = percentile(frame_us.clone(), 50.0);
    let p95_us = percentile(frame_us.clone(), 95.0);
    let mean_us = frame_us.iter().sum::<f64>() / (frame_us.len() as f64);

    let json = format!(
        "{{\n  \"schema\": \"lyftium.rust_kalman_tracker_benchmark.v1\",\n  \"language\": \"Rust (--release, forbid(unsafe_code))\",\n  \"n_frames\": {N_FRAMES},\n  \"n_targets\": {N_TARGETS},\n  \"occlusion_frames\": {OCC_LEN},\n  \"timed_frames\": {},\n  \"id_switches\": {id_switches},\n  \"track_recall\": {recall:.4},\n  \"p50_us\": {p50_us:.4},\n  \"p95_us\": {p95_us:.4},\n  \"mean_us\": {mean_us:.4},\n  \"p50_ms\": {:.4}\n}}\n",
        frame_us.len(),
        p50_us / 1000.0,
    );

    let args: Vec<String> = env::args().collect();
    if args.len() >= 3 && args[1] == "--out" {
        fs::write(&args[2], &json).expect("failed to write benchmark output");
    }
    print!("{json}");
}
