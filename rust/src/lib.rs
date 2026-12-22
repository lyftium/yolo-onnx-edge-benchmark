#![forbid(unsafe_code)]

//! Zero-dependency, memory-safe Rust 6-state constant-velocity Kalman + IoU
//! multi-target tracker mirroring `cpp/kalman_tracker.hpp` and `tracker.py`.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BBox {
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Detection {
    pub class_id: i32,
    pub conf: f64,
    pub bbox: BBox,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActiveTrack {
    pub track_id: i32,
    pub class_id: i32,
    pub bbox: BBox,
    pub coasting: bool,
}

#[inline]
pub fn box_iou(a: BBox, b: BBox) -> f64 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let uni = area_a + area_b - inter;
    if uni > 0.0 {
        inter / uni
    } else {
        0.0
    }
}

#[inline]
pub fn xyxy_to_cxcywh(b: BBox) -> [f64; 4] {
    let w = (b.x2 - b.x1).max(1.0);
    let h = (b.y2 - b.y1).max(1.0);
    [b.x1 + 0.5 * w, b.y1 + 0.5 * h, w, h]
}

#[inline]
pub fn cxcywh_to_xyxy(x: &[f64; 6]) -> BBox {
    let w = x[2].max(1.0);
    let h = x[3].max(1.0);
    BBox {
        x1: x[0] - 0.5 * w,
        y1: x[1] - 0.5 * h,
        x2: x[0] + 0.5 * w,
        y2: x[1] + 0.5 * h,
    }
}

/// Stack-allocated Gauss-Jordan inverse for small SPD 4x4 innovation covariance S.
#[inline]
pub fn invert_4x4(m: &[[f64; 4]; 4]) -> Option<[[f64; 4]; 4]> {
    let mut aug = [[0.0_f64; 8]; 4];
    for i in 0..4 {
        for j in 0..4 {
            aug[i][j] = m[i][j];
            aug[i][j + 4] = if i == j { 1.0 } else { 0.0 };
        }
    }

    for col in 0..4 {
        let mut pivot = col;
        let mut best = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        if best < 1e-12 {
            return None;
        }
        if pivot != col {
            aug.swap(col, pivot);
        }
        let diag = aug[col][col];
        for entry in &mut aug[col] {
            *entry /= diag;
        }
        let pivot_row = aug[col];
        for (r, row) in aug.iter_mut().enumerate() {
            if r == col {
                continue;
            }
            let f = row[col];
            for c in 0..8 {
                row[c] -= f * pivot_row[c];
            }
        }
    }

    let mut inv = [[0.0_f64; 4]; 4];
    for i in 0..4 {
        inv[i].copy_from_slice(&aug[i][4..8]);
    }
    Some(inv)
}

#[derive(Debug, Clone)]
struct TrackState {
    track_id: i32,
    class_id: i32,
    x: [f64; 6],
    p: [[f64; 6]; 6],
    hits: i32,
    age: i32,
    time_since_update: i32,
}

const Q_DIAG: [f64; 6] = [1.0, 1.0, 1.0, 1.0, 0.25, 0.25];
const R_DIAG: [f64; 4] = [4.0, 4.0, 6.0, 6.0];

pub struct EdgeKalmanTracker {
    iou_threshold: f64,
    max_age: i32,
    min_hits: i32,
    next_id: i32,
    tracks: Vec<TrackState>,
}

impl EdgeKalmanTracker {
    pub fn new(iou_threshold: f64, max_age: i32, min_hits: i32) -> Self {
        Self {
            iou_threshold,
            max_age,
            min_hits,
            next_id: 1,
            tracks: Vec::new(),
        }
    }

    pub fn update(&mut self, detections: &[Detection]) -> Vec<ActiveTrack> {
        for trk in &mut self.tracks {
            Self::predict_track(trk);
        }

        let mut pairs: Vec<(f64, usize, usize)> =
            Vec::with_capacity(self.tracks.len() * detections.len());
        for (ti, trk) in self.tracks.iter().enumerate() {
            let t_box = cxcywh_to_xyxy(&trk.x);
            for (di, det) in detections.iter().enumerate() {
                if det.class_id != trk.class_id {
                    continue;
                }
                let iou = box_iou(t_box, det.bbox);
                if iou >= self.iou_threshold {
                    pairs.push((iou, ti, di));
                }
            }
        }
        pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

        let mut matched_t = vec![false; self.tracks.len()];
        let mut matched_d = vec![false; detections.len()];
        for &(_iou, ti, di) in &pairs {
            if matched_t[ti] || matched_d[di] {
                continue;
            }
            matched_t[ti] = true;
            matched_d[di] = true;
            Self::update_track(&mut self.tracks[ti], xyxy_to_cxcywh(detections[di].bbox));
        }

        for (di, det) in detections.iter().enumerate() {
            if matched_d[di] {
                continue;
            }
            let z = xyxy_to_cxcywh(det.bbox);
            let mut p = [[0.0_f64; 6]; 6];
            for (i, row) in p.iter_mut().enumerate() {
                row[i] = if i < 4 { 10.0 } else { 25.0 };
            }
            let id = self.next_id;
            self.next_id += 1;
            self.tracks.push(TrackState {
                track_id: id,
                class_id: det.class_id,
                x: [z[0], z[1], z[2], z[3], 0.0, 0.0],
                p,
                hits: 1,
                age: 1,
                time_since_update: 0,
            });
        }

        let max_age = self.max_age;
        self.tracks.retain(|t| t.time_since_update <= max_age);

        let mut active = Vec::with_capacity(self.tracks.len());
        for t in &self.tracks {
            if t.hits >= self.min_hits {
                active.push(ActiveTrack {
                    track_id: t.track_id,
                    class_id: t.class_id,
                    bbox: cxcywh_to_xyxy(&t.x),
                    coasting: t.time_since_update > 0,
                });
            }
        }
        active
    }

    fn predict_track(t: &mut TrackState) {
        t.x[0] += t.x[4];
        t.x[1] += t.x[5];
        t.x[2] = t.x[2].max(1.0);
        t.x[3] = t.x[3].max(1.0);

        let mut fp = [[0.0_f64; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                let mut v = t.p[i][j];
                if i == 0 {
                    v += t.p[4][j];
                }
                if i == 1 {
                    v += t.p[5][j];
                }
                fp[i][j] = v;
            }
        }
        for i in 0..6 {
            for j in 0..6 {
                let mut v = fp[i][j];
                if j == 0 {
                    v += fp[i][4];
                }
                if j == 1 {
                    v += fp[i][5];
                }
                if i == j {
                    v += Q_DIAG[i];
                }
                t.p[i][j] = v;
            }
        }
        t.age += 1;
        t.time_since_update += 1;
    }

    fn update_track(t: &mut TrackState, z: [f64; 4]) {
        let mut y = [0.0_f64; 4];
        for i in 0..4 {
            y[i] = z[i] - t.x[i];
        }

        let mut s = [[0.0_f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                s[i][j] = t.p[i][j] + if i == j { R_DIAG[i] } else { 0.0 };
            }
        }
        let Some(s_inv) = invert_4x4(&s) else {
            return;
        };

        let mut k = [[0.0_f64; 4]; 6];
        for i in 0..6 {
            for j in 0..4 {
                let mut acc = 0.0;
                for m in 0..4 {
                    acc += t.p[i][m] * s_inv[m][j];
                }
                k[i][j] = acc;
            }
        }

        for i in 0..6 {
            let mut dx = 0.0;
            for j in 0..4 {
                dx += k[i][j] * y[j];
            }
            t.x[i] += dx;
        }
        t.x[2] = t.x[2].max(1.0);
        t.x[3] = t.x[3].max(1.0);

        let mut next_p = [[0.0_f64; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                let mut acc = t.p[i][j];
                for m in 0..4 {
                    acc -= k[i][m] * t.p[m][j];
                }
                next_p[i][j] = acc;
            }
        }
        t.p = next_p;
        t.hits += 1;
        t.time_since_update = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_box_iou_and_inverse() {
        let a = BBox {
            x1: 0.0,
            y1: 0.0,
            x2: 10.0,
            y2: 10.0,
        };
        let b = BBox {
            x1: 5.0,
            y1: 0.0,
            x2: 15.0,
            y2: 10.0,
        };
        assert!((box_iou(a, a) - 1.0).abs() < 1e-12);
        assert!((box_iou(a, b) - (50.0 / 150.0)).abs() < 1e-12);

        let m = [
            [14.0, 1.0, 0.0, 0.0],
            [1.0, 14.0, 0.0, 0.0],
            [0.0, 0.0, 16.0, 0.5],
            [0.0, 0.0, 0.5, 16.0],
        ];
        let inv = invert_4x4(&m).expect("SPD matrix must invert");
        for (i, row) in m.iter().enumerate() {
            for (j, col_expected) in (0..4).map(|col| (col, if i == col { 1.0 } else { 0.0 })) {
                let prod: f64 = row
                    .iter()
                    .zip(inv.iter())
                    .map(|(a, inv_row)| a * inv_row[j])
                    .sum();
                assert!((prod - col_expected).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_coasting_through_three_frame_occlusion_zero_id_switches() {
        let mut tracker = EdgeKalmanTracker::new(0.20, 5, 1);
        let mut assigned_id = None;
        for f in 0..25 {
            let cx = 50.0 + 3.0 * (f as f64);
            let cy = 80.0 + 1.5 * (f as f64);
            let gt = BBox {
                x1: cx - 20.0,
                y1: cy - 15.0,
                x2: cx + 20.0,
                y2: cy + 15.0,
            };
            let dets = if (10..13).contains(&f) {
                Vec::new()
            } else {
                vec![Detection {
                    class_id: 0,
                    conf: 0.9,
                    bbox: gt,
                }]
            };
            let tracks = tracker.update(&dets);
            assert_eq!(tracks.len(), 1);
            if (10..13).contains(&f) {
                assert!(tracks[0].coasting);
            } else {
                assert!(!tracks[0].coasting);
                assert!(box_iou(gt, tracks[0].bbox) > 0.7);
            }
            if let Some(id) = assigned_id {
                assert_eq!(tracks[0].track_id, id);
            } else {
                assigned_id = Some(tracks[0].track_id);
            }
        }
    }
}
