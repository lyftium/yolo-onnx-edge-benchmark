#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace edge_track {

struct Box {
  double x1{0.0};
  double y1{0.0};
  double x2{0.0};
  double y2{0.0};
};

struct Detection {
  int class_id{0};
  double conf{0.0};
  Box box{};
};

struct ActiveTrack {
  int track_id{0};
  int class_id{0};
  Box box{};
  bool coasting{false};
};

inline double box_iou(const Box& a, const Box& b) noexcept {
  const double ix1 = std::max(a.x1, b.x1);
  const double iy1 = std::max(a.y1, b.y1);
  const double ix2 = std::min(a.x2, b.x2);
  const double iy2 = std::min(a.y2, b.y2);
  const double inter = std::max(0.0, ix2 - ix1) * std::max(0.0, iy2 - iy1);
  const double area_a = std::max(0.0, a.x2 - a.x1) * std::max(0.0, a.y2 - a.y1);
  const double area_b = std::max(0.0, b.x2 - b.x1) * std::max(0.0, b.y2 - b.y1);
  const double uni = area_a + area_b - inter;
  return uni > 0.0 ? (inter / uni) : 0.0;
}

inline std::array<double, 4> xyxy_to_cxcywh(const Box& b) noexcept {
  const double w = std::max(1.0, b.x2 - b.x1);
  const double h = std::max(1.0, b.y2 - b.y1);
  return {b.x1 + 0.5 * w, b.y1 + 0.5 * h, w, h};
}

inline Box cxcywh_to_xyxy(const std::array<double, 6>& x) noexcept {
  const double w = std::max(1.0, x[2]);
  const double h = std::max(1.0, x[3]);
  return {x[0] - 0.5 * w, x[1] - 0.5 * h, x[0] + 0.5 * w, x[1] + 0.5 * h};
}

// Gauss-Jordan inverse for small SPD 4x4 innovation covariance S (zero heap alloc).
inline bool invert4x4(const std::array<std::array<double, 4>, 4>& m,
                      std::array<std::array<double, 4>, 4>& inv) noexcept {
  double aug[4][8]{};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      aug[i][j] = m[i][j];
      aug[i][j + 4] = (i == j) ? 1.0 : 0.0;
    }
  }
  for (int col = 0; col < 4; ++col) {
    int pivot = col;
    double best = std::abs(aug[col][col]);
    for (int r = col + 1; r < 4; ++r) {
      if (std::abs(aug[r][col]) > best) {
        best = std::abs(aug[r][col]);
        pivot = r;
      }
    }
    if (best < 1e-12) return false;
    if (pivot != col) {
      for (int c = 0; c < 8; ++c) std::swap(aug[col][c], aug[pivot][c]);
    }
    const double diag = aug[col][col];
    for (int c = 0; c < 8; ++c) aug[col][c] /= diag;
    for (int r = 0; r < 4; ++r) {
      if (r == col) continue;
      const double f = aug[r][col];
      for (int c = 0; c < 8; ++c) aug[r][c] -= f * aug[col][c];
    }
  }
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) inv[i][j] = aug[i][j + 4];
  }
  return true;
}

class EdgeKalmanTracker {
 public:
  explicit EdgeKalmanTracker(double iou_threshold = 0.20, int max_age = 5, int min_hits = 1)
      : iou_threshold_(iou_threshold), max_age_(max_age), min_hits_(min_hits) {}

  std::vector<ActiveTrack> update(const std::vector<Detection>& detections) {
    for (auto& trk : tracks_) predict_track(trk);

    struct Pair {
      double iou;
      std::size_t t_idx;
      std::size_t d_idx;
    };
    std::vector<Pair> pairs;
    pairs.reserve(tracks_.size() * detections.size());
    for (std::size_t ti = 0; ti < tracks_.size(); ++ti) {
      const Box t_box = cxcywh_to_xyxy(tracks_[ti].x);
      for (std::size_t di = 0; di < detections.size(); ++di) {
        if (detections[di].class_id != tracks_[ti].class_id) continue;
        const double iou = box_iou(t_box, detections[di].box);
        if (iou >= iou_threshold_) pairs.push_back({iou, ti, di});
      }
    }
    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
      return a.iou > b.iou;
    });

    std::vector<bool> matched_t(tracks_.size(), false);
    std::vector<bool> matched_d(detections.size(), false);
    for (const auto& p : pairs) {
      if (matched_t[p.t_idx] || matched_d[p.d_idx]) continue;
      matched_t[p.t_idx] = true;
      matched_d[p.d_idx] = true;
      update_track(tracks_[p.t_idx], xyxy_to_cxcywh(detections[p.d_idx].box));
    }

    for (std::size_t di = 0; di < detections.size(); ++di) {
      if (matched_d[di]) continue;
      const auto z = xyxy_to_cxcywh(detections[di].box);
      TrackState t{};
      t.track_id = next_id_++;
      t.class_id = detections[di].class_id;
      t.x = {z[0], z[1], z[2], z[3], 0.0, 0.0};
      for (int i = 0; i < 6; ++i) t.P[i][i] = (i < 4) ? 10.0 : 25.0;
      t.hits = 1;
      t.age = 1;
      t.time_since_update = 0;
      tracks_.push_back(t);
    }

    tracks_.erase(
        std::remove_if(tracks_.begin(), tracks_.end(),
                       [this](const TrackState& t) { return t.time_since_update > max_age_; }),
        tracks_.end());

    std::vector<ActiveTrack> active;
    active.reserve(tracks_.size());
    for (const auto& t : tracks_) {
      if (t.hits >= min_hits_) {
        active.push_back({t.track_id, t.class_id, cxcywh_to_xyxy(t.x), t.time_since_update > 0});
      }
    }
    return active;
  }

 private:
  struct TrackState {
    int track_id{0};
    int class_id{0};
    std::array<double, 6> x{};
    std::array<std::array<double, 6>, 6> P{};
    int hits{0};
    int age{0};
    int time_since_update{0};
  };

  static constexpr std::array<double, 6> kQDiag = {1.0, 1.0, 1.0, 1.0, 0.25, 0.25};
  static constexpr std::array<double, 4> kRDiag = {4.0, 4.0, 6.0, 6.0};

  static void predict_track(TrackState& t) noexcept {
    // x = F * x (constant velocity, dt = 1)
    t.x[0] += t.x[4];
    t.x[1] += t.x[5];
    t.x[2] = std::max(1.0, t.x[2]);
    t.x[3] = std::max(1.0, t.x[3]);

    // P = F * P * F^T + Q
    std::array<std::array<double, 6>, 6> fp{};
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        double v = t.P[i][j];
        if (i == 0) v += t.P[4][j];
        if (i == 1) v += t.P[5][j];
        fp[i][j] = v;
      }
    }
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        double v = fp[i][j];
        if (j == 0) v += fp[i][4];
        if (j == 1) v += fp[i][5];
        if (i == j) v += kQDiag[i];
        t.P[i][j] = v;
      }
    }
    ++t.age;
    ++t.time_since_update;
  }

  static void update_track(TrackState& t, const std::array<double, 4>& z) noexcept {
    std::array<double, 4> y{};
    for (int i = 0; i < 4; ++i) y[i] = z[i] - t.x[i];

    std::array<std::array<double, 4>, 4> S{};
    for (int i = 0; i < 4; ++i) {
      for (int j = 0; j < 4; ++j) {
        S[i][j] = t.P[i][j] + ((i == j) ? kRDiag[i] : 0.0);
      }
    }
    std::array<std::array<double, 4>, 4> S_inv{};
    if (!invert4x4(S, S_inv)) return;

    // K = P * H^T * S^-1  (6x4)
    std::array<std::array<double, 4>, 6> K{};
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 4; ++j) {
        double acc = 0.0;
        for (int k = 0; k < 4; ++k) acc += t.P[i][k] * S_inv[k][j];
        K[i][j] = acc;
      }
    }

    for (int i = 0; i < 6; ++i) {
      double dx = 0.0;
      for (int j = 0; j < 4; ++j) dx += K[i][j] * y[j];
      t.x[i] += dx;
    }
    t.x[2] = std::max(1.0, t.x[2]);
    t.x[3] = std::max(1.0, t.x[3]);

    // P = (I - K * H) * P
    std::array<std::array<double, 6>, 6> next_P{};
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        double acc = t.P[i][j];
        for (int k = 0; k < 4; ++k) acc -= K[i][k] * t.P[k][j];
        next_P[i][j] = acc;
      }
    }
    t.P = next_P;
    ++t.hits;
    t.time_since_update = 0;
  }

  double iou_threshold_;
  int max_age_;
  int min_hits_;
  int next_id_{1};
  std::vector<TrackState> tracks_;
};

}  // namespace edge_track
