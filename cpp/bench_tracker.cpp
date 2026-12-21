#include "kalman_tracker.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct TargetSpec {
  int gt_id;
  int class_id;
  double cx, cy, w, h, vx, vy;
};

struct FrameData {
  std::vector<edge_track::Detection> dets;
  std::vector<std::pair<int, edge_track::Box>> visible_gt;
};

std::vector<FrameData> build_sequence(int n_frames, int n_targets, int occ_start, int occ_len) {
  std::mt19937 rng(7);
  std::normal_distribution<double> noise(0.0, 0.8);

  std::vector<TargetSpec> targets;
  for (int i = 0; i < n_targets; ++i) {
    targets.push_back({
        i + 1,
        i % 2,
        70.0 + i * 75.0,
        90.0 + (i % 3) * 140.0,
        46.0,
        34.0,
        (i % 2 == 0) ? 3.5 : -2.8,
        (i < 3) ? 1.8 : -1.5,
    });
  }

  std::vector<FrameData> seq(n_frames);
  for (int f = 0; f < n_frames; ++f) {
    for (const auto& t : targets) {
      const double cx = t.cx + t.vx * f;
      const double cy = t.cy + t.vy * f;
      const edge_track::Box gt{cx - 0.5 * t.w, cy - 0.5 * t.h, cx + 0.5 * t.w, cy + 0.5 * t.h};
      const bool occluded = (t.gt_id == 1 || t.gt_id == 2) && f >= occ_start && f < occ_start + occ_len;
      if (!occluded) {
        edge_track::Box noisy{gt.x1 + noise(rng), gt.y1 + noise(rng), gt.x2 + noise(rng), gt.y2 + noise(rng)};
        seq[f].dets.push_back({t.class_id, 0.85, noisy});
        seq[f].visible_gt.push_back({t.gt_id, gt});
      }
    }
  }
  return seq;
}

double percentile(std::vector<double> vals, double p) {
  std::sort(vals.begin(), vals.end());
  const double idx = (p / 100.0) * static_cast<double>(vals.size() - 1);
  const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
  const std::size_t hi = std::min(vals.size() - 1, lo + 1);
  const double frac = idx - static_cast<double>(lo);
  return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

}  // namespace

int main(int argc, char** argv) {
  constexpr int kFrames = 60;
  constexpr int kTargets = 6;
  constexpr int kOccStart = 24;
  constexpr int kOccLen = 3;
  constexpr int kWarmupPasses = 20;
  constexpr int kTimedPasses = 200;

  const auto seq = build_sequence(kFrames, kTargets, kOccStart, kOccLen);

  // Accuracy & ID-switch verification pass
  edge_track::EdgeKalmanTracker verify_tracker(0.20, 5, 1);
  std::map<int, int> gt_to_trk;
  int id_switches = 0;
  int matched_frames = 0;
  int total_visible = 0;
  for (int f = 0; f < kFrames; ++f) {
    const auto tracks = verify_tracker.update(seq[f].dets);
    for (const auto& [gt_id, gt_box] : seq[f].visible_gt) {
      ++total_visible;
      double best_iou = 0.0;
      int best_tid = -1;
      for (const auto& trk : tracks) {
        const double iou = edge_track::box_iou(gt_box, trk.box);
        if (iou > best_iou) {
          best_iou = iou;
          best_tid = trk.track_id;
        }
      }
      if (best_iou >= 0.50) {
        ++matched_frames;
        auto it = gt_to_trk.find(gt_id);
        if (it != gt_to_trk.end() && it->second != best_tid) ++id_switches;
        gt_to_trk[gt_id] = best_tid;
      }
    }
  }
  const double recall = static_cast<double>(matched_frames) / std::max(1, total_visible);
  if (id_switches != 0 || recall < 0.999) {
    std::cerr << "FAIL: id_switches=" << id_switches << " recall=" << recall << "\n";
    return 1;
  }

  // Latency measurement (microseconds per frame across timed passes)
  for (int p = 0; p < kWarmupPasses; ++p) {
    edge_track::EdgeKalmanTracker trk(0.20, 5, 1);
    for (int f = 0; f < kFrames; ++f) (void)trk.update(seq[f].dets);
  }

  std::vector<double> frame_us;
  frame_us.reserve(kTimedPasses * kFrames);
  volatile std::size_t sink = 0;
  for (int p = 0; p < kTimedPasses; ++p) {
    edge_track::EdgeKalmanTracker trk(0.20, 5, 1);
    for (int f = 0; f < kFrames; ++f) {
      const auto t0 = std::chrono::steady_clock::now();
      const auto tracks = trk.update(seq[f].dets);
      const auto t1 = std::chrono::steady_clock::now();
      sink += tracks.size();
      const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
      frame_us.push_back(us);
    }
  }
  (void)sink;

  const double p50_us = percentile(frame_us, 50.0);
  const double p95_us = percentile(frame_us, 95.0);
  const double mean_us = std::accumulate(frame_us.begin(), frame_us.end(), 0.0) /
                         static_cast<double>(frame_us.size());

  std::ostringstream oss;
  oss << std::fixed << std::setprecision(4)
      << "{\n"
      << "  \"schema\": \"lyftium.cpp_kalman_tracker_benchmark.v1\",\n"
      << "  \"language\": \"C++17 (-O3)\",\n"
      << "  \"n_frames\": " << kFrames << ",\n"
      << "  \"n_targets\": " << kTargets << ",\n"
      << "  \"occlusion_frames\": " << kOccLen << ",\n"
      << "  \"timed_frames\": " << frame_us.size() << ",\n"
      << "  \"id_switches\": " << id_switches << ",\n"
      << "  \"track_recall\": " << recall << ",\n"
      << "  \"p50_us\": " << p50_us << ",\n"
      << "  \"p95_us\": " << p95_us << ",\n"
      << "  \"mean_us\": " << mean_us << ",\n"
      << "  \"p50_ms\": " << (p50_us / 1000.0) << "\n"
      << "}\n";

  if (argc >= 2 && std::string(argv[1]) == "--out" && argc >= 3) {
    std::ofstream out(argv[2]);
    out << oss.str();
  }
  std::cout << oss.str();
  return 0;
}
