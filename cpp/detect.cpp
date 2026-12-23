// Process a stream of preprocessed 320x320 RGB tensors, one JSON reply per
// image.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <onnxruntime_cxx_api.h>
#include <stdexcept>
#include <vector>

struct Box {
  int label;
  float score, l, t, r, b;
  float area() const { return (r - l) * (b - t); }
};

bool suppress(const Box &a, const Box &b) {
  if (a.label != b.label)
    return false;
  const auto w = std::max(0.f, std::min(a.r, b.r) - std::max(a.l, b.l));
  const auto h = std::max(0.f, std::min(a.b, b.b) - std::max(a.t, b.t));
  return w * h > .45f * (a.area() + b.area() - w * h);
}

std::vector<Box> decode(const Ort::Value &output) {
  constexpr int n = 2100;
  if (output.GetTensorTypeAndShapeInfo().GetShape() !=
      std::vector<int64_t>{1, 84, n})
    throw std::runtime_error("Expected YOLO11n [1,84,2100]");
  const auto *p = output.GetTensorData<float>();
  std::vector<Box> candidates, kept;
  for (int i = 0; i < n; ++i) {
    int label = 0;
    float score = -1;
    for (int c = 0; c < 80; ++c) {
      float v = p[(4 + c) * n + i];
      if (!std::isfinite(v))
        throw std::runtime_error("Invalid class score");
      if (v > score) {
        score = v;
        label = c;
      }
    }
    if (score < .25f)
      continue;
    float x = p[i], y = p[n + i], w = p[2 * n + i] / 2, h = p[3 * n + i] / 2;
    if (!std::isfinite(x + y + w + h) || w < 0 || h < 0)
      throw std::runtime_error("Invalid box");
    candidates.push_back({label, score, x - w, y - h, x + w, y + h});
  }
  std::stable_sort(
      candidates.begin(), candidates.end(),
      [](const Box &a, const Box &b) { return a.score > b.score; });
  for (const auto &a : candidates)
    if (std::none_of(kept.begin(), kept.end(),
                     [&](const Box &b) { return suppress(a, b); }))
      kept.push_back(a);
  return kept;
}

int main(int argc, char **argv) try {
  if (argc != 3)
    throw std::runtime_error("usage: detect model.onnx cpu|trt");
  Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "replay");
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(2);
  options.SetInterOpNumThreads(1);
  options.AddConfigEntry("session.intra_op.allow_spinning", "0");
  std::string mode = argv[2];
  if (mode == "trt") {
    OrtTensorRTProviderOptions trt{};
    trt.trt_max_partition_iterations = 1000;
    trt.trt_min_subgraph_size = 1;
    trt.trt_max_workspace_size = 1ULL << 30;
    options.AppendExecutionProvider_TensorRT(trt);
    options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
  } else if (mode != "cpu")
    throw std::runtime_error("Unknown provider");
  Ort::Session session(env, argv[1], options);
  Ort::AllocatorWithDefaultOptions allocator;
  auto input = session.GetInputNameAllocated(0, allocator);
  auto output = session.GetOutputNameAllocated(0, allocator);
  const char *names[] = {input.get(), output.get()};
  const std::array<int64_t, 4> shape{1, 3, 320, 320};
  std::vector<float> data(3 * 320 * 320);
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  auto tensor = Ort::Value::CreateTensor<float>(mem, data.data(), data.size(),
                                                shape.data(), shape.size());
  using Clock = std::chrono::steady_clock;
  std::cout << std::setprecision(9);
  while (std::cin.read(reinterpret_cast<char *>(data.data()),
                       data.size() * sizeof(float))) {
    auto start = Clock::now();
    auto raw =
        session.Run(Ort::RunOptions{nullptr}, names, &tensor, 1, names + 1, 1);
    auto boxes = decode(raw[0]);
    double ms =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    std::cout << "[" << ms;
    for (auto &b : boxes)
      std::cout << ",[" << b.label << "," << b.score << "," << b.l << "," << b.t
                << "," << b.r << "," << b.b << "]";
    std::cout << "]" << std::endl;
  }
  if (std::cin.gcount() || !std::cin.eof())
    throw std::runtime_error("Incomplete tensor");
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
