#!/bin/sh
set -eu
: "${ORT:?Set ORT to the extracted ONNX Runtime SDK}"
mkdir -p build
"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror -O3 cpp/detect.cpp \
  -isystem "$ORT/include" -L"$ORT/lib" -Wl,-rpath,"$ORT/lib" -lonnxruntime -o build/detect
