/*
 * LPSCam — BlazePose person detector probe (developer/test tool only, not shipped)
 *
 * Loads onnxruntime.dll the same way the landmark backend does and drives PoseDetectorOnnx
 * (native/tracking/pose_detector.hpp). It never opens the camera, the service pipe or any shared memory.
 *
 * Usage:
 *   pose_detector_probe --io                                  -> JSON with the model input/output names and shapes
 *   pose_detector_probe --detect FILE.yuy2 W H [MIN_SCORE] [REPEAT]
 *                                                             -> JSON detections for a raw YUY2 frame
 *                                                                (REPEAT runs: run_ms = last, min_run_ms = best)
 *
 * ORT DLL and model: where the service looks for them (ort_settings.hpp; LPSCAM_ORT_DLL and LPSCAM_DETECTOR_MODEL first).
 * CPU EP only, unless LPSCAM_ORT_PROVIDER=directml.
 *
 * SPDX-License-Identifier: MIT
 */
#include "../tracking/pose_detector.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace lpscam;

static void print_dims(const std::vector<int64_t>& d) {
    std::printf("[");
    for (size_t i = 0; i < d.size(); ++i) std::printf(i ? ",%lld" : "%lld", static_cast<long long>(d[i]));
    std::printf("]");
}

int wmain(int argc, wchar_t** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: pose_detector_probe --io | --detect FILE.yuy2 W H [MIN_SCORE] [REPEAT]\n");
        return 1;
    }
    const std::wstring mode = argv[1];

    const HMODULE dll = LoadLibraryExW(find_ort_file(L"LPSCAM_ORT_DLL", L"onnxruntime.dll").c_str(), nullptr,
                                       LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    OrtLibrary ort;
    std::string error = "onnxruntime.dll not found";
    if (!dll || !ort.open(dll, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 3;
    }

    const std::wstring wanted = env_word(L"LPSCAM_ORT_PROVIDER");
    const bool prefer_dml = wanted == L"directml" || wanted == L"dml";

    int rc = 0;
    {
        PoseDetectorOnnx det;
        if (!det.initialize(ort, prefer_dml)) {
            std::fprintf(stderr, "detector initialize failed\n");
            rc = 4;
        } else if (mode == L"--io") {
            std::printf("{\"input\":{\"name\":\"%s\",\"dims\":", det.network().input().name.c_str());
            print_dims(det.network().input().dims);
            std::printf("},\"outputs\":[");
            const char* comma = "";
            for (const OrtNetwork::Tensor& out : det.network().outputs()) {
                std::printf("%s{\"name\":\"%s\",\"dims\":", comma, out.name.c_str());
                print_dims(out.dims);
                std::printf("}");
                comma = ",";
            }
            std::printf("],\"provider\":\"%s\"}\n", det.uses_directml() ? "DirectML" : "CPU");
        } else if (mode == L"--detect" && argc >= 5) {
            const int w = _wtoi(argv[3]);
            const int hgt = _wtoi(argv[4]);
            const float min_score = argc >= 6 ? static_cast<float>(_wtof(argv[5])) : detector::kDefaultMinScore;
            std::ifstream f(argv[2], std::ios::binary);
            std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            if (w < 16 || hgt < 16 || buf.size() < static_cast<size_t>(w) * hgt * 2u) {
                std::fprintf(stderr, "bad YUY2 input (%zu bytes for %dx%d)\n", buf.size(), w, hgt);
                rc = 5;
            } else {
                PersonDetection out[16];
                float ms = 0.0f;
                const int repeat = argc >= 7 ? (std::max)(1, _wtoi(argv[6])) : 1;
                float min_ms = 1e9f;
                int n = -1;
                for (int it = 0; it < repeat; ++it) {
                    n = det.detect_yuy2(buf.data(), w, hgt, min_score, out, 16, ms);
                    min_ms = (std::min)(min_ms, ms);
                }
                std::printf("{\"count\":%d,\"run_ms\":%.3f,\"min_run_ms\":%.3f,\"detections\":[", n, ms, min_ms);
                for (int i = 0; i < n; ++i) {
                    const auto& d = out[i];
                    std::printf("%s{\"score\":%.6f,\"box\":[%.6f,%.6f,%.6f,%.6f],\"kp\":[", i ? "," : "", d.score,
                                d.xmin, d.ymin, d.xmax, d.ymax);
                    for (int k = 0; k < 4; ++k) std::printf(k ? ",[%.6f,%.6f]" : "[%.6f,%.6f]", d.kp[k][0], d.kp[k][1]);
                    std::printf("],\"roi\":[%.3f,%.3f,%.3f]}", d.roi_cx, d.roi_cy, d.roi_side);
                }
                std::printf("]}\n");
                if (n < 0) rc = 6;
            }
        } else {
            std::fprintf(stderr, "unknown mode\n");
            rc = 1;
        }
    }
    return rc;
}
