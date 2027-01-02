/*
 * LPSCam — BlazePose person detector probe (developer/test tool only, not shipped)
 *
 * Loads onnxruntime.dll the same way the landmark backend does (LoadLibraryExW + OrtGetApiBase()->GetApi(17)),
 * creates its own OrtEnv and drives PoseDetectorOnnx (native/tracking/pose_detector.hpp). It never opens the
 * camera, the service pipe or any shared memory.
 *
 * Usage:
 *   pose_detector_probe --io                                  -> JSON with the model input/output names and shapes
 *   pose_detector_probe --detect FILE.yuy2 W H [MIN_SCORE] [REPEAT]
 *                                                             -> JSON detections for a raw YUY2 frame
 *                                                                (REPEAT runs: run_ms = last, min_run_ms = best)
 *
 * ORT DLL: LPSCAM_ORT_DLL, else exe_dir\onnxruntime.dll, else exe_dir\..\onnx_runtime\onnxruntime.dll.
 * Model:   the PoseDetectorOnnx search (LPSCAM_DETECTOR_MODEL first).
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

static std::wstring env_w(const wchar_t* name) {
    wchar_t buf[MAX_PATH] = {};
    const DWORD n = GetEnvironmentVariableW(name, buf, MAX_PATH);
    return (n > 0 && n < MAX_PATH) ? std::wstring(buf, n) : L"";
}

static std::wstring exe_dir() {
    wchar_t buf[MAX_PATH] = {};
    const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    std::wstring s(buf, n);
    const size_t pos = s.find_last_of(L"\\/");
    return pos == std::wstring::npos ? L"." : s.substr(0, pos);
}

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

    std::vector<std::wstring> cands;
    if (auto e = env_w(L"LPSCAM_ORT_DLL"); !e.empty()) cands.push_back(e);
    cands.push_back(exe_dir() + L"\\onnxruntime.dll");
    cands.push_back(exe_dir() + L"\\..\\onnx_runtime\\onnxruntime.dll");
    HMODULE h = nullptr;
    for (const auto& c : cands) {
        if (GetFileAttributesW(c.c_str()) == INVALID_FILE_ATTRIBUTES) continue;
        h = LoadLibraryExW(c.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (h) break;
    }
    if (!h) {
        std::fprintf(stderr, "onnxruntime.dll not found\n");
        return 3;
    }
    using FnGetApiBase = const OrtApiBase*(ORT_API_CALL*)(void);
    auto get_base = reinterpret_cast<FnGetApiBase>(GetProcAddress(h, "OrtGetApiBase"));
    const OrtApiBase* base = get_base ? get_base() : nullptr;
    const OrtApi* ort = (base && base->GetApi) ? base->GetApi(17) : nullptr;
    OrtEnv* env = nullptr;
    if (!ort || ort->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "LPSCamDetectorProbe", &env) != nullptr || !env) {
        std::fprintf(stderr, "ORT init failed\n");
        return 3;
    }

    std::wstring pref = env_w(L"LPSCAM_ORT_PROVIDER");
    const bool prefer_dml = (pref == L"directml" || pref == L"dml");

    int rc = 0;
    {
        PoseDetectorOnnx det;
        if (!det.initialize(ort, env, prefer_dml)) {
            std::fprintf(stderr, "detector initialize failed\n");
            rc = 4;
        } else if (mode == L"--io") {
            std::printf("{\"input\":{\"name\":\"%s\",\"dims\":", det.input_name().c_str());
            print_dims(det.input_dims());
            std::printf("},\"outputs\":[");
            for (size_t i = 0; i < det.output_names().size(); ++i) {
                std::printf(i ? ",{\"name\":\"%s\",\"dims\":" : "{\"name\":\"%s\",\"dims\":",
                            det.output_names()[i].c_str());
                print_dims(det.output_dims()[i]);
                std::printf("}");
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
    ort->ReleaseEnv(env);
    FreeLibrary(h);
    return rc;
}
