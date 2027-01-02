/*
 * LPSCam: a stand-in for onnxruntime.dll, for tests only. It sees the same person in every picture, in no time.
 *
 * What its graphics card does depends on the name of the file:
 *   ...nocard.dll    it has no DirectML
 *   ...badcard.dll   the card takes the network and fails every run
 *   ...lostcard.dll  the card works for 50 runs, then the device is gone
 *   any other name   the card works
 * The processor always works. Tests reach the person and the last picture it was given through the functions at the end.
 *
 * SPDX-License-Identifier: MIT
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#define ORT_API_MANUAL_INIT
#pragma GCC diagnostic ignored "-Wmacro-redefined"                  // the header's own _In_reads_ and the like
#pragma GCC diagnostic ignored "-Wdll-attribute-on-redeclaration"   // the header declares OrtGetApiBase, we export it
#include <onnxruntime_c_api.h>

#include <algorithm>
#include <cstring>
#include <iterator>
#include <string>

namespace {
int g_alive = 0;   // objects that were handed out and not released yet
struct Counted {
    Counted() { ++g_alive; }
    Counted(const Counted&) = delete;
    ~Counted() { --g_alive; }
};
} // namespace

struct OrtStatus { const char* text; };
struct OrtSessionOptions : Counted { bool card = false; };
struct OrtSession : Counted { explicit OrtSession(bool on_card) : card(on_card) {} const bool card; int runs = 0; };
struct OrtValue : Counted { explicit OrtValue(float* p) : data(p) {} float* const data; };
struct OrtTypeInfo : Counted { explicit OrtTypeInfo(int which) : tensor(which) {} const int tensor; };   // -1 = the input, otherwise the output

namespace {

enum class Card { Works, Missing, Fails, GetsLost };

OrtStatus kGone{ "887A0006: the GPU will not respond to more commands" }, kNoCard{ "there is no DirectML here" };
constexpr int64_t kInput[4] = { 1, 256, 256, 3 };
constexpr size_t  kCounts[4] = { 195, 1, 65536, 117 };
char              kNames[5][8] = { "input", "points", "score", "mask", "metres" };

Card         g_card = Card::Works;
const float* g_last_input = nullptr;
int          g_threads = 0;             // of the last network that was opened,
std::string  g_setting;                 //   and the last of its settings, as key=value
float        g_points[195], g_score = 0.98f, g_mask[65536], g_metres[117];                              // what it sees
float        g_out_points[195], g_out_score, g_out_mask[65536], g_out_metres[117];                       // what it hands out

/// Somebody who stands in the middle of the crop, arms down, in pixels of the crop.
void stand_there() {
    static constexpr float kPerson[35][2] = {
        { 128, 58 }, { 131, 55 }, { 133, 55 }, { 135, 55 }, { 125, 55 }, { 123, 55 }, { 121, 55 }, { 138, 57 }, { 118, 57 }, { 131, 62 }, { 125, 62 },
        { 144, 80 }, { 112, 80 }, { 150, 104 }, { 106, 104 }, { 153, 126 }, { 103, 126 }, { 154, 132 }, { 102, 132 }, { 153, 133 }, { 103, 133 }, { 151, 130 }, { 105, 130 },
        { 138, 128 }, { 118, 128 }, { 138, 170 }, { 118, 170 }, { 138, 208 }, { 118, 208 }, { 138, 212 }, { 118, 212 }, { 142, 214 }, { 114, 214 },
        { 128, 128 }, { 128, 25.6f } };   // the last two: where the next crop goes
    for (int i = 0; i < 35; ++i) {
        const float x = kPerson[i][0], y = kPerson[i][1];
        float* p = g_points + i * 5;
        p[0] = x, p[1] = y, p[2] = 16.0f, p[3] = 5.0f, p[4] = 3.0f;
        g_metres[i * 3] = (x - 128.0f) * 0.0104f, g_metres[i * 3 + 1] = (y - 128.0f) * 0.0104f, g_metres[i * 3 + 2] = 0.1f;
    }
    for (int y = 0; y < 256; ++y) for (int x = 0; x < 256; ++x) g_mask[y * 256 + x] = x >= 104 && x <= 152 && y >= 48 && y <= 214 ? 3.0f : -3.0f;
}

bool run(OrtSession* s, const OrtValue* input) {
    ++s->runs;
    g_last_input = input->data;
    if (s->card && (g_card == Card::Fails || (g_card == Card::GetsLost && s->runs > 50))) return false;
    std::copy(std::begin(g_points), std::end(g_points), g_out_points);
    std::copy(std::begin(g_mask), std::end(g_mask), g_out_mask);
    std::copy(std::begin(g_metres), std::end(g_metres), g_out_metres);
    g_out_score = g_score;
    return true;
}

const OrtTypeInfo* as_type(const OrtTensorTypeAndShapeInfo* p) { return reinterpret_cast<const OrtTypeInfo*>(p); }

const OrtApi kApi = [] {
    OrtApi a{};
    a.CreateEnv = [](OrtLoggingLevel, const char*, OrtEnv** e) noexcept -> OrtStatus* { ++g_alive; *e = reinterpret_cast<OrtEnv*>(1); return nullptr; };
    a.CreateSessionOptions = [](OrtSessionOptions** o) noexcept -> OrtStatus* { g_threads = 0; g_setting.clear(); *o = new OrtSessionOptions; return nullptr; };
    a.SetSessionGraphOptimizationLevel = [](OrtSessionOptions*, GraphOptimizationLevel) noexcept -> OrtStatus* { return nullptr; };
    a.SetSessionExecutionMode = [](OrtSessionOptions*, ExecutionMode) noexcept -> OrtStatus* { return nullptr; };
    a.DisableMemPattern = a.EnableMemPattern = a.EnableCpuMemArena = [](OrtSessionOptions*) noexcept -> OrtStatus* { return nullptr; };
    a.SetIntraOpNumThreads = [](OrtSessionOptions*, int n) noexcept -> OrtStatus* { g_threads = n; return nullptr; };
    a.SetInterOpNumThreads = [](OrtSessionOptions*, int) noexcept -> OrtStatus* { return nullptr; };
    a.AddSessionConfigEntry = [](OrtSessionOptions*, const char* key, const char* value) noexcept -> OrtStatus* { g_setting = std::string(key) + "=" + value; return nullptr; };
    a.CreateSession = [](const OrtEnv*, const ORTCHAR_T*, const OrtSessionOptions* o, OrtSession** s) noexcept -> OrtStatus* { *s = new OrtSession(o->card); return nullptr; };
    a.CreateCpuMemoryInfo = [](OrtAllocatorType, OrtMemType, OrtMemoryInfo** m) noexcept -> OrtStatus* { ++g_alive; *m = reinterpret_cast<OrtMemoryInfo*>(1); return nullptr; };
    a.GetAllocatorWithDefaultOptions = [](OrtAllocator** m) noexcept -> OrtStatus* { *m = reinterpret_cast<OrtAllocator*>(1); return nullptr; };
    a.AllocatorFree = [](OrtAllocator*, void*) noexcept -> OrtStatus* { return nullptr; };
    a.SessionGetInputCount = [](const OrtSession*, size_t* n) noexcept -> OrtStatus* { *n = 1; return nullptr; };
    a.SessionGetOutputCount = [](const OrtSession*, size_t* n) noexcept -> OrtStatus* { *n = 4; return nullptr; };
    a.SessionGetInputName = [](const OrtSession*, size_t, OrtAllocator*, char** s) noexcept -> OrtStatus* { *s = kNames[0]; return nullptr; };
    a.SessionGetOutputName = [](const OrtSession*, size_t i, OrtAllocator*, char** s) noexcept -> OrtStatus* { *s = kNames[1 + i]; return nullptr; };
    a.SessionGetInputTypeInfo = [](const OrtSession*, size_t, OrtTypeInfo** t) noexcept -> OrtStatus* { *t = new OrtTypeInfo(-1); return nullptr; };
    a.SessionGetOutputTypeInfo = [](const OrtSession*, size_t i, OrtTypeInfo** t) noexcept -> OrtStatus* { *t = new OrtTypeInfo(static_cast<int>(i)); return nullptr; };
    a.CastTypeInfoToTensorInfo = [](const OrtTypeInfo* t, const OrtTensorTypeAndShapeInfo** i) noexcept -> OrtStatus* { *i = reinterpret_cast<const OrtTensorTypeAndShapeInfo*>(t); return nullptr; };
    a.GetDimensionsCount = [](const OrtTensorTypeAndShapeInfo* i, size_t* n) noexcept -> OrtStatus* { *n = as_type(i)->tensor < 0 ? 4 : 2; return nullptr; };
    a.GetDimensions = [](const OrtTensorTypeAndShapeInfo* i, int64_t* d, size_t n) noexcept -> OrtStatus* {
        const int tensor = as_type(i)->tensor;
        if (tensor < 0) std::copy_n(kInput, n, d);
        else d[0] = -1, d[1] = static_cast<int64_t>(kCounts[tensor]);   // the first size left open
        return nullptr;
    };
    a.CreateTensorWithDataAsOrtValue = [](const OrtMemoryInfo*, void* p, size_t, const int64_t*, size_t, ONNXTensorElementDataType, OrtValue** v) noexcept -> OrtStatus* { *v = new OrtValue(static_cast<float*>(p)); return nullptr; };
    a.Run = [](OrtSession* s, const OrtRunOptions*, const char* const*, const OrtValue* const* in, size_t, const char* const*, size_t n, OrtValue** out) noexcept -> OrtStatus* {
        if (!run(s, in[0])) return &kGone;
        float* const all[4] = { g_out_points, &g_out_score, g_out_mask, g_out_metres };
        for (size_t i = 0; i < n; ++i) out[i] = new OrtValue(all[i]);
        return nullptr;
    };
    a.GetTensorMutableData = [](OrtValue* v, void** p) noexcept -> OrtStatus* { *p = v->data; return nullptr; };
    a.GetErrorMessage = [](const OrtStatus* s) noexcept -> const char* { return s->text; };
    a.ReleaseStatus = [](OrtStatus*) noexcept {};
    a.ReleaseEnv = [](OrtEnv*) noexcept { --g_alive; };
    a.ReleaseMemoryInfo = [](OrtMemoryInfo*) noexcept { --g_alive; };
    a.ReleaseSession = [](OrtSession* s) noexcept { delete s; };
    a.ReleaseSessionOptions = [](OrtSessionOptions* o) noexcept { delete o; };
    a.ReleaseTypeInfo = [](OrtTypeInfo* t) noexcept { delete t; };
    a.ReleaseValue = [](OrtValue* v) noexcept { delete v; };
    return a;
}();
const OrtApiBase kBase = { [](uint32_t) noexcept -> const OrtApi* { return &kApi; }, []() noexcept -> const char* { return "stand-in"; } };

} // namespace

extern "C" {
__declspec(dllexport) const OrtApiBase* OrtGetApiBase() noexcept { return &kBase; }
__declspec(dllexport) OrtStatus* OrtSessionOptionsAppendExecutionProvider_DML(OrtSessionOptions* o, int) {
    if (g_card == Card::Missing) return &kNoCard;
    o->card = true;
    return nullptr;
}

/// The person: 39 points x (x, y, z in pixels of the crop, visibility and presence before the sigmoid). Tests may change them.
__declspec(dllexport) float* standin_points() { return g_points; }
/// How sure it is that somebody is there, 0..1.
__declspec(dllexport) float* standin_score() { return &g_score; }
/// How many environments, sessions, tensors and the like are still to be released.
__declspec(dllexport) int standin_alive() { return g_alive; }
/// The picture of the last run: 256 x 256 x RGB in 0..1. nullptr before the first one.
__declspec(dllexport) const float* standin_input() { return g_last_input; }
/// Threads of the network opened last, and its last setting ("key=value").
__declspec(dllexport) int standin_threads() { return g_threads; }
__declspec(dllexport) const char* standin_setting() { return g_setting.c_str(); }
}

BOOL WINAPI DllMain(HINSTANCE self, DWORD reason, LPVOID) {
    if (reason != DLL_PROCESS_ATTACH) return TRUE;
    wchar_t text[MAX_PATH] = {};
    const std::wstring file(text, GetModuleFileNameW(self, text, MAX_PATH));
    if (file.find(L"nocard.dll") != std::wstring::npos)        g_card = Card::Missing;
    else if (file.find(L"badcard.dll") != std::wstring::npos)  g_card = Card::Fails;
    else if (file.find(L"lostcard.dll") != std::wstring::npos) g_card = Card::GetsLost;
    stand_there();
    return TRUE;
}
