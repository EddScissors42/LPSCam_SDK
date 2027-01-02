/*
 * LPSCam: test of ort_network.hpp and pose_network.hpp with a stand-in for onnxruntime.dll (standin_onnxruntime.cpp), which
 * tests/test_pose_network.py builds and copies beside this program under the names used below.
 *
 * SPDX-License-Identifier: MIT
 */
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "../tracking/pose_network.hpp"

using namespace lpscam;

namespace {

int g_failed = 0;
#define CHECK(what) ((what) ? void() : (void)(++g_failed, std::printf("[FAILED] line %d: %s\n", __LINE__, #what)))

std::string g_log;

struct Loaded {
    HMODULE     dll = nullptr;
    OrtLibrary  library{};
    PoseNetwork net{ [](const char* line) { g_log += std::string(line) + "\n"; } };

    explicit Loaded(const wchar_t* file) : dll(LoadLibraryW(file)) {
        std::string error;
        CHECK(dll && library.open(dll, error));
        g_log.clear();
    }
    bool open(bool card) { return net.open(library, L"the stand-in reads no model", { .card = card }); }
    template <class T> T ask(const char* name) { return reinterpret_cast<T (*)()>(reinterpret_cast<void*>(GetProcAddress(dll, name)))(); }
    int alive() { return ask<int>("standin_alive"); }   // what ONNX Runtime still keeps for us
};

// 640 x 480: the left half red, the right half blue, a green square of 40 pixels around (160, 120)
std::vector<uint8_t> picture() {
    std::vector<uint8_t> yuy2(640u * 480u * 2u);
    for (int y = 0; y < 480; ++y) for (int x = 0; x < 640; x += 2) {
        const bool green = x >= 140 && x < 180 && y >= 100 && y < 140;
        const uint8_t colour[3] = { static_cast<uint8_t>(green ? 150 : x < 320 ? 76 : 29), static_cast<uint8_t>(green ? 44 : x < 320 ? 85 : 255), static_cast<uint8_t>(green ? 21 : x < 320 ? 255 : 107) };
        uint8_t* p = &yuy2[static_cast<size_t>(y * 640 + x) * 2u];
        p[0] = p[2] = colour[0];
        p[1] = colour[1];
        p[3] = colour[2];
    }
    return yuy2;
}

char colour_at(const float* input, int x, int y) {
    const float* p = input + (y * 256 + x) * 3;
    const bool r = p[0] > 0.9f, g = p[1] > 0.9f, b = p[2] > 0.9f, none = p[0] + p[1] + p[2] == 0.0f;
    return none ? '.' : r && !g && !b ? 'r' : g && !r && !b ? 'g' : b && !r && !g ? 'b' : '?';
}

bool near_to(float a, double b, double by = 1e-3) { return std::fabs(a - b) <= by; }

void not_onnx_runtime() {
    OrtLibrary library;
    std::string error;
    CHECK(!library.open(LoadLibraryW(L"version.dll"), error) && !error.empty() && !library.api());
    PoseNetwork net;
    CHECK(!net.open(library, L"", {}) && !net.ready() && !net.network().error().empty());
}

void graphics_cards() {
    Loaded good(L"standin_ort.dll");
    CHECK(good.open(true) && good.net.ready() && g_log.empty());
    CHECK(good.net.network().width() == 256u && good.net.network().input().name == "input" && good.net.network().outputs().size() == 4u && good.net.has_mask());

    for (const wchar_t* file : { L"standin_ort_nocard.dll", L"standin_ort_badcard.dll" }) {   // then the processor, with the same library
        Loaded bad(file);
        CHECK(!bad.open(true) && !bad.net.ready() && !g_log.empty() && !bad.net.network().error().empty() && bad.alive() == 1);   // the library's environment
        CHECK(bad.open(false) && bad.net.ready());
    }

    Loaded lost(L"standin_ort_lostcard.dll");
    CHECK(lost.open(true));
    const auto yuy2 = picture();
    auto look = std::make_unique<PoseLook>();
    int good_looks = 0;
    for (int i = 0; i < 80; ++i) {
        const bool ran = lost.net.look(yuy2.data(), 640, 480, { 320, 240, 480, 0 }, *look);
        good_looks += ran;
        CHECK(ran == look->detected);
        if (!ran) lost.net.add_mask(*look);   // nothing to draw, and nothing breaks
    }
    CHECK(good_looks == 49 && !look->mask_valid && lost.net.ready() && g_log.find("887A0006") != std::string::npos);   // open() took one of the 50
    CHECK(lost.alive() == 3);   // the environment, the session and the input
    CHECK(lost.open(true) && lost.net.look(yuy2.data(), 640, 480, { 320, 240, 480, 0 }, *look) && lost.alive() == 7);   // and four outputs
    lost.net.close();
    CHECK(lost.alive() == 1 && !lost.net.ready());

    LoadLibraryW(L"standin_ort_lostcard.dll");   // kept for one more question
    lost.library.close();
    CHECK(lost.alive() == 0);
    FreeLibrary(lost.dll);
    CHECK(!GetModuleHandleW(L"standin_ort_lostcard.dll"));
}

// How many threads the processor gets, and that they do not keep spinning between two pictures
void processor() {
    Loaded ort(L"standin_ort.dll");
    const auto opened = [&](OrtNetwork::Device device) {
        CHECK(ort.net.open(ort.library, L"", device));
        return std::to_string(ort.ask<int>("standin_threads")) + " " + ort.ask<const char*>("standin_setting");
    };
    CHECK(opened({ .threads = 3, .spin = OrtSpin::Run }) == "3 session.force_spinning_stop=1");
    CHECK(opened({ .threads = 2, .spin = OrtSpin::Off }) == "2 session.intra_op.allow_spinning=0");
    CHECK(opened({ .threads = 4, .spin = OrtSpin::On }) == "4 ");
}

void what_it_sees() {
    Loaded ort(L"standin_ort.dll");
    CHECK(ort.open(false));
    const auto yuy2 = picture();
    auto look = std::make_unique<PoseLook>();

    // Upright, the left 320 x 320: red, the green square in its place, black above the picture
    CHECK(ort.net.look(yuy2.data(), 640, 480, { 160, 120, 320, 0 }, *look));
    const float* seen = ort.ask<const float*>("standin_input");
    CHECK(colour_at(seen, 128, 128) == 'g' && colour_at(seen, 128, 150) == 'r' && colour_at(seen, 20, 200) == 'r' && colour_at(seen, 128, 10) == '.');
    CHECK(look->detected && near_to(look->score, 0.98) && look->slot.tracked == 1u && !look->mask_valid);
    const auto& l = look->slot.landmarks;
    CHECK(near_to(l[0].x * 640, 160) && near_to(l[0].y * 480, 120 + (58.0 / 256 - 0.5) * 320) && near_to(l[11].x * 640, 160 + (144.0 / 256 - 0.5) * 320) && near_to(l[11].z, 16.0 / 256 * 320 / 640));
    CHECK(near_to(l[11].visibility, 0.9933) && near_to(l[11].presence, 0.9526) && near_to(look->slot.presence_score, 0.98));   // 5 and 3 before the sigmoid
    CHECK(near_to(look->slot.world_landmarks[11].x, 16 * 0.0104) && near_to(look->slot.world_landmarks[11].y, 48 * 0.0104) && near_to(look->slot.world_landmarks[11].z, 0.1));   // +Y up
    CHECK(near_to(look->axis[0], 160, 0.01) && near_to(look->axis[1], 120, 0.01) && near_to(look->axis[2], 0, 0.01) && near_to(look->axis[3], -0.4 * 320, 0.01));
    const auto& box = look->slot.bbox;
    CHECK(near_to(box[0] * 640, 127.5) && near_to(box[1] * 480, 28.75) && near_to(box[2] * 640, 192.5) && near_to(box[3] * 480, 227.5));

    // Turned by 90 degrees: what is right in the picture is up in the crop, and the person lies with the head to the right
    constexpr float kQuarter = 1.57079633f;
    CHECK(ort.net.look(yuy2.data(), 640, 480, { 320, 240, 320, kQuarter }, *look));
    seen = ort.ask<const float*>("standin_input");
    CHECK(colour_at(seen, 128, 30) == 'b' && colour_at(seen, 128, 220) == 'r');
    CHECK(near_to(l[0].x * 640, 320 + (0.5 - 58.0 / 256) * 320, 0.01) && near_to(l[0].y * 480, 240, 0.01));
    CHECK(near_to(look->slot.world_landmarks[0].x, 70 * 0.0104) && near_to(look->slot.world_landmarks[0].y, 0));

    // The silhouette: lying here, then standing. The network gives +3 and -3, which are 95 % and 5 %
    constexpr int kW = skalitz::SilhouetteGrid::kW, kH = skalitz::SilhouetteGrid::kH;
    const auto grid = [&](double x, double y) { return look->mask_grid[static_cast<size_t>(y / 480 * kH) * kW + static_cast<size_t>(x / 640 * kW)]; };
    ort.net.add_mask(*look);
    CHECK(look->mask_valid && near_to(grid(400, 240), 0.9526) && near_to(grid(320, 160), 0.0474) && near_to(grid(240, 240), 0.9526));
    std::vector<uint8_t> mask(320u * 240u, 7u);
    CHECK(ort.net.look(yuy2.data(), 640, 480, { 320, 240, 480, 0 }, *look) && !look->mask_valid);
    ort.net.add_mask(*look, mask.data());
    CHECK(look->mask_valid && near_to(grid(320, 240), 0.9526) && near_to(grid(200, 240), 0.0474) && near_to(grid(320, 160), 0.9526) && grid(20, 240) == 0.0f);
    CHECK(mask[120u * 320u + 160u] == 1u && mask[120u * 320u + 100u] == 0u);

    // Somebody else is taken out of the picture: the green square was where their torso is
    LPSCamBodySlot other{};
    for (auto& p : other.landmarks) p = { 160.0f / 640, 120.0f / 480, 0.0f, 0.0f, 0.0f };
    for (const auto& [i, x, y] : { std::tuple{ 11, 190.0f, 80.0f }, std::tuple{ 12, 130.0f, 80.0f }, std::tuple{ 23, 180.0f, 160.0f }, std::tuple{ 24, 140.0f, 160.0f } }) {
        other.landmarks[i] = { x / 640, y / 480, 0.0f, 1.0f, 1.0f };
    }
    const LPSCamBodySlot* const others[1] = { &other };
    CHECK(ort.net.look(yuy2.data(), 640, 480, { 160, 120, 320, 0 }, *look, { others, 1, nullptr }));
    CHECK(colour_at(ort.ask<const float*>("standin_input"), 128, 128) == 'r');
    for (const int hidden : { 0, 1 }) {   // and out of a turned crop
        CHECK(ort.net.look(yuy2.data(), 640, 480, { 240, 200, 320, kQuarter }, *look, { others, hidden, nullptr }));
        CHECK(colour_at(ort.ask<const float*>("standin_input"), 64, 192) == (hidden ? 'r' : 'g'));
    }

    // Nobody: the score alone
    *ort.ask<float*>("standin_score") = 0.30f;
    CHECK(ort.net.look(yuy2.data(), 640, 480, { 320, 240, 480, 0 }, *look));
    CHECK(!look->detected && near_to(look->score, 0.30) && look->slot.tracked == 0u && !look->mask_valid);
}

} // namespace

int main() {
    not_onnx_runtime();
    graphics_cards();
    processor();
    what_it_sees();
    std::printf(g_failed ? "%d checks failed\n" : "all checks passed\n", g_failed);
    return g_failed ? 1 : 0;
}
