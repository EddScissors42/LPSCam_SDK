/*
 * LPSCamService.exe — Native PlayStation 4 Camera Multi-Client Frame & Body Broker (C++20)
 *
 * Responsibilities:
 *   - Hosts \\.\pipe\LPSCamControl (refcounted multi-client control channel)
 *   - Publishes zero-copy stereo L+R YUY2 frames to Global\LPSCamVideo ('LPV1', seqlock)
 *   - Publishes on-demand ONNX Runtime body tracking & 320x240 silhouette to Global\LPSCamBody ('LPB1')
 *   - Opens OV580 WinUSB 8-URB capture ONLY while active_clients > 0
 *   - Loads onnxruntime.dll + pose_landmark_full.onnx (+ pose_detection.onnx) ONLY while body_clients > 0
 *   - Tracks up to LPSCAM_MAX_BODIES bodies (multi_body_tracker.hpp; player_gate.hpp: who of them plays), single body without the
 *     detector model
 *   - Immediately releases USB & ONNX resources when last client disconnects or crashes
 *
 * SPDX-License-Identifier: MIT
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../include/lpscam.h"
#include "../include/lpscam_ipc.h"
#include "../common/ipc_win32.hpp"
#include "../common/winusb_ov580.hpp"
#include "../common/sensor_clock.hpp"
#include "../common/body_pacer.hpp"
#include "../skalitz_cpp/skalitz_pipeline.hpp"
#include "onnx_backend.hpp"
#include "pose_detector.hpp"
#include "multi_body_tracker.hpp"
#include "player_gate.hpp"
#include "background_detector.hpp"
#include "process_priority.hpp"
#include "quality_governor.hpp"

using namespace lpscam;

namespace {

constexpr const char* kServiceVersion = "LPSCamService v0.3.0 (Skalitz C++20)";

std::atomic<bool>     g_shutdown{ false };
HANDLE                g_stop_event = nullptr;
bool                  g_synthetic_mode = false;
bool                  g_force_real_onnx = false;
uint32_t              g_synthetic_bodies = 0;       // --test-synthetic-bodies=N (1..4): synthetic multi-body path
double                g_synthetic_drop_after_s = 0; // --test-synthetic-drop-after=S: the last synthetic body leaves
uint32_t              g_synthetic_phase_limit = 0;  // --test-synthetic-phase-limit=K (1..4): tracker limit (default N)
double                g_synthetic_load_ms = 0.0;    // --test-synthetic-load=MS[:SECONDS]: extra cost of a frame (quality control)
double                g_synthetic_load_s = 0.0;     //   for the first SECONDS only (0 = always)
bool                  g_log_body_timing = false;    // --log-body-timing: per-second body loop summary
bool                  g_managed_mode = false;
bool                  g_shm_uses_global = false;

IpcNames              g_names;

// Video SHM ('LPV1')
HANDLE                g_h_map = nullptr;
uint8_t*              g_shm_base = nullptr;
LPSCamVideoHeader*    g_hdr = nullptr;
HANDLE                g_ev_video_ready = nullptr;

// Body SHM ('LPB1')
HANDLE                g_h_body_map = nullptr;
uint8_t*              g_body_base = nullptr;
LPSCamBodyHeader*     g_body_hdr = nullptr;
HANDLE                g_ev_body_ready = nullptr;

// Frame tick events (two manual-reset events per channel, LPSCAM_TICK_INDEX in lpscam_ipc.h): the wait
// objects PSCamera10.dll blocks on for a NEW frame. The older *Ready events are kept unchanged.
HANDLE                g_ev_video_tick[2] = { nullptr, nullptr };
HANDLE                g_ev_body_tick[2]  = { nullptr, nullptr };

// Called after the closing seq store of the stable seq `stable_seq` (see lpscam_ipc.h for the protocol).
static void signal_frame_ticks(HANDLE* ticks, uint64_t stable_seq) {
    const unsigned b = LPSCAM_TICK_INDEX(stable_seq);
    if (ticks[1u - b]) {
        SetEvent(ticks[1u - b]);   // wake readers that are behind (also covers a skipped seq after a restart)
        ResetEvent(ticks[1u - b]); // readers of stable_seq wait on this one
    }
    if (ticks[b]) SetEvent(ticks[b]);
}

std::mutex            g_state_mtx;
uint32_t              g_active_clients = 0;
uint32_t              g_body_clients = 0;
// Restart recovery ("orphan" readers): client DLL handles opened against a previous service
// instance keep their LPV1 / LPB1 mappings but lost their pipe, so they can never HELLO again.
// g_orphan_video counts them (from the section handle count); g_orphan_body_hold keeps the body
// worker alive for them. Both are guarded by g_state_mtx and only ever shrink after startup.
uint32_t              g_orphan_video = 0;
bool                  g_orphan_body_hold = false;
std::thread           g_orphan_thread;
uint32_t              g_req_w = 1280;
uint32_t              g_req_h = 800;
uint32_t              g_req_fps = 60;
std::atomic<bool>     g_led_desired{ true };
std::atomic<bool>     g_led_dirty{ false };
std::atomic<bool>     g_mode_dirty{ false };
std::atomic<bool>     g_capture_stop{ false };
std::atomic<bool>     g_capture_active{ false };
std::atomic<uint32_t> g_device_state{ LPSCAM_STATE_READY };
std::thread           g_capture_thread;   // guarded by g_capture_life_mtx

// Capture worker phase, published for HELLO so the first client waits for a terminal state
// (STREAMING / FAILED) instead of a fixed delay (a bootloader firmware upload takes seconds).
enum CapturePhase : int {
    CAPTURE_PHASE_IDLE      = 0,
    CAPTURE_PHASE_OPENING   = 1,
    CAPTURE_PHASE_UPLOADING = 2,
    CAPTURE_PHASE_STREAMING = 3,
    CAPTURE_PHASE_FAILED    = 4,
};
std::atomic<int>      g_capture_phase{ CAPTURE_PHASE_IDLE };
constexpr ULONGLONG   kHelloOpenWaitMs = 8000u;

std::atomic<bool>     g_body_stop{ false };
std::atomic<int>      g_body_init_state{ 0 }; // 0=idle, 1=ready, -1=unavailable
std::thread           g_body_thread;      // guarded by g_body_life_mtx

// Worker lifecycle locks. Each is held across "refcount change + start" and across
// "refcount change + stop + join", so a client leaving and a client arriving at the same
// moment are serialized (never a refcount of 1 with no worker, never two workers, never a
// stop flag cleared while an old worker still runs). Lock order: *_life_mtx before
// g_state_mtx; never take a *_life_mtx while holding g_state_mtx.
std::mutex            g_capture_life_mtx;
std::mutex            g_body_life_mtx;

// Pipe client threads (joined on shutdown before the shared memory is unmapped)
struct ClientThread {
    std::thread                        th;
    std::shared_ptr<std::atomic<bool>> done;
};
std::mutex                g_client_threads_mtx;
std::vector<ClientThread> g_client_threads;
// Pipe instances currently owned by client threads (each closes its handle before decrementing).
std::atomic<uint32_t>     g_live_client_pipes{ 0 };

// What a previous service instance left in the named sections (read by init_shared_memory).
struct PreviousInstanceState {
    bool     video_existed       = false; // LPV1 section already existed with a valid header
    bool     body_existed        = false; // LPB1 section already existed with a valid header
    uint32_t video_clients       = 0;     // header active_clients the old writer last published
    uint32_t body_clients        = 0;     // header active_body_clients the old writer last published
    uint32_t width = 0, height = 0, fps = 0;
    uint64_t video_seq           = 0;
    bool     video_seq_was_odd   = false; // old writer died inside a seqlock write
    bool     body_seq_was_odd    = false;
};
PreviousInstanceState g_prev;

// Both require g_state_mtx held.
static uint32_t video_clients_locked() { return g_active_clients + g_orphan_video; }
static uint32_t body_clients_locked()  { return g_body_clients + (g_orphan_body_hold ? 1u : 0u); }

static void write_u16_le(uint8_t* dst, uint16_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

static void write_u32_le(uint8_t* dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

static uint32_t read_u32_le(const uint8_t* src) {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

static uint32_t probe_current_device_state() {
    if (g_synthetic_mode && !g_force_real_onnx) {
        return g_capture_active.load() ? LPSCAM_STATE_STREAMING : LPSCAM_STATE_READY;
    }
    if (g_capture_active.load()) {
        return LPSCAM_STATE_STREAMING;
    }
    if (!find_ps4_winusb_paths(false, true).empty()) {
        return LPSCAM_STATE_READY;
    }
    if (!find_ps4_winusb_paths(true, false).empty()) {
        return LPSCAM_STATE_BOOTLOADER;
    }
    auto pnp = enumerate_present_usb_device_ids();
    for (const auto& id : pnp) {
        if (id.find(L"VID_05A9&PID_0580") != std::wstring::npos ||
            id.find(L"VID_05A9&PID_058A") != std::wstring::npos ||
            id.find(L"VID_05A9&PID_058B") != std::wstring::npos) {
            return LPSCAM_STATE_DRIVER_MISSING;
        }
    }
    return LPSCAM_STATE_DISCONNECTED;
}

static void publish_metadata_only(uint32_t state, uint32_t clients, bool led) {
    if (!g_hdr) return;
    g_hdr->device_state = state;
    g_hdr->active_clients = clients;
    uint32_t flags = g_synthetic_mode ? LPSCAM_VIDEO_FLAG_SYNTHETIC : 0u;
    if (led) flags |= LPSCAM_VIDEO_FLAG_LED_ON;
    g_hdr->flags = flags;
}

static void reset_body_shm_idle() {
    if (!g_body_hdr) return;
    ResetEvent(g_ev_body_ready);
    uint64_t next_seq = g_body_hdr->seq + 1u;
    if ((next_seq & 1u) == 0u) ++next_seq;
    InterlockedExchange64(reinterpret_cast<volatile LONG64*>(&g_body_hdr->seq), static_cast<LONG64>(next_seq));
    MemoryBarrier();

    std::memset(g_body_base + LPSCAM_BODY_SLOTS_OFFSET, 0, LPSCAM_BODY_SLOTS_BYTES + LPSCAM_MASK_BYTES);
    g_body_hdr->tracked_mask        = 0u;
    g_body_hdr->active_body_clients = 0u;
    g_body_hdr->provider_id         = LPSCAM_PROVIDER_NONE;
    g_body_hdr->inference_ms        = 0.0f;
    g_body_hdr->flags               = 0u;
    g_body_hdr->timestamp_us        = monotonic_us();

    MemoryBarrier();
    InterlockedExchange64(reinterpret_cast<volatile LONG64*>(&g_body_hdr->seq), static_cast<LONG64>(next_seq + 1u));
    signal_frame_ticks(g_ev_body_tick, next_seq + 1u);
}

// Creates or reopens a named section and reports whether it already existed. A section survives
// a service crash/restart for as long as any client DLL handle still holds it (the DLL keeps its
// mapping handle open until LPSCam_Close), so reopening the SAME name lets those readers resume.
static HANDLE create_or_open_section(LPSECURITY_ATTRIBUTES sa, uint32_t bytes, const std::wstring& name, bool& existed) {
    SetLastError(ERROR_SUCCESS);
    HANDLE h = CreateFileMappingW(INVALID_HANDLE_VALUE, sa, PAGE_READWRITE, 0, bytes, name.c_str());
    existed = (h != nullptr && GetLastError() == ERROR_ALREADY_EXISTS);
    return h;
}

// Marks a reopened seqlock as "write in progress" without exposing anything: an even seq is
// bumped to odd (readers then wait), an odd seq (the previous writer died between its two
// stores) is left odd. Every publisher computes next = seq + 1, rounded up to odd, then stores
// next + 1, so the first publish after a restart repairs the lock and keeps seq monotonic
// (an already-open reader's last_seq can never match a reused value).
static void park_seqlock_odd(uint64_t* seq_ptr) {
    const uint64_t s = __atomic_load_n(seq_ptr, __ATOMIC_ACQUIRE);
    if ((s & 1u) == 0u) {
        InterlockedExchange64(reinterpret_cast<volatile LONG64*>(seq_ptr), static_cast<LONG64>(s + 1u));
    }
    MemoryBarrier();
}

// End of a capture session: the last picture must not be the first one of the next session, nor stay readable in the
// shared memory once nobody uses the camera. An odd seq reads as "no frame yet".
static void clear_video_picture() {
    if (!g_hdr || !g_shm_base) return;
    ResetEvent(g_ev_video_ready);
    park_seqlock_odd(&g_hdr->seq);
    std::memset(g_shm_base + LPSCAM_VIDEO_LEFT_OFFSET, 0, LPSCAM_VIDEO_SHM_BYTES - LPSCAM_VIDEO_LEFT_OFFSET);
}

static bool init_shared_memory() {
    SecurityAttributesGuard sa_shm(SDDL_SHM_READONLY);
    SecurityAttributesGuard sa_ev(SDDL_EVENT_WAITONLY);

    bool video_existed = false;
    bool body_existed  = false;
    bool try_global = !g_names.custom_namespace;
    if (try_global) {
        g_h_map = create_or_open_section(sa_shm.get(), LPSCAM_VIDEO_SHM_BYTES, g_names.shm_video_global, video_existed);
        if (g_h_map) {
            g_shm_uses_global = true;
            g_ev_video_ready = CreateEventW(sa_ev.get(), TRUE, FALSE, g_names.ev_video_global.c_str());
            g_h_body_map = create_or_open_section(sa_shm.get(), LPSCAM_BODY_SHM_BYTES, g_names.shm_body_global,
                                                  body_existed);
            g_ev_body_ready = CreateEventW(sa_ev.get(), TRUE, FALSE, g_names.ev_body_global.c_str());
            for (int i = 0; i < 2; ++i) {
                g_ev_video_tick[i] = CreateEventW(sa_ev.get(), TRUE, FALSE, g_names.ev_video_tick_global[i].c_str());
                g_ev_body_tick[i]  = CreateEventW(sa_ev.get(), TRUE, FALSE, g_names.ev_body_tick_global[i].c_str());
            }
        }
    }
    if (!g_h_map) {
        g_shm_uses_global = false;
        g_h_map = create_or_open_section(nullptr, LPSCAM_VIDEO_SHM_BYTES, g_names.shm_video_local, video_existed);
        if (!g_h_map) return false;
        g_ev_video_ready = CreateEventW(nullptr, TRUE, FALSE, g_names.ev_video_local.c_str());
        g_h_body_map = create_or_open_section(nullptr, LPSCAM_BODY_SHM_BYTES, g_names.shm_body_local, body_existed);
        g_ev_body_ready = CreateEventW(nullptr, TRUE, FALSE, g_names.ev_body_local.c_str());
        for (int i = 0; i < 2; ++i) {
            g_ev_video_tick[i] = CreateEventW(nullptr, TRUE, FALSE, g_names.ev_video_tick_local[i].c_str());
            g_ev_body_tick[i]  = CreateEventW(nullptr, TRUE, FALSE, g_names.ev_body_tick_local[i].c_str());
        }
    }
    if (!g_ev_video_ready || !g_h_body_map || !g_ev_body_ready) {
        return false;
    }
    if (!g_ev_video_tick[0] || !g_ev_video_tick[1] || !g_ev_body_tick[0] || !g_ev_body_tick[1]) {
        // Not fatal: PSCamera10.dll falls back to a 1 ms high-resolution poll without the tick events.
        service_log("[WARN] frame tick events unavailable (err=%lu); readers fall back to polling",
                    static_cast<unsigned long>(GetLastError()));
    }

    g_shm_base = reinterpret_cast<uint8_t*>(
        MapViewOfFile(g_h_map, FILE_MAP_ALL_ACCESS, 0, 0, LPSCAM_VIDEO_SHM_BYTES)
    );
    g_body_base = reinterpret_cast<uint8_t*>(
        MapViewOfFile(g_h_body_map, FILE_MAP_ALL_ACCESS, 0, 0, LPSCAM_BODY_SHM_BYTES)
    );
    if (!g_shm_base || !g_body_base) {
        return false;
    }

    g_hdr = reinterpret_cast<LPSCamVideoHeader*>(g_shm_base);
    g_prev = PreviousInstanceState{};
    if (video_existed && g_hdr->magic == LPSCAM_VIDEO_MAGIC && g_hdr->version == LPSCAM_VIDEO_VERSION) {
        // Restart with readers still attached: keep the header (magic, geometry, seq) in place so
        // their mapped views stay valid, park the seqlock odd and let the first publish repair it.
        g_prev.video_existed     = true;
        g_prev.video_clients     = g_hdr->active_clients;
        g_prev.width             = g_hdr->width;
        g_prev.height            = g_hdr->height;
        g_prev.fps               = g_hdr->fps;
        g_prev.video_seq         = g_hdr->seq;
        g_prev.video_seq_was_odd = (g_hdr->seq & 1u) != 0u;
        park_seqlock_odd(&g_hdr->seq);
        g_hdr->header_size    = LPSCAM_VIDEO_HEADER_SIZE;
        g_hdr->left_offset    = LPSCAM_VIDEO_LEFT_OFFSET;
        g_hdr->right_offset   = LPSCAM_VIDEO_RIGHT_OFFSET;
        g_hdr->timestamp_us   = monotonic_us();
        g_hdr->device_state   = probe_current_device_state();
        g_hdr->active_clients = 0;
        g_hdr->flags          = g_synthetic_mode ? LPSCAM_VIDEO_FLAG_SYNTHETIC : 0u;
    } else {
        std::memset(g_shm_base, 0, LPSCAM_VIDEO_HEADER_SIZE);
        g_hdr->magic          = LPSCAM_VIDEO_MAGIC;
        g_hdr->version        = LPSCAM_VIDEO_VERSION;
        g_hdr->header_size    = LPSCAM_VIDEO_HEADER_SIZE;
        g_hdr->flags          = g_synthetic_mode ? LPSCAM_VIDEO_FLAG_SYNTHETIC : 0u;
        g_hdr->seq            = 0;
        g_hdr->timestamp_us   = monotonic_us();
        g_hdr->uvc_pts        = 0;
        g_hdr->device_state   = probe_current_device_state();
        g_hdr->width          = g_req_w;
        g_hdr->height         = g_req_h;
        g_hdr->fps            = g_req_fps;
        g_hdr->active_clients = 0;
        g_hdr->left_offset    = LPSCAM_VIDEO_LEFT_OFFSET;
        g_hdr->right_offset   = LPSCAM_VIDEO_RIGHT_OFFSET;
    }

    g_body_hdr = reinterpret_cast<LPSCamBodyHeader*>(g_body_base);
    if (body_existed && g_body_hdr->magic == LPSCAM_BODY_MAGIC && g_body_hdr->version == LPSCAM_BODY_VERSION) {
        g_prev.body_existed     = true;
        g_prev.body_clients     = g_body_hdr->active_body_clients;
        g_prev.body_seq_was_odd = (g_body_hdr->seq & 1u) != 0u;
        g_body_hdr->header_size = LPSCAM_BODY_HEADER_SIZE;
        // Publishes the idle state (provider NONE, zeroed slots) through the seqlock; an odd seq
        // left by a crashed writer is repaired by the same odd -> even sequence.
        reset_body_shm_idle();
    } else {
        std::memset(g_body_base, 0, LPSCAM_BODY_SHM_BYTES);
        g_body_hdr->magic               = LPSCAM_BODY_MAGIC;
        g_body_hdr->version             = LPSCAM_BODY_VERSION;
        g_body_hdr->header_size         = LPSCAM_BODY_HEADER_SIZE;
        g_body_hdr->flags               = 0u;
        g_body_hdr->seq                 = 0u;
        g_body_hdr->timestamp_us        = monotonic_us();
        g_body_hdr->source_video_seq    = 0u;
        g_body_hdr->tracked_mask        = 0u;
        g_body_hdr->active_body_clients = 0u;
        g_body_hdr->provider_id         = LPSCAM_PROVIDER_NONE;
        g_body_hdr->inference_ms        = 0.0f;
        g_body_hdr->mask_width          = LPSCAM_MASK_WIDTH;
        g_body_hdr->mask_height         = LPSCAM_MASK_HEIGHT;
    }
    return true;
}

static void cleanup_shared_memory() {
    // Called only after every client and worker thread has been joined; the lock is a guard
    // against any straggler that checks g_hdr / g_body_hdr under g_state_mtx.
    std::lock_guard<std::mutex> lk(g_state_mtx);
    if (g_body_base)     { UnmapViewOfFile(g_body_base); g_body_base = nullptr; g_body_hdr = nullptr; }
    if (g_ev_body_ready) { CloseHandle(g_ev_body_ready); g_ev_body_ready = nullptr; }
    if (g_h_body_map)    { CloseHandle(g_h_body_map);    g_h_body_map = nullptr; }

    if (g_shm_base)       { UnmapViewOfFile(g_shm_base);  g_shm_base = nullptr; g_hdr = nullptr; }
    if (g_ev_video_ready) { CloseHandle(g_ev_video_ready); g_ev_video_ready = nullptr; }
    if (g_h_map)          { CloseHandle(g_h_map);         g_h_map = nullptr; }

    for (int i = 0; i < 2; ++i) {
        if (g_ev_video_tick[i]) { CloseHandle(g_ev_video_tick[i]); g_ev_video_tick[i] = nullptr; }
        if (g_ev_body_tick[i])  { CloseHandle(g_ev_body_tick[i]);  g_ev_body_tick[i] = nullptr; }
    }
}

// ============================================================================
// Synthetic Stereo YUY2 Generator (CI & Multi-Client Tests Without USB)
// ============================================================================
static void fill_synthetic_yuy2_eye(uint8_t* dst, uint32_t w, uint32_t h, uint32_t frame_idx, bool is_right) {
    const uint8_t base_u = is_right ? 90u : 175u;
    const uint8_t base_v = is_right ? 160u : 95u;
    const uint32_t bar_x = ((frame_idx * 16u) % (w > 64u ? (w - 64u) : 1u)) & ~1u;

    for (uint32_t y = 0; y < h; ++y) {
        uint8_t* row = dst + static_cast<size_t>(y) * w * 2u;
        uint8_t base_y = static_cast<uint8_t>(48u + ((y * 120u) / (h ? h : 1u)));
        for (uint32_t x = 0; x + 1u < w; x += 2u) {
            bool in_bar = (x >= bar_x && x < bar_x + 48u);
            uint8_t luma = in_bar ? 235u : base_y;
            row[x * 2u + 0u] = luma;
            row[x * 2u + 1u] = in_bar ? 128u : base_u;
            row[x * 2u + 2u] = luma;
            row[x * 2u + 3u] = in_bar ? 128u : base_v;
        }
    }
}

static void run_synthetic_capture_loop() {
    uint32_t frame_idx = 0;
    g_capture_active.store(true);
    g_device_state.store(LPSCAM_STATE_STREAMING);
    g_capture_phase.store(CAPTURE_PHASE_STREAMING);

    while (!g_capture_stop.load() && !g_shutdown.load()) {
        uint32_t w, h, fps, clients;
        {
            std::lock_guard<std::mutex> lk(g_state_mtx);
            IspGeometry g = find_isp_geometry(g_req_w, g_req_h, g_req_fps);
            w = g.eye_w;
            h = g.eye_h;
            fps = g.fps;
            clients = video_clients_locked();
        }

        uint8_t* left_dst  = g_shm_base + LPSCAM_VIDEO_LEFT_OFFSET;
        uint8_t* right_dst = g_shm_base + LPSCAM_VIDEO_RIGHT_OFFSET;

        ResetEvent(g_ev_video_ready);
        uint64_t next_seq = g_hdr->seq + 1u;
        if ((next_seq & 1u) == 0u) ++next_seq;
        InterlockedExchange64(reinterpret_cast<volatile LONG64*>(&g_hdr->seq), static_cast<LONG64>(next_seq));
        MemoryBarrier();

        fill_synthetic_yuy2_eye(left_dst, w, h, frame_idx, false);
        fill_synthetic_yuy2_eye(right_dst, w, h, frame_idx, true);

        g_hdr->width          = w;
        g_hdr->height         = h;
        g_hdr->fps            = fps;
        g_hdr->uvc_pts        = frame_idx * 16667u;
        g_hdr->timestamp_us   = monotonic_us();
        g_hdr->device_state   = LPSCAM_STATE_STREAMING;
        g_hdr->active_clients = clients;
        g_hdr->flags          = LPSCAM_VIDEO_FLAG_SYNTHETIC | (g_led_desired.load() ? LPSCAM_VIDEO_FLAG_LED_ON : 0u);

        MemoryBarrier();
        InterlockedExchange64(reinterpret_cast<volatile LONG64*>(&g_hdr->seq), static_cast<LONG64>(next_seq + 1u));
        SetEvent(g_ev_video_ready);
        signal_frame_ticks(g_ev_video_tick, next_seq + 1u);

        ++frame_idx;
        DWORD sleep_ms = fps > 0 ? static_cast<DWORD>((std::max)(8u, 1000u / (std::min)(fps, 60u))) : 16u;
        Sleep(sleep_ms);
    }

    clear_video_picture();
    g_capture_active.store(false);
    g_capture_phase.store(CAPTURE_PHASE_IDLE);
    g_device_state.store(LPSCAM_STATE_READY);
    publish_metadata_only(LPSCAM_STATE_READY, 0, false);
}

// ============================================================================
// On-Demand Body Tracking Thread (Global\LPSCamBody 'LPB1')
// ============================================================================
/*
 * Publishes all LPSCAM_MAX_BODIES slots + the composited 320x240 index mask in one seqlock write.
 * tracked_mask = OR(slots[i].tracked << i); free slots are published zeroed; mask value = slot + 1.
 * inference_ms = sum of this frame's backend runs (landmark ROIs + person detector).
 * timestamp_us = time of the source video frame, or of the 30 Hz step the pacer blended the pose to: games derive
 * speed from it, so the varying inference time must not show up in the spacing.
 */
static void publish_bodies_to_shm(
    const LPSCamBodySlot* slots_in,
    const uint8_t* mask_320x240,
    uint64_t source_video_seq,
    uint64_t frame_ts_us,
    uint32_t provider_id,
    float inference_ms,
    bool is_synthetic,
    bool skalitz_active,
    int watching = 0
) {
    uint32_t body_clients = 0;
    {
        std::lock_guard<std::mutex> lk(g_state_mtx);
        body_clients = body_clients_locked();
    }

    ResetEvent(g_ev_body_ready);
    uint64_t next_seq = g_body_hdr->seq + 1u;
    if ((next_seq & 1u) == 0u) ++next_seq;
    InterlockedExchange64(reinterpret_cast<volatile LONG64*>(&g_body_hdr->seq), static_cast<LONG64>(next_seq));
    MemoryBarrier();

    auto* slots = reinterpret_cast<LPSCamBodySlot*>(g_body_base + LPSCAM_BODY_SLOTS_OFFSET);
    std::memset(slots, 0, LPSCAM_BODY_SLOTS_BYTES);
    uint32_t tracked_mask = 0u;
    for (uint32_t i = 0; i < LPSCAM_MAX_BODIES; ++i) {
        if (slots_in[i].tracked) {
            slots[i] = slots_in[i];
            tracked_mask |= 1u << i;
        }
    }

    uint8_t* mask_dst = g_body_base + LPSCAM_BODY_MASK_OFFSET;
    if (mask_320x240) {
        std::memcpy(mask_dst, mask_320x240, LPSCAM_MASK_BYTES);
    } else {
        std::memset(mask_dst, 0, LPSCAM_MASK_BYTES);
    }

    g_body_hdr->timestamp_us        = frame_ts_us ? frame_ts_us : monotonic_us();
    g_body_hdr->source_video_seq    = source_video_seq;
    g_body_hdr->tracked_mask        = tracked_mask;
    g_body_hdr->active_body_clients = body_clients;
    g_body_hdr->provider_id         = provider_id;
    g_body_hdr->inference_ms        = inference_ms;
    g_body_hdr->mask_width          = LPSCAM_MASK_WIDTH;
    g_body_hdr->mask_height         = LPSCAM_MASK_HEIGHT;
    uint32_t flags = mask_320x240 ? LPSCAM_BODY_FLAG_MASK_VALID : 0u;
    if (is_synthetic)   flags |= LPSCAM_BODY_FLAG_SYNTHETIC;
    if (skalitz_active) flags |= LPSCAM_BODY_FLAG_SKALITZ_ACTIVE;
    flags |= static_cast<uint32_t>(watching) << LPSCAM_BODY_FLAG_WATCHING_SHIFT;
    g_body_hdr->flags = flags;

    MemoryBarrier();
    InterlockedExchange64(reinterpret_cast<volatile LONG64*>(&g_body_hdr->seq), static_cast<LONG64>(next_seq + 1u));
    SetEvent(g_ev_body_ready);
    signal_frame_ticks(g_ev_body_tick, next_seq + 1u);
}

static void fill_synthetic_body(uint32_t tick, LPSCamBodySlot& slot, uint8_t* mask_320x240) {
    std::memset(&slot, 0, sizeof(slot));
    slot.tracked        = 1u;
    slot.body_id        = 1u;
    slot.depth_source   = LPSCAM_DEPTH_MONOCULAR;
    slot.presence_score = 0.96f;
    slot.center_x_m     = 0.0f;
    slot.center_y_m     = 0.05f;
    slot.depth_m        = 2.10f;
    slot.bbox[0]        = 0.30f;
    slot.bbox[1]        = 0.14f;
    slot.bbox[2]        = 0.70f;
    slot.bbox[3]        = 0.92f;

    const float wave = 0.06f * std::sin(static_cast<float>(tick) * 0.25f);
    slot.energy_raw  = std::fabs(wave) * 10.0f;
    slot.energy_norm = std::clamp(slot.energy_raw, 0.0f, 1.0f);

    auto set_lm = [&](uint32_t idx, float x, float y, float z) {
        slot.landmarks[idx] = { x, y, z, 0.95f, 0.95f };
        slot.world_landmarks[idx] = { (x - 0.5f) * 1.6f, (0.55f - y) * 1.6f, z };
    };

    // Head (0..10)
    for (uint32_t i = 0; i <= 10; ++i) set_lm(i, 0.50f, 0.20f, -0.05f);
    // Shoulders & Arms (11..22)
    set_lm(11, 0.42f, 0.34f, 0.0f);
    set_lm(12, 0.58f, 0.34f, 0.0f);
    set_lm(13, 0.35f, 0.46f + wave * 0.5f, -0.04f);
    set_lm(14, 0.65f, 0.46f - wave * 0.5f, -0.04f);
    set_lm(15, 0.31f, 0.56f + wave, -0.08f);
    set_lm(16, 0.69f, 0.56f - wave, -0.08f);
    for (uint32_t i = 17; i <= 22; i += 2) set_lm(i, 0.30f, 0.58f + wave, -0.09f);
    for (uint32_t i = 18; i <= 22; i += 2) set_lm(i, 0.70f, 0.58f - wave, -0.09f);
    // Hips & Legs (23..32)
    set_lm(23, 0.45f, 0.56f, 0.0f);
    set_lm(24, 0.55f, 0.56f, 0.0f);
    set_lm(25, 0.44f, 0.74f, 0.02f);
    set_lm(26, 0.56f, 0.74f, 0.02f);
    set_lm(27, 0.44f, 0.90f, 0.04f);
    set_lm(28, 0.56f, 0.90f, 0.04f);
    set_lm(29, 0.43f, 0.92f, 0.05f);
    set_lm(30, 0.57f, 0.92f, 0.05f);
    set_lm(31, 0.42f, 0.92f, 0.02f);
    set_lm(32, 0.58f, 0.92f, 0.02f);

    // Oval person silhouette mask in 320x240
    std::memset(mask_320x240, 0, LPSCAM_MASK_BYTES);
    for (uint32_t y = 32; y < 224; ++y) {
        float dy = (static_cast<float>(y) - 128.0f) / 92.0f;
        uint8_t* row = mask_320x240 + static_cast<size_t>(y) * LPSCAM_MASK_WIDTH;
        for (uint32_t x = 96; x < 224; ++x) {
            float dx = (static_cast<float>(x) - 160.0f) / 56.0f;
            if (dx * dx + dy * dy <= 1.0f) row[x] = 1u;
        }
    }
}

/*
 * Waits until a video frame past `last_video_seq` may be there (or 20 ms, so the stop flags are seen). Sleep(4) took
 * up to a whole 15.6 ms timer tick: at 60 fps the body then came a frame late whenever the tracker was faster than
 * the camera. Same tick protocol as PSCamera10.dll (lpscam_ipc.h).
 */
static void wait_for_new_video(uint64_t last_video_seq) {
    const uint64_t seen = g_hdr ? __atomic_load_n(&g_hdr->seq, __ATOMIC_ACQUIRE) : 0u;
    if (seen != 0u && (seen & 1u) == 0u && seen != last_video_seq) {
        Sleep(1);   // already there but not usable (torn copy, no picture size yet): try again soon, never spin
        return;
    }
    const unsigned want = (seen & 1u) != 0u ? LPSCAM_TICK_INDEX(seen + 1u) : 1u - LPSCAM_TICK_INDEX(last_video_seq);
    if (!g_ev_video_tick[want] || WaitForSingleObject(g_ev_video_tick[want], 20) == WAIT_FAILED) Sleep(4);
}

static bool copy_latest_stereo_yuy2_from_shm(
    uint64_t& last_video_seq,
    std::vector<uint8_t>& left_dst,
    std::vector<uint8_t>& right_dst,
    uint32_t& out_w,
    uint32_t& out_h,
    uint64_t& out_ts_us
) {
    if (!g_hdr) return false;
    uint64_t seq1 = 0;
    LPSCamVideoHeader snap{};
    // A frame replaced during the copy: take the newer one at once instead of waiting for yet another
    for (int attempt = 0; ; ++attempt) {
        if (attempt == 3) return false;
        seq1 = __atomic_load_n(&g_hdr->seq, __ATOMIC_ACQUIRE);
        if (seq1 == 0u || (seq1 & 1u) != 0u || seq1 == last_video_seq) return false;

        snap = *g_hdr;
        if (snap.width == 0u || snap.height == 0u || snap.width > LPSCAM_MAX_WIDTH || snap.height > LPSCAM_MAX_HEIGHT) {
            return false;
        }
        const uint32_t bytes = snap.width * snap.height * 2u;
        if (left_dst.size() < bytes)  left_dst.resize(bytes);
        if (right_dst.size() < bytes) right_dst.resize(bytes);
        std::memcpy(left_dst.data(),  g_shm_base + snap.left_offset,  bytes);
        std::memcpy(right_dst.data(), g_shm_base + snap.right_offset, bytes);

        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (__atomic_load_n(&g_hdr->seq, __ATOMIC_ACQUIRE) == seq1) break;
    }

    last_video_seq = seq1;
    out_w = snap.width;
    out_h = snap.height;
    out_ts_us = snap.timestamp_us;
    return true;
}

// ============================================================================
// Multi-body tracker backends (ONNX for the service, synthetic for --test-synthetic-bodies)
// ============================================================================
class OnnxBodyBackend final : public mbt::BodyInferenceBackend {
public:
    OnnxBodyBackend(OnnxPoseBackend& landmarks, PoseDetectorOnnx& detector)
        : lm_(landmarks), det_(detector),
          search_([this](const mbt::FrameView& f) {
                      return det_.prepare(f.right, static_cast<int>(f.width), static_cast<int>(f.height), f.hidden());
                  },
                  [this](PersonDetection* out, int max_out, float& ms) {
                      return det_.run_prepared(detector::kDefaultMinScore, out, max_out, ms);
                  }) {}
    bool detector_available() const override { return det_.available(); }
    bool detects_in_background() const override { return search_.available(); }
    bool start_detection(const mbt::FrameView& f) override { return search_.start(f); }
    int poll_detection(const mbt::FrameView& f, PersonDetection* out, int max_out, float& ms) override {
        return search_.poll(f, out, max_out, ms);
    }
    int detect(const mbt::FrameView& f, PersonDetection* out, int max_out, float& ms) override {
        return det_.detect_yuy2(f.right, static_cast<int>(f.width), static_cast<int>(f.height),
                                detector::kDefaultMinScore, out, max_out, ms, f.hidden());
    }
    bool infer_roi(const mbt::FrameView& f, TrackRoiState& roi, const float* seed, LPSCamBodySlot& slot,
                   uint8_t* mask, float& ms) override {
        return lm_.infer_roi(f.right, f.width, f.height, roi, seed, slot, mask, ms, f.hidden());
    }
    const float* mask_probability() const override { return lm_.mask_probability(); }

private:
    OnnxPoseBackend&   lm_;
    PoseDetectorOnnx&  det_;
    BackgroundDetector search_;   // last member: its thread ends before the rest goes
};

/*
 * N synthetic people side by side (person i centred at x = (i + 0.5) / N, x-scale min(1, 2 / N), depth
 * 2.10 + 0.35 i m). The detector returns every visible person; the landmark "model" returns the person nearest
 * the crop centre, so the whole tracker (acquisition, slots, ids, masks, loss) runs without a camera or ORT.
 */
class SyntheticBodyBackend final : public mbt::BodyInferenceBackend {
public:
    explicit SyntheticBodyBackend(uint32_t n) : n_(std::clamp(n, 1u, LPSCAM_MAX_BODIES)) {}
    void set_tick(uint32_t t) { tick_ = t; }
    void set_visible_count(uint32_t n) { visible_ = (std::min)(n, n_); }
    uint32_t count() const { return n_; }

    bool detector_available() const override { return true; }

    int detect(const mbt::FrameView& f, PersonDetection* out, int max_out, float& ms) override {
        ms = 0.5f;
        int k = 0;
        for (uint32_t i = 0; i < visible() && k < max_out; ++i) {
            PersonDetection d{};
            const float cx = centre_x(i), sx = scale_x();
            d.score = 0.90f;
            d.xmin = cx - 0.04f * sx; d.xmax = cx + 0.04f * sx;
            d.ymin = 0.15f;           d.ymax = 0.25f;
            d.kp[0][0] = cx; d.kp[0][1] = 0.56f;   // hip centre
            d.kp[1][0] = cx; d.kp[1][1] = 0.18f;   // full-body scale point
            d.kp[2][0] = cx; d.kp[2][1] = 0.34f;   // shoulder centre
            d.kp[3][0] = cx; d.kp[3][1] = 0.10f;
            detector::detection_roi(d, static_cast<int>(f.width), static_cast<int>(f.height));
            out[k++] = d;
        }
        return k;
    }

    bool infer_roi(const mbt::FrameView& f, TrackRoiState& roi, const float* seed, LPSCamBodySlot& slot,
                   uint8_t* mask, float& ms) override {
        ms = 1.5f;
        const float fw = static_cast<float>(f.width), fh = static_cast<float>(f.height);
        RoiSquare r{ fw * 0.5f, fh * 0.5f, (std::max)(fw, fh) };
        if (seed) {
            r = RoiSquare{ seed[0], seed[1], seed[2] };
            roi.prev_tracked = false;
        } else if (roi.prev_tracked) {
            r = roi_from_bbox(roi.prev_bbox, fw, fh);
        }
        int best = -1;
        float best_d = 1e9f;
        for (uint32_t i = 0; i < visible(); ++i) {
            const float px = centre_x(i) * fw, py = 0.53f * fh;
            const float dx = std::fabs(px - r.cx), dy = std::fabs(py - r.cy);
            if (dx > r.side * 0.5f || dy > r.side * 0.5f) continue;
            if (dx + dy < best_d) { best_d = dx + dy; best = static_cast<int>(i); }
        }
        std::memset(&slot, 0, sizeof(slot));
        if (mask) std::memset(mask, 0, LPSCAM_MASK_BYTES);
        if (best < 0) {
            roi.prev_tracked = false;
            return true;
        }
        fill_person(static_cast<uint32_t>(best), slot, mask);
        if (roi.prev_tracked) {
            for (int k = 0; k < 4; ++k) roi.prev_bbox[k] = roi.prev_bbox[k] * 0.65f + slot.bbox[k] * 0.35f;
        } else {
            for (int k = 0; k < 4; ++k) roi.prev_bbox[k] = slot.bbox[k];
        }
        roi.prev_tracked = true;
        return true;
    }

private:
    uint32_t visible() const { return visible_ < n_ ? visible_ : n_; }
    float centre_x(uint32_t i) const { return (static_cast<float>(i) + 0.5f) / static_cast<float>(n_); }
    float scale_x() const { return (std::min)(1.0f, 2.0f / static_cast<float>(n_)); }

    void fill_person(uint32_t i, LPSCamBodySlot& slot, uint8_t* mask) const {
        const float cx = centre_x(i), sx = scale_x();
        const auto X = [&](float x) { return cx + (x - 0.5f) * sx; };
        slot.tracked        = 1u;
        slot.depth_source   = LPSCAM_DEPTH_MONOCULAR;
        slot.presence_score = 0.96f;
        slot.depth_m        = 2.10f + 0.35f * static_cast<float>(i);
        slot.center_x_m     = (cx - 0.5f) * slot.depth_m * 1.15f;
        slot.center_y_m     = 0.05f;
        slot.bbox[0] = X(0.30f); slot.bbox[1] = 0.14f; slot.bbox[2] = X(0.70f); slot.bbox[3] = 0.92f;

        const float wave = 0.06f * std::sin(static_cast<float>(tick_) * 0.25f + static_cast<float>(i));
        slot.energy_raw  = std::fabs(wave) * 10.0f;
        slot.energy_norm = std::clamp(slot.energy_raw, 0.0f, 1.0f);
        auto set_lm = [&](uint32_t idx, float x, float y, float z) {
            slot.landmarks[idx] = { X(x), y, z, 0.95f, 0.95f };
            slot.world_landmarks[idx] = { (x - 0.5f) * 1.6f * sx, (0.55f - y) * 1.6f, z };
        };
        for (uint32_t k = 0; k <= 10; ++k) set_lm(k, 0.50f, 0.20f, -0.05f);
        set_lm(11, 0.42f, 0.34f, 0.0f);
        set_lm(12, 0.58f, 0.34f, 0.0f);
        set_lm(13, 0.35f, 0.46f + wave * 0.5f, -0.04f);
        set_lm(14, 0.65f, 0.46f - wave * 0.5f, -0.04f);
        set_lm(15, 0.31f, 0.56f + wave, -0.08f);
        set_lm(16, 0.69f, 0.56f - wave, -0.08f);
        for (uint32_t k = 17; k <= 22; k += 2) set_lm(k, 0.30f, 0.58f + wave, -0.09f);
        for (uint32_t k = 18; k <= 22; k += 2) set_lm(k, 0.70f, 0.58f - wave, -0.09f);
        set_lm(23, 0.45f, 0.56f, 0.0f);
        set_lm(24, 0.55f, 0.56f, 0.0f);
        set_lm(25, 0.44f, 0.74f, 0.02f);
        set_lm(26, 0.56f, 0.74f, 0.02f);
        set_lm(27, 0.44f, 0.90f, 0.04f);
        set_lm(28, 0.56f, 0.90f, 0.04f);
        set_lm(29, 0.43f, 0.92f, 0.05f);
        set_lm(30, 0.57f, 0.92f, 0.05f);
        set_lm(31, 0.42f, 0.92f, 0.02f);
        set_lm(32, 0.58f, 0.92f, 0.02f);

        if (!mask) return;
        const float mcx = cx * static_cast<float>(LPSCAM_MASK_WIDTH);
        const float rx = 56.0f * sx;
        for (uint32_t y = 32; y < 224; ++y) {
            const float dy = (static_cast<float>(y) - 128.0f) / 92.0f;
            uint8_t* row = mask + static_cast<size_t>(y) * LPSCAM_MASK_WIDTH;
            for (uint32_t x = 0; x < LPSCAM_MASK_WIDTH; ++x) {
                const float dx = (static_cast<float>(x) - mcx) / rx;
                if (dx * dx + dy * dy <= 1.0f) row[x] = 1u;
            }
        }
    }

    uint32_t n_;
    uint32_t visible_ = LPSCAM_MAX_BODIES;
    uint32_t tick_ = 0;
};

/* --log-body-timing: one line per second with the body loop's cost split. */
class BodyTimingLog {
public:
    void tick(mbt::MultiBodyTracker& tr, double work_ms) {
        if (!g_log_body_timing) return;
        work_ms_ += work_ms;
        const uint64_t now = monotonic_us();
        if (t0_us_ == 0u) { t0_us_ = now; work_ms_ = 0.0; tr.clear_stats(); return; }
        if (now - t0_us_ < 1000000u) return;
        const mbt::TrackerStats& st = tr.stats();
        const double secs = static_cast<double>(now - t0_us_) * 1e-6;
        const double frames = st.frames > 0u ? static_cast<double>(st.frames) : 1.0;
        service_log("[LPSCamBody] timing: %.1f fps bodies=%.2f roi=%.2f ms x%.2f/frame det=%.2f ms x%u "
                    "skalitz=%.2f ms/frame (stereo+filters) mask=%.2f ms/frame work=%.2f ms/frame mode=%s",
                    static_cast<double>(st.frames) / secs,
                    static_cast<double>(st.body_frames) / frames,
                    st.roi_runs ? st.roi_ms / st.roi_runs : 0.0,
                    static_cast<double>(st.roi_runs) / frames,
                    st.det_runs ? st.det_ms / st.det_runs : 0.0,
                    st.det_runs,
                    st.skalitz_ms / frames,
                    st.mask_ms / frames,
                    work_ms_ / frames,
                    tr.fallback_mode() ? "single-body" : "multi-body");
        tr.clear_stats();
        work_ms_ = 0.0;
        t0_us_ = now;
    }

private:
    uint64_t t0_us_ = 0u;
    double   work_ms_ = 0.0;
};

// ----------------------------------------------------------------------------------------------------------------
// Limb energy shaping: OFF by default since 2026-12-31, still available through LPSCAM_ENERGY_*.
// With LPSCAM_ENERGY_SCALE=0.5 a slow limb swing (<= 0.6 m/s chain speed) is scaled x0.5 around its 0.8 s mean
// direction, easing to x1.0 at >= 2.0 m/s (fast_keep 0). That was the default until a match showed what it costs:
// a slow arm swing reached the game at 60-73 % of its size and up to 0.2 s late, an arm raised in 0.4-2 s and held was still
// 17-48 degrees off half a second later, and the slow moves scored worst. Too much energy never costs points there.
// ----------------------------------------------------------------------------------------------------------------
struct EnergyShapingProfile {
    double scale = 1.0;        // slow-swing scale (1.0 = shaping off)
    double fast_keep = 0.4;    // only with scale < 1: 0 = fast limbs untouched; 0.4 = Python FAST_KEEP
    double z_scale = 1.0;      // extra scale of the swing's Z part
    double deadzone_deg = 0.0; // angular step deadzone
    bool   from_env = false;
};
constexpr EnergyShapingProfile kEnergyDefault{ 1.0, 0.0, 1.0, 0.0, false };

// Reads one LPSCAM_ENERGY_* override: true + `out` when set, finite and in [lo, hi]; logs and ignores otherwise.
static bool read_energy_env(const wchar_t* name, double lo, double hi, double& out) {
    wchar_t buf[64] = {};
    const DWORD n = GetEnvironmentVariableW(name, buf, 64);
    if (n == 0) return false;
    if (n >= 64) {
        service_log("[LPSCamBody] energy shaping: ignoring %ls (value too long)", name);
        return false;
    }
    wchar_t* end = nullptr;
    const double v = std::wcstod(buf, &end);
    while (end && (*end == L' ' || *end == L'\t')) ++end;
    if (end == buf || (end && *end != L'\0') || !std::isfinite(v) || v < lo || v > hi) {
        service_log("[LPSCamBody] energy shaping: ignoring %ls='%ls' (expected %g..%g)", name, buf, lo, hi);
        return false;
    }
    out = v;
    return true;
}

// The active profile: kEnergyDefault plus valid env overrides, read once per body-tracking start and logged.
static EnergyShapingProfile load_energy_shaping_profile() {
    EnergyShapingProfile p = kEnergyDefault;
    double v = 0.0;
    if (read_energy_env(L"LPSCAM_ENERGY_SCALE", 0.3, 1.0, v))       { p.scale = v;        p.from_env = true; }
    if (read_energy_env(L"LPSCAM_ENERGY_FAST_KEEP", 0.0, 1.0, v))   { p.fast_keep = v;    p.from_env = true; }
    if (read_energy_env(L"LPSCAM_ENERGY_Z_SCALE", 0.3, 1.0, v))     { p.z_scale = v;      p.from_env = true; }
    if (read_energy_env(L"LPSCAM_ENERGY_DEADZONE_DEG", 0.0, 12.0, v)) { p.deadzone_deg = v; p.from_env = true; }
    service_log("[LPSCamBody] energy shaping: scale=%g fast_keep=%g z=%g deadzone=%gdeg (%s)", p.scale, p.fast_keep,
                p.z_scale, p.deadzone_deg, p.from_env ? "env" : "default");
    return p;
}

// Rate of the published bodies: 30 Hz like a Kinect v2 (common/body_pacer.hpp). LPSCAM_BODY_HZ=0 publishes every pose.
static lpscam::BodyPacer make_body_pacer() {
    wchar_t buf[8] = {};
    const DWORD n = GetEnvironmentVariableW(L"LPSCAM_BODY_HZ", buf, 8);
    const bool every_pose = n == 1u && buf[0] == L'0';
    if (n > 0u && !every_pose) service_log("[LPSCamBody] ignoring LPSCAM_BODY_HZ (only 0 is accepted)");
    service_log("[LPSCamBody] published body rate: %s", every_pose ? "every pose (LPSCAM_BODY_HZ=0)" : "30 Hz");
    return lpscam::BodyPacer(every_pose ? 0.0 : 30.0);
}

static constexpr double kDegToRad = 3.14159265358979323846 / 180.0;

static void apply_energy_shaping(mbt::MultiBodyTracker& tracker, const EnergyShapingProfile& p) {
    tracker.set_energy_shaping(p.scale, p.z_scale, p.deadzone_deg * kDegToRad, p.fast_keep);
}

static void apply_energy_shaping(skalitz::SkalitzPipelineCpp& pipeline, const EnergyShapingProfile& p) {
    pipeline.set_energy_shaping(p.scale, p.z_scale, p.deadzone_deg * kDegToRad, p.fast_keep);
}

// Switches of the stages ported from the Python engine (skalitz_pipeline.hpp). LPSCAM_SKALITZ_OFF / LPSCAM_SKALITZ_ON
// take a comma-separated list of the names below, to compare one stage on and off without a rebuild.
static skalitz::PipelineFeaturesCpp load_skalitz_features() {
    skalitz::PipelineFeaturesCpp on;
    const std::pair<const wchar_t*, bool*> names[] = {
        { L"arm_guards", &on.arm_guards },     { L"cross_trajectory", &on.cross_trajectory },
        { L"body_model", &on.body_model },     { L"height_scale", &on.height_scale },
        { L"depth_gain", &on.depth_gain },     { L"pitch_leveling", &on.pitch_leveling },
        { L"latency_lead", &on.latency_lead }, { L"wrist_flow", &on.wrist_flow },
        { L"stereo_rescue", &on.stereo_rescue }, { L"leg_depth", &on.leg_depth },
        { L"arm_hold_limit", &on.arm_hold_limit },
    };
    auto apply = [&](const wchar_t* var, bool value) {
        wchar_t buf[256] = {};
        const DWORD n = GetEnvironmentVariableW(var, buf, 256);
        if (n == 0) return;
        if (n >= 256) {
            service_log("[LPSCamBody] skalitz stages: ignoring %ls (value too long)", var);
            return;
        }
        std::wstring list(buf, n);
        for (size_t at = 0; at <= list.size();) {
            const size_t end = (std::min)(list.find(L',', at), list.size());
            std::wstring item = list.substr(at, end - at);
            at = end + 1;
            item.erase(0, (std::min)(item.find_first_not_of(L" \t"), item.size()));
            item.erase(item.find_last_not_of(L" \t") + 1);
            if (item.empty()) continue;
            bool known = false;
            for (const auto& [name, flag] : names) {
                if (item == name) { *flag = value; known = true; }
            }
            if (!known) service_log("[LPSCamBody] skalitz stages: unknown name '%ls' in %ls", item.c_str(), var);
        }
    };
    apply(L"LPSCAM_SKALITZ_OFF", false);
    apply(L"LPSCAM_SKALITZ_ON", true);
    std::string text;
    for (const auto& [name, flag] : names) {
        text += text.empty() ? "" : " ";
        for (const wchar_t* c = name; *c; ++c) text += static_cast<char>(*c);
        text += *flag ? "=1" : "=0";
    }
    service_log("[LPSCamBody] skalitz stages: %s", text.c_str());
    return on;
}

static double monotonic_s() { return static_cast<double>(monotonic_us()) * 1e-6; }

// Logs which player places have somebody in them when that changes (at most one line per second). Games tie player 1 to
// the first place, so this line answers "the game stopped scoring me".
class PlacesLog {
public:
    void frame(uint32_t mask, int watching) {
        const uint64_t now = monotonic_us();
        const uint32_t all = mask | (static_cast<uint32_t>(watching) << LPSCAM_MAX_BODIES);
        if (all == logged_ || (last_us_ != 0u && now - last_us_ < 1000000u)) return;
        logged_ = all;
        last_us_ = now;
        std::string who;
        for (uint32_t i = 0; i < LPSCAM_MAX_BODIES; ++i) {
            if (mask & (1u << i)) who += (who.empty() ? "" : ", ") + std::to_string(i + 1u);
        }
        const std::string more = watching > 0 ? " (" + std::to_string(watching) + " more only watching)" : "";
        service_log("[LPSCamBody] players in view: %s%s", who.empty() ? "nobody" : who.c_str(), more.c_str());
    }

private:
    uint32_t logged_ = 0u;
    uint64_t last_us_ = 0u;
};

// Sheds secondary work while a frame costs more than the PC can give (quality_governor.hpp). LPSCAM_QUALITY_GOVERNOR=0
// keeps everything on.
class QualityControl {
public:
    QualityControl() {
        wchar_t buf[8] = {};
        const DWORD n = GetEnvironmentVariableW(L"LPSCAM_QUALITY_GOVERNOR", buf, 8);
        on_ = !(n == 1u && buf[0] == L'0');
        service_log("[LPSCamBody] automatic quality: %s", on_ ? "on" : "off (LPSCAM_QUALITY_GOVERNOR=0)");
    }

    void frame(mbt::MultiBodyTracker& tracker, double work_ms) {
        if (!on_) return;
        const int before = governor_.level();
        if (!governor_.frame(monotonic_s(), work_ms)) return;
        static const char* const what[] = { "everything on", "person search slowed down" };
        tracker.set_quality_level(governor_.level());
        service_log("[LPSCamBody] quality level %d -> %d (%s): %.1f ms per frame, budget %.1f ms", before,
                    governor_.level(), what[governor_.level()], governor_.average_ms(), QualityGovernor::kBudgetMs);
    }

private:
    bool            on_ = true;
    QualityGovernor governor_;
};

// Who plays and as which player (player_gate.hpp). LPSCAM_PLAYER_GATE=0 makes everybody in view a player, in the order
// they were found; the synthetic people do not dance, so there it is off unless LPSCAM_PLAYER_GATE=1.
class Players {
public:
    Players(mbt::MultiBodyTracker& tracker, bool on_by_default) : tracker_(tracker), gate_(wanted(on_by_default)) {
        tracker_.set_places_elsewhere(gate_.on());
        service_log("[LPSCamBody] players: %s", gate_.on() ? "whoever dances" : "everybody in view");
    }

    /// Turns the tracker's output into players: `out.slots`, `out.tracked_mask` and `mask` go by place afterwards.
    void frame(mbt::TrackerOutput& out, uint8_t* mask, double now, double aspect) {
        gate_.frame(out, now, aspect);
        tracker_.set_watchers(gate_.watchers(), gate_.idle_watchers());
        watching_ = std::popcount(gate_.watchers());
        out.tracked_mask = gate_.renumber(out.slots, mask);
        static const char* const what[] = { "joins", "is back", "stood still while others danced: out until they dance",
                                            "never moved: gives the place to who dances" };
        for (const auto& e : gate_.events()) {
            if (now - last_log_s_ < 0.2 && ++skipped_ > 3) continue;   // a flood says nothing
            if (now - last_log_s_ >= 0.2) skipped_ = 0;
            last_log_s_ = now;
            service_log("[LPSCamBody] player %d %s", e.place + 1, what[static_cast<int>(e.what)]);
        }
    }
    int watching() const { return watching_; }
    int place(int slot) const { return gate_.place(slot); }   // of a tracker slot, -1 = watches

private:
    static bool wanted(bool on_by_default) {
        wchar_t buf[8] = {};
        const DWORD n = GetEnvironmentVariableW(L"LPSCAM_PLAYER_GATE", buf, 8);
        return n == 1u && (buf[0] == L'0' || buf[0] == L'1') ? buf[0] == L'1' : on_by_default;
    }

    mbt::MultiBodyTracker& tracker_;
    gate::PlayerGate       gate_;
    int                    watching_ = 0;
    int                    skipped_ = 0;
    double                 last_log_s_ = -1e9;
};

static void run_synthetic_multi_body_loop(const EnergyShapingProfile& shaping, lpscam::BodyPacer& pacer) {
    std::vector<uint8_t> mask_buf(LPSCAM_MASK_BYTES, 0);
    SyntheticBodyBackend be(g_synthetic_bodies);
    // The synthetic path proves the N-body path end to end, so it runs with the phase limit at N unless
    // --test-synthetic-phase-limit=K asks for another one (e.g. 1 person under the shipping limit of 2).
    const int limit = g_synthetic_phase_limit > 0u ? static_cast<int>(g_synthetic_phase_limit)
                                                   : static_cast<int>(be.count());
    auto tracker = std::make_unique<mbt::MultiBodyTracker>(limit);
    apply_energy_shaping(*tracker, shaping);
    tracker->set_features(load_skalitz_features());
    service_log("[LPSCamBody] Synthetic multi-body tracking: %u bodies (limit %d).", be.count(), tracker->phase_limit());
    Players players(*tracker, /*on_by_default=*/false);
    g_body_init_state.store(1);

    std::vector<uint8_t> left_yuy2;
    std::vector<uint8_t> right_yuy2;
    uint64_t last_vseq = 0;
    uint32_t w = 0, h = 0, tick = 0;
    uint64_t ts_us = 0;
    const uint64_t start_us = monotonic_us();
    BodyTimingLog timing;
    QualityControl quality;
    while (!g_body_stop.load() && !g_shutdown.load()) {
        const uint64_t work_t0 = monotonic_us();
        if (!copy_latest_stereo_yuy2_from_shm(last_vseq, left_yuy2, right_yuy2, w, h, ts_us)) {
            wait_for_new_video(last_vseq);
            continue;
        }
        const double elapsed_s = static_cast<double>(monotonic_us() - start_us) * 1e-6;
        const bool dropped = g_synthetic_drop_after_s > 0.0 && elapsed_s >= g_synthetic_drop_after_s;
        be.set_visible_count(dropped ? be.count() - 1u : be.count());
        be.set_tick(++tick);
        mbt::FrameView fv;
        fv.left = left_yuy2.data();
        fv.right = right_yuy2.data();
        fv.width = w;
        fv.height = h;
        fv.timestamp_s = static_cast<double>(ts_us ? ts_us : monotonic_us()) * 1e-6;
        fv.synthetic = true;
        mbt::TrackerOutput out;
        const bool tracked = tracker->process(be, fv, out, mask_buf.data());
        if (tracked) players.frame(out, mask_buf.data(), fv.timestamp_s, static_cast<double>(w) / h);
        if (ts_us == 0u) ts_us = monotonic_us();
        if (tracked && pacer.push(out.slots.data(), ts_us)) {
            publish_bodies_to_shm(out.slots.data(), mask_buf.data(), last_vseq, ts_us, LPSCAM_PROVIDER_SYNTHETIC,
                                  out.inference_ms, true, true, players.watching());
        }
        if (g_synthetic_load_ms > 0.0 && (g_synthetic_load_s <= 0.0 || elapsed_s < g_synthetic_load_s)) {
            Sleep(static_cast<DWORD>(g_synthetic_load_ms));
        }
        const double work_ms = static_cast<double>(monotonic_us() - work_t0) * 1e-3;
        quality.frame(*tracker, work_ms);
        timing.tick(*tracker, work_ms);
    }
    reset_body_shm_idle();
    g_body_init_state.store(0);
}

// LPSCAM_MAX_PLAYERS=1..4: fewer people followed at once than the 4 the service can (a slow PC).
static int max_bodies() {
    wchar_t buf[8] = {};
    const DWORD n = GetEnvironmentVariableW(L"LPSCAM_MAX_PLAYERS", buf, 8);
    if (n == 1u && buf[0] >= L'1' && buf[0] <= L'4') return buf[0] - L'0';
    if (n > 0u) service_log("[LPSCamBody] ignoring LPSCAM_MAX_PLAYERS (1 to 4)");
    return mbt::kPhaseLimit;
}

static bool detector_dml_requested() {
    wchar_t buf[32] = {};
    const DWORD n = GetEnvironmentVariableW(L"LPSCAM_DETECTOR_PROVIDER", buf, 32);
    if (n == 0 || n >= 32) return false;
    std::wstring v(buf, n);
    for (auto& ch : v) {
        if (ch >= L'A' && ch <= L'Z') ch = static_cast<wchar_t>(ch - L'A' + L'a');
    }
    return v == L"directml" || v == L"dml";
}

static void run_body_tracking_loop() {
    std::vector<uint8_t> mask_buf(LPSCAM_MASK_BYTES, 0);
    const EnergyShapingProfile shaping = load_energy_shaping_profile();
    lpscam::BodyPacer pacer = make_body_pacer();

    if (g_synthetic_mode && !g_force_real_onnx && g_synthetic_bodies > 0u) {
        run_synthetic_multi_body_loop(shaping, pacer);
        return;
    }
    if (g_synthetic_mode && !g_force_real_onnx) {
        // Legacy single-body synthetic loop (the only path that still runs a pipeline outside the tracker).
        auto skalitz_engine = std::make_unique<skalitz::SkalitzPipelineCpp>();
        apply_energy_shaping(*skalitz_engine, shaping);
        g_body_init_state.store(1);
        uint32_t tick = 0;
        uint64_t last_vseq = 0;
        while (!g_body_stop.load() && !g_shutdown.load()) {
            uint64_t cur_vseq = g_hdr ? __atomic_load_n(&g_hdr->seq, __ATOMIC_ACQUIRE) : 0u;
            if (cur_vseq > 0u && (cur_vseq & 1u) == 0u && cur_vseq != last_vseq) {
                last_vseq = cur_vseq;
                LPSCamBodySlot slot{};
                fill_synthetic_body(++tick, slot, mask_buf.data());
                uint64_t ts_us = g_hdr->timestamp_us;
                const double ts_s = static_cast<double>(ts_us) * 1e-6;
                skalitz_engine->process(nullptr, nullptr, 640u, 400u, ts_s, slot, mask_buf.data(), true);
                LPSCamBodySlot slots[LPSCAM_MAX_BODIES]{};
                slots[0] = slot;
                if (pacer.push(slots, ts_us)) {
                    publish_bodies_to_shm(slots, mask_buf.data(), cur_vseq, ts_us, LPSCAM_PROVIDER_SYNTHETIC, 1.5f, true, true);
                }
            } else {
                wait_for_new_video(last_vseq);
            }
        }
        reset_body_shm_idle();
        g_body_init_state.store(0);
        return;
    }

    // Real ONNX Runtime + Skalitz C++20 Engine (RAII unloads session & DLL cleanly on thread exit)
    OnnxPoseBackend backend;
    if (!backend.initialize()) {
        g_body_init_state.store(-1);
        reset_body_shm_idle();
        return;
    }
    // Person detector on the same ORT DLL / env. Missing model -> single-body service exactly as before.
    // CPU EP by default (~12 ms, gated to a few runs per second): a second DirectML session next to the landmark
    // one hung during creation in an interactive session, so DirectML is opt-in (LPSCAM_DETECTOR_PROVIDER=directml).
    PoseDetectorOnnx detector;   // declared after `backend`: destroyed first (it borrows the OrtEnv)
    detector.initialize(backend.ort_api(), backend.ort_env(),
                        backend.provider_id() == LPSCAM_PROVIDER_DIRECTML && detector_dml_requested());
    OnnxBodyBackend be(backend, detector);
    auto tracker = std::make_unique<mbt::MultiBodyTracker>(max_bodies());
    apply_energy_shaping(*tracker, shaping);
    tracker->set_features(load_skalitz_features());
    const bool several = detector.available() && tracker->phase_limit() > 1;
    service_log("[LPSCamBody] Body tracking: %s (up to %d).",
                several ? "multi-body" : detector.available() ? "single-body" : "single-body, no person detector",
                several ? tracker->phase_limit() : 1);
    Players players(*tracker, /*on_by_default=*/true);
    g_body_init_state.store(1);

    std::vector<uint8_t> left_yuy2;
    std::vector<uint8_t> right_yuy2;
    uint64_t last_vseq = 0;
    uint32_t w = 0, h = 0;
    uint64_t ts_us = 0;
    BodyTimingLog timing;
    QualityControl quality;
    PlacesLog places;

    while (!g_body_stop.load() && !g_shutdown.load()) {
        const uint64_t work_t0 = monotonic_us();
        if (!copy_latest_stereo_yuy2_from_shm(last_vseq, left_yuy2, right_yuy2, w, h, ts_us)) {
            wait_for_new_video(last_vseq);
            continue;
        }
        mbt::FrameView fv;
        fv.left = left_yuy2.data();
        fv.right = right_yuy2.data();
        fv.width = w;
        fv.height = h;
        fv.timestamp_s = static_cast<double>(ts_us ? ts_us : monotonic_us()) * 1e-6;
        fv.now_s = monotonic_s;
        fv.synthetic = g_synthetic_mode;
        mbt::TrackerOutput out;
        const bool tracked = tracker->process(be, fv, out, mask_buf.data());
        if (tracked) players.frame(out, mask_buf.data(), fv.timestamp_s, static_cast<double>(w) / h);
        if (ts_us == 0u) ts_us = monotonic_us();
        if (tracked && pacer.push(out.slots.data(), ts_us)) {
            publish_bodies_to_shm(out.slots.data(), mask_buf.data(), last_vseq, ts_us, backend.provider_id(),
                                  out.inference_ms, false, true, players.watching());
        }
        const double work_ms = static_cast<double>(monotonic_us() - work_t0) * 1e-3;
        quality.frame(*tracker, work_ms);
        places.frame(out.tracked_mask, players.watching());
        timing.tick(*tracker, work_ms);
    }

    reset_body_shm_idle();
    g_body_init_state.store(0);
}

// Both require g_body_life_mtx held (and g_state_mtx NOT held).
static void stop_body_life_locked() {
    g_body_stop.store(true);
    if (g_body_thread.joinable()) {
        g_body_thread.join();
    }
}

static void start_body_life_locked() {
    // A previous worker may still be running (e.g. after an async init-timeout stop):
    // stop and join it before clearing the stop flag for the new one.
    stop_body_life_locked();
    g_body_stop.store(false);
    g_body_init_state.store(0);
    g_body_thread = std::thread([] {
        raise_body_thread();
        run_body_tracking_loop();
    });
}

// ============================================================================
// Real OV580 WinUSB 8-URB Asynchronous Isochronous Capture Worker
// ============================================================================
struct Ov580Session {
    HANDLE      h_file = INVALID_HANDLE_VALUE;
    PVOID       h_vc   = nullptr;
    PVOID       h_vs   = nullptr;
    uint8_t     ct_id  = 1;
    uint8_t     pu_id  = 3;
    uint32_t    max_bytes_per_interval = ISO_MAX_PAYLOAD_SIZE;
    IspGeometry geom   = ISP_GEOMETRIES[0];

    bool set_led(bool on) {
        auto& api = WinUsbApi::instance();
        if (!h_vc || !api.ControlTransfer) return false;
        uint8_t payload[12] = {};
        payload[0]  = OV580_WRITE_MODE;
        payload[8]  = static_cast<uint8_t>(OV580_LED_REG & 0xFFu);
        payload[9]  = static_cast<uint8_t>((OV580_LED_REG >> 8) & 0xFFu);
        payload[10] = on ? 0x01u : 0x00u;
        payload[11] = OV580_SUBADDR;
        WinUsbSetupPacket pkt{ 0x40u, OV580_REQ_SET_REGISTER, 0u, 0u, 12u };
        ULONG xfer = 0;
        return api.ControlTransfer(h_vc, pkt, payload, 12u, &xfer, nullptr) != FALSE;
    }

    /// Unsticks the control pipe after a request the camera refused (frame_streamer.py _recover_control_pipe).
    void recover_control_pipe() {
        auto& api = WinUsbApi::instance();
        if (api.ResetPipe) api.ResetPipe(h_vc, 0x00u);
        uint8_t got[26] = {};
        ULONG xfer = 0;
        WinUsbSetupPacket get_probe{ 0xA1u, UVC_GET_CUR, VS_PROBE_CONTROL, 1u, 26u };
        api.ControlTransfer(h_vs, get_probe, got, 26u, &xfer, nullptr);
    }

    void set_uvc_ctrl(uint8_t entity_id, uint8_t selector, const uint8_t* data, uint16_t len) {
        auto& api = WinUsbApi::instance();
        if (!h_vc || !api.ControlTransfer) return;
        std::vector<uint8_t> buf(data, data + len);
        WinUsbSetupPacket pkt{
            0x21u,
            UVC_SET_CUR,
            static_cast<uint16_t>(selector << 8),
            static_cast<uint16_t>(entity_id << 8),
            len
        };
        ULONG xfer = 0;
        if (api.ControlTransfer(h_vc, pkt, buf.data(), len, &xfer, nullptr)) return;
        recover_control_pipe();   // one refused request would leave the picture dark for the whole session
        api.ControlTransfer(h_vc, pkt, buf.data(), len, &xfer, nullptr);
    }

    void apply_isp_defaults() {
        uint8_t ae = AE_MODE_AUTO;
        uint8_t prio = AE_PRIORITY_CONSTANT_FPS;
        uint8_t plf = 2u; // 60 Hz
        uint8_t wb = 1u;
        set_uvc_ctrl(ct_id, CT_AE_MODE_CONTROL, &ae, 1u);
        set_uvc_ctrl(ct_id, CT_AE_PRIORITY_CONTROL, &prio, 1u);
        set_uvc_ctrl(pu_id, PU_POWER_LINE_FREQUENCY_CONTROL, &plf, 1u);
        set_uvc_ctrl(pu_id, PU_WHITE_BALANCE_TEMP_AUTO_CONTROL, &wb, 1u);
    }

    bool bring_up_isp(const IspGeometry& g) {
        auto& api = WinUsbApi::instance();
        if (!h_vs || !api.ControlTransfer) return false;

        uint8_t probe[26] = {};
        write_u16_le(probe + 0, 0x0001u);
        probe[2] = 1u;
        probe[3] = g.frame_index;
        write_u32_le(probe + 4, g.interval_100ns);
        write_u32_le(probe + 18, g.frame_bytes());
        write_u32_le(probe + 22, ISO_MAX_PAYLOAD_SIZE);

        WinUsbSetupPacket set_probe{ 0x21u, UVC_SET_CUR, VS_PROBE_CONTROL, 1u, 26u };
        ULONG xfer = 0;
        if (!api.ControlTransfer(h_vs, set_probe, probe, 26u, &xfer, nullptr)) {
            if (api.ResetPipe) api.ResetPipe(h_vc, 0x00u);
            if (!api.ControlTransfer(h_vs, set_probe, probe, 26u, &xfer, nullptr)) {
                return false;
            }
        }

        uint8_t got[26] = {};
        WinUsbSetupPacket get_probe{ 0xA1u, UVC_GET_CUR, VS_PROBE_CONTROL, 1u, 26u };
        BOOL ok_get = api.ControlTransfer(h_vs, get_probe, got, 26u, &xfer, nullptr);
        uint8_t* commit_buf = (ok_get && xfer == 26u) ? got : probe;

        WinUsbSetupPacket set_commit{ 0x21u, UVC_SET_CUR, VS_COMMIT_CONTROL, 1u, 26u };
        if (!api.ControlTransfer(h_vs, set_commit, commit_buf, 26u, &xfer, nullptr)) {
            recover_control_pipe();
            if (!api.ControlTransfer(h_vs, set_commit, commit_buf, 26u, &xfer, nullptr)) return false;
        }
        apply_isp_defaults();
        geom = g;
        return true;
    }

    /// What stopped open(), for the log ("" after a success).
    const char* failed_step = "";
    DWORD       failed_error = 0;
    bool fail(const char* step) {
        failed_error = GetLastError();
        failed_step = step;
        close();
        return false;
    }

    bool open(uint32_t w, uint32_t h, uint32_t fps) {
        auto& api = WinUsbApi::instance();
        if (!api.available || !api.GetAssociatedInterface || !api.SetCurrentAlternateSetting ||
            !api.RegisterIsochBuffer || !api.ReadIsochPipeAsap || !api.GetOverlappedResult) {
            return fail("winusb.dll");
        }

        auto stream_devs = find_ps4_winusb_paths(false, true);
        if (stream_devs.empty()) {
            g_capture_phase.store(CAPTURE_PHASE_UPLOADING);
            const bool uploaded = upload_firmware_to_bootloader_once(5500u);
            g_capture_phase.store(CAPTURE_PHASE_OPENING);
            if (!uploaded) return fail("no camera, or its firmware could not be loaded");
            stream_devs = find_ps4_winusb_paths(false, true);
            if (stream_devs.empty()) return fail("camera did not come back after the firmware");
        }

        h_file = CreateFileW(
            stream_devs[0].path.c_str(),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            nullptr,
            OPEN_EXISTING,
            FILE_FLAG_OVERLAPPED,
            nullptr
        );
        if (h_file == INVALID_HANDLE_VALUE) return fail("CreateFile (camera in use by another program?)");
        if (!api.Initialize(h_file, &h_vc)) return fail("WinUsb_Initialize (camera in use by another program?)");
        if (!api.GetAssociatedInterface(h_vc, 0u, &h_vs)) return fail("video interface");

        ULONG ctrl_timeout = 2000u;
        if (api.SetPipePolicy) {
            api.SetPipePolicy(h_vc, 0x00u, PIPE_TRANSFER_TIMEOUT_POLICY, sizeof(ctrl_timeout), &ctrl_timeout);
            api.SetPipePolicy(h_vs, 0x00u, PIPE_TRANSFER_TIMEOUT_POLICY, sizeof(ctrl_timeout), &ctrl_timeout);
        }

        if (!api.SetCurrentAlternateSetting(h_vs, 1u)) return fail("USB bandwidth (alternate setting 1)");

        if (api.QueryPipeEx) {
            for (UCHAR p = 0; p < 8; ++p) {
                WinUsbPipeInfoEx pi{};
                if (!api.QueryPipeEx(h_vs, 1u, p, &pi)) break;
                if (pi.PipeId == ISO_ENDPOINT_IN && pi.MaximumBytesPerInterval > 0) {
                    max_bytes_per_interval = pi.MaximumBytesPerInterval;
                    break;
                }
            }
        }

        IspGeometry g = find_isp_geometry(w, h, fps);
        if (!bring_up_isp(g)) {
            service_log("[LPSCamService] Camera refused %ux%u @ %u fps; trying 640x400 @ 60.", g.eye_w, g.eye_h, g.fps);
            if (!bring_up_isp(find_isp_geometry(640, 400, 60))) return fail("video mode");
        }
        set_led(g_led_desired.load());
        failed_step = "";
        return true;
    }

    void close() {
        auto& api = WinUsbApi::instance();
        if (h_vs) {
            if (api.AbortPipe) api.AbortPipe(h_vs, ISO_ENDPOINT_IN);
            if (api.SetCurrentAlternateSetting) api.SetCurrentAlternateSetting(h_vs, 0u);
        }
        if (h_vc) {
            set_led(false);
        }
        if (h_vs) { api.Free(h_vs); h_vs = nullptr; }
        if (h_vc) { api.Free(h_vc); h_vc = nullptr; }
        if (h_file != INVALID_HANDLE_VALUE) { CloseHandle(h_file); h_file = INVALID_HANDLE_VALUE; }
    }
};

/// `timestamp_us` is the frame time on the camera clock (SensorClock), not the time of this copy.
static void publish_ov580_frame_to_shm(const uint8_t* raw_buf, const IspGeometry& g, uint32_t pts, uint64_t timestamp_us) {
    const uint32_t row_bytes  = g.row_bytes();
    const uint32_t band_bytes = g.band_bytes();
    const uint32_t l_off      = g.left_off();
    const uint32_t r_off      = g.right_off();

    uint8_t* left_dst  = g_shm_base + LPSCAM_VIDEO_LEFT_OFFSET;
    uint8_t* right_dst = g_shm_base + LPSCAM_VIDEO_RIGHT_OFFSET;

    uint32_t clients = 0;
    {
        std::lock_guard<std::mutex> lk(g_state_mtx);
        clients = video_clients_locked();
    }

    ResetEvent(g_ev_video_ready);
    uint64_t next_seq = g_hdr->seq + 1u;
    if ((next_seq & 1u) == 0u) ++next_seq;
    InterlockedExchange64(reinterpret_cast<volatile LONG64*>(&g_hdr->seq), static_cast<LONG64>(next_seq));
    MemoryBarrier();

    for (uint32_t y = 0; y < g.eye_h; ++y) {
        const uint8_t* row = raw_buf + static_cast<size_t>(y) * row_bytes;
        std::memcpy(left_dst  + static_cast<size_t>(y) * band_bytes, row + l_off, band_bytes);
        std::memcpy(right_dst + static_cast<size_t>(y) * band_bytes, row + r_off, band_bytes);
    }

    g_hdr->width          = g.eye_w;
    g_hdr->height         = g.eye_h;
    g_hdr->fps            = g.fps;
    g_hdr->uvc_pts        = pts;
    g_hdr->timestamp_us   = timestamp_us;
    g_hdr->device_state   = LPSCAM_STATE_STREAMING;
    g_hdr->active_clients = clients;
    g_hdr->flags          = g_led_desired.load() ? LPSCAM_VIDEO_FLAG_LED_ON : 0u;

    MemoryBarrier();
    InterlockedExchange64(reinterpret_cast<volatile LONG64*>(&g_hdr->seq), static_cast<LONG64>(next_seq + 1u));
    SetEvent(g_ev_video_ready);
    signal_frame_ticks(g_ev_video_tick, next_seq + 1u);
}

static void run_real_ov580_capture_loop() {
    auto& api = WinUsbApi::instance();
    constexpr ULONGLONG kNoFrameMs = 3000u;   // a stream without a single whole frame for this long is reopened
    std::string last_failure;                 // logged once, not on every retry
    uint32_t empty_sessions = 0;              // sessions in a row that delivered nothing

    while (!g_capture_stop.load() && !g_shutdown.load()) {
        uint32_t req_w, req_h, req_fps;
        {
            std::lock_guard<std::mutex> lk(g_state_mtx);
            req_w = g_req_w;
            req_h = g_req_h;
            req_fps = g_req_fps;
            g_mode_dirty.store(false);
        }
        g_led_dirty.store(false);

        Ov580Session sess;
        g_capture_phase.store(CAPTURE_PHASE_OPENING);
        if (!sess.open(req_w, req_h, req_fps)) {
            g_capture_active.store(false);
            g_capture_phase.store(CAPTURE_PHASE_FAILED);
            uint32_t st = probe_current_device_state();
            g_device_state.store(st);
            uint32_t clients = 0;
            {
                std::lock_guard<std::mutex> lk(g_state_mtx);
                clients = video_clients_locked();
            }
            publish_metadata_only(st, clients, false);
            const std::string failure = std::string(sess.failed_step) + ", error " + std::to_string(sess.failed_error);
            if (failure != last_failure) {
                service_log("[LPSCamService] Camera not opened: %s (device state %u). Retrying.", failure.c_str(), st);
                last_failure = failure;
            }
            for (int i = 0; i < 10 && !g_capture_stop.load() && !g_shutdown.load(); ++i) Sleep(50);
            continue;
        }
        last_failure.clear();
        // A camera that keeps delivering nothing says so once, not at every retry
        if (empty_sessions == 0u) {
            service_log("[LPSCamService] Camera streaming %ux%u @ %u fps.", sess.geom.eye_w, sess.geom.eye_h, sess.geom.fps);
        }

        g_capture_active.store(true);
        g_capture_phase.store(CAPTURE_PHASE_STREAMING);
        g_device_state.store(LPSCAM_STATE_STREAMING);

        const uint32_t xfer_bytes = sess.max_bytes_per_interval * ISO_PACKETS_PER_TRANSFER;
        std::vector<std::vector<uint8_t>> urb_bufs(ISO_NUM_TRANSFERS, std::vector<uint8_t>(xfer_bytes, 0));
        std::vector<PVOID> isoch_handles(ISO_NUM_TRANSFERS, nullptr);
        std::vector<std::vector<UsbdIsoPacketDescriptor>> pkt_descs(
            ISO_NUM_TRANSFERS, std::vector<UsbdIsoPacketDescriptor>(ISO_PACKETS_PER_TRANSFER)
        );
        std::vector<OVERLAPPED> ovls(ISO_NUM_TRANSFERS);
        std::vector<HANDLE> evs(ISO_NUM_TRANSFERS, nullptr);
        bool reg_ok = true;

        for (uint32_t i = 0; i < ISO_NUM_TRANSFERS; ++i) {
            std::memset(&ovls[i], 0, sizeof(OVERLAPPED));
            evs[i] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            ovls[i].hEvent = evs[i];
            if (!evs[i] || !api.RegisterIsochBuffer(
                    sess.h_vs, ISO_ENDPOINT_IN, urb_bufs[i].data(), xfer_bytes, &isoch_handles[i])) {
                reg_ok = false;
                break;
            }
        }

        if (reg_ok) {
            for (uint32_t i = 0; i < ISO_NUM_TRANSFERS; ++i) {
                ResetEvent(evs[i]);
                BOOL ok_sub = api.ReadIsochPipeAsap(
                    isoch_handles[i], 0u, xfer_bytes, (i > 0u) ? TRUE : FALSE,
                    ISO_PACKETS_PER_TRANSFER, pkt_descs[i].data(), &ovls[i]
                );
                if (!ok_sub && GetLastError() != ERROR_IO_PENDING) {
                    reg_ok = false;
                    break;
                }
            }
        }

        constexpr int32_t kPtsSameFrame = 150000;   // 1 ms of the 150 MHz camera counter; frames are 4 ms apart or more
        const uint32_t frame_cap = sess.geom.frame_bytes();
        std::vector<uint8_t> frame_buf(frame_cap + 65536u, 0);
        size_t frame_pos = 0;
        bool frame_done = false;    // the frame in progress was published
        int last_fid = -1;
        uint32_t cur_pts = 0;
        SensorClock sensor_clock;   // per session: the camera counter restarts with the stream
        uint32_t cur_urb = 0;
        uint32_t consecutive_err = 0;
        uint64_t frames = 0, dropped = 0;
        ULONGLONG last_frame_ms = GetTickCount64();
        const char* ended = "client request";
        if (!reg_ok) ended = "USB transfers refused";
        // Set after a failed URB or a wait timeout: the isoch stream is no longer contiguous,
        // so the next resubmit must use ContinueStream=FALSE (WinUSB rejects TRUE then).
        bool resync = false;

        while (reg_ok && !g_capture_stop.load() && !g_shutdown.load() && !g_mode_dirty.load()) {
            if (g_led_dirty.exchange(false)) {
                sess.set_led(g_led_desired.load());
            }

            if (GetTickCount64() - last_frame_ms > kNoFrameMs) {
                ended = "no whole frame for 3 s";
                break;
            }
            DWORD w_res = WaitForSingleObject(evs[cur_urb], 400);
            if (w_res == WAIT_TIMEOUT) {
                // Stream gap: drop the frame in progress so pre- and post-gap payload never merge
                // into one torn frame. Publishing resumes at the next clean FID boundary.
                resync = true;
                frame_pos = 0;
                frame_done = false;
                last_fid = -1;
                if (++consecutive_err >= 5u) { ended = "no USB data for 2 s"; break; }
                continue;
            }
            if (w_res != WAIT_OBJECT_0) { ended = "wait failed"; break; }

            DWORD bytes_ret = 0;
            if (!api.GetOverlappedResult(sess.h_vs, &ovls[cur_urb], &bytes_ret, FALSE)) {
                const DWORD urb_err = GetLastError();
                // Device truly gone: reopen. Anything else (e.g. a transient xHCI
                // ERROR_GEN_FAILURE under bus load) resyncs the stream, as frame_streamer.py does,
                // and only a full ring of consecutive failures forces a reopen.
                if (urb_err == ERROR_DEVICE_NOT_CONNECTED || urb_err == ERROR_BAD_COMMAND) { ended = "camera unplugged"; break; }
                // The dropped URB may have carried the FID toggle or part of the frame: discard the
                // frame in progress and only publish again after the next clean FID boundary.
                resync = true;
                frame_pos = 0;
                frame_done = false;
                last_fid = -1;
                if (++consecutive_err >= ISO_NUM_TRANSFERS) { ended = "USB errors"; break; }
            } else {
                consecutive_err = 0;
                const uint8_t* base = urb_bufs[cur_urb].data();
                const auto& descs = pkt_descs[cur_urb];
                for (uint32_t p = 0; p < ISO_PACKETS_PER_TRANSFER; ++p) {
                    const ULONG plen = descs[p].Length;
                    if (plen <= 4u || descs[p].Status != 0u) continue;
                    const ULONG poff = descs[p].Offset;
                    if (poff + plen > xfer_bytes) continue;

                    const uint8_t* pkt = base + poff;
                    bool hdr12 = (pkt[0] == 0x0Cu) && (plen >= 12u) && ((pkt[1] & 0x0Cu) == 0x0Cu);
                    size_t hdr_len = hdr12 ? 12u : 4u;
                    if (hdr12) {
                        int fid = pkt[1] & 0x01;
                        uint32_t pts = read_u32_le(pkt + 2);
                        // The camera counter is the same in every packet of a frame. Another one under the same frame
                        // id means that a stretch with two id changes was lost: what comes is another frame.
                        const int32_t pts_step = static_cast<int32_t>(pts - cur_pts);
                        if (last_fid != -1 && (fid != last_fid || pts_step > kPtsSameFrame || pts_step < -kPtsSameFrame)) {
                            if (!frame_done) ++dropped;
                            frame_pos = 0;
                            frame_done = false;
                        }
                        last_fid = fid;
                        cur_pts = pts;
                    }
                    size_t payload_len = plen - hdr_len;
                    if (payload_len > 0 && frame_pos + payload_len <= frame_buf.size()) {
                        std::memcpy(frame_buf.data() + frame_pos, pkt + hdr_len, payload_len);
                        frame_pos += payload_len;
                    }
                    // Published with its last byte, not when the next frame starts (up to 4 ms later). Whole frames
                    // only, like frame_streamer.py: a lost packet shifts every row after it, and the 8 spare rows are
                    // more than one packet, so a shorter frame may be a torn one.
                    if (!frame_done && frame_pos >= frame_cap && last_fid != -1) {
                        frame_done = true;
                        ++frames;
                        last_frame_ms = GetTickCount64();
                        publish_ov580_frame_to_shm(frame_buf.data(), sess.geom, cur_pts,
                                                   sensor_clock.stamp(cur_pts, monotonic_us()));
                    }
                }
            }

            ResetEvent(evs[cur_urb]);
            BOOL ok_resub = api.ReadIsochPipeAsap(
                isoch_handles[cur_urb], 0u, xfer_bytes, resync ? FALSE : TRUE,
                ISO_PACKETS_PER_TRANSFER, pkt_descs[cur_urb].data(), &ovls[cur_urb]
            );
            if (!ok_resub && GetLastError() != ERROR_IO_PENDING) {
                if (resync) { ended = "USB transfers refused"; break; }
                // ContinueStream=TRUE refused (stream gap): retry once as a fresh ASAP start
                ResetEvent(evs[cur_urb]);
                ok_resub = api.ReadIsochPipeAsap(
                    isoch_handles[cur_urb], 0u, xfer_bytes, FALSE,
                    ISO_PACKETS_PER_TRANSFER, pkt_descs[cur_urb].data(), &ovls[cur_urb]
                );
                if (!ok_resub && GetLastError() != ERROR_IO_PENDING) { ended = "USB transfers refused"; break; }
            }
            resync = false;
            cur_urb = (cur_urb + 1u) % ISO_NUM_TRANSFERS;
        }

        if (api.AbortPipe) api.AbortPipe(sess.h_vs, ISO_ENDPOINT_IN);
        for (uint32_t i = 0; i < ISO_NUM_TRANSFERS; ++i) {
            if (evs[i]) WaitForSingleObject(evs[i], 200);
            if (isoch_handles[i] && api.UnregisterIsochBuffer) {
                api.UnregisterIsochBuffer(isoch_handles[i]);
            }
            if (evs[i]) CloseHandle(evs[i]);
        }
        sess.close();
        g_capture_active.store(false);
        const bool wanted = !g_capture_stop.load() && !g_shutdown.load();
        // Empty sessions are retried ever more slowly, up to 5 s
        if (frames > 0u || empty_sessions == 0u) service_log("[LPSCamService] Camera session ended (%s): %llu frames, %llu incomplete%s.", ended,
                    static_cast<unsigned long long>(frames), static_cast<unsigned long long>(dropped),
                    wanted ? "; reopening" : "");
        empty_sessions = frames > 0u ? 0u : empty_sessions + 1u;
        const uint32_t wait_ms = empty_sessions == 0u ? 0u : (std::min)(5000u, 250u << (std::min)(empty_sessions, 5u));
        for (uint32_t t = 0; t < wait_ms && !g_capture_stop.load() && !g_shutdown.load() && !g_mode_dirty.load(); t += 50u) Sleep(50);
    }

    clear_video_picture();
    g_capture_phase.store(CAPTURE_PHASE_IDLE);
    uint32_t st = probe_current_device_state();
    g_device_state.store(st);
    publish_metadata_only(st, 0, false);
}

// Both require g_capture_life_mtx held (and g_state_mtx NOT held).
static void stop_capture_life_locked() {
    g_capture_stop.store(true);
    if (g_capture_thread.joinable()) {
        g_capture_thread.join();
    }
    set_service_in_use(false);
}

static void start_capture_life_locked() {
    stop_capture_life_locked(); // never clear the stop flag while an old worker may still run
    g_capture_stop.store(false);
    g_capture_phase.store(CAPTURE_PHASE_OPENING);
    set_service_in_use(true);
    g_capture_thread = std::thread([]() {
        raise_capture_thread();
        if (g_synthetic_mode) {
            run_synthetic_capture_loop();
        } else {
            run_real_ov580_capture_loop();
        }
    });
}

// Clients that were connected when the service was told to stop (under g_state_mtx). Their threads wake on the stop event
// and release their holds before main gets to look, so each of them counts itself here.
static uint32_t g_video_clients_at_stop = 0;
static uint32_t g_body_clients_at_stop = 0;
static bool stop_requested() {
    return g_shutdown.load() || (g_stop_event && WaitForSingleObject(g_stop_event, 0) == WAIT_OBJECT_0);
}

// Drops one video / body reference and stops the worker when it was the last one.
static void release_video_client() {
    std::lock_guard<std::mutex> life(g_capture_life_mtx);
    bool should_stop = false;
    {
        std::lock_guard<std::mutex> lk(g_state_mtx);
        if (g_active_clients > 0u) --g_active_clients;
        if (stop_requested()) ++g_video_clients_at_stop;
        if (g_hdr) g_hdr->active_clients = video_clients_locked();
        should_stop = (video_clients_locked() == 0u);
    }
    if (should_stop) stop_capture_life_locked();
}

static void release_body_client() {
    std::lock_guard<std::mutex> life(g_body_life_mtx);
    bool should_stop = false;
    {
        std::lock_guard<std::mutex> lk(g_state_mtx);
        if (g_body_clients > 0u) --g_body_clients;
        if (stop_requested()) ++g_body_clients_at_stop;
        if (g_body_hdr) g_body_hdr->active_body_clients = body_clients_locked();
        should_stop = (body_clients_locked() == 0u);
    }
    if (should_stop) stop_body_life_locked();
}

// ============================================================================
// Restart Recovery: readers left by a previous service instance ("orphans")
// ============================================================================
/*
 * The client DLL (PSCamera10.dll, and the older LPSCam.dll API v2) opens the pipe and the sections once
 * in LPSCam_Open and never reconnects. When the service crashes or is restarted, such a handle keeps its mapped views
 * (its mapping handle keeps the section alive) but its pipe is broken, so it can never send
 * HELLO / ENABLE_BODY again. The new instance reopens the same section names (see
 * init_shared_memory) and, when the old header says clients were attached and other handles to
 * the section still exist, keeps capture (and body tracking, if it was on) running for them.
 * Orphans are counted as (section handle count - 1 own handle - pipe video clients). The count
 * only ever shrinks, and only after it read lower for kOrphanShrinkMs: a client inside
 * LPSCam_Open (counted, not mapped yet) or LPSCam_Close (unmapped, not yet released) reads low
 * for a moment and must not end the hold.
 * The body hold is released on its own, before the video count reaches 0, once the body section
 * has no handle left beyond the service's and the pipe body clients' (same debounce). The DLL
 * maps LPB1 in LPSCam_EnableBodyTracking(1) / the first body read and keeps it until LPSCam_Close,
 * so the estimate can only read high (a client that turned body tracking off still maps it),
 * which keeps the hold longer, never shorter.
 */
constexpr DWORD     kOrphanPollMs   = 250u;
constexpr ULONGLONG kOrphanShrinkMs = 1500u;

struct PublicObjectBasicInformation { // PUBLIC_OBJECT_BASIC_INFORMATION (winternl.h)
    ULONG       Attributes;
    ACCESS_MASK GrantedAccess;
    ULONG       HandleCount;
    ULONG       PointerCount;
    ULONG       Reserved[10];
};
using FnNtQueryObject = LONG(NTAPI*)(HANDLE, int, PVOID, ULONG, PULONG);

// Open handles to the kernel object behind h (all processes), or -1 if it cannot be queried.
static long section_handle_count(HANDLE h) {
    static FnNtQueryObject fn = []() -> FnNtQueryObject {
        HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
        return ntdll ? reinterpret_cast<FnNtQueryObject>(GetProcAddress(ntdll, "NtQueryObject")) : nullptr;
    }();
    if (!fn || !h) return -1;
    PublicObjectBasicInformation info{};
    ULONG ret = 0;
    if (fn(h, 0 /* ObjectBasicInformation */, &info, sizeof(info), &ret) < 0) return -1;
    return static_cast<long>(info.HandleCount);
}

// Body-section readers not explained by a live pipe body client (1 if it cannot be queried: keep the hold).
static uint32_t estimate_orphan_body_readers() {
    const long hc = section_handle_count(g_h_body_map);
    if (hc < 0) return 1u;   // unknown: keep the hold
    uint32_t body_clients = 0;
    {
        std::lock_guard<std::mutex> lk(g_state_mtx);
        body_clients = g_body_clients;
    }
    const long orphans = hc - 1L - static_cast<long>(body_clients);
    return orphans > 0L ? static_cast<uint32_t>(orphans) : 0u;
}

static uint32_t estimate_orphan_video_readers() {
    const long hc = section_handle_count(g_h_map);
    if (hc < 0) return 0u;
    uint32_t pipe_clients = 0;
    {
        std::lock_guard<std::mutex> lk(g_state_mtx);
        pipe_clients = g_active_clients;
    }
    const long orphans = hc - 1L - static_cast<long>(pipe_clients);
    return orphans > 0L ? static_cast<uint32_t>(orphans) : 0u;
}

static void release_orphan_body_hold();

// Applies a smaller orphan count; at 0 the capture / body holds are released like a last client.
static void shrink_orphans(uint32_t n) {
    bool video_idle = false;
    {
        std::lock_guard<std::mutex> life(g_capture_life_mtx);
        {
            std::lock_guard<std::mutex> lk(g_state_mtx);
            g_orphan_video = n;
            if (g_hdr) g_hdr->active_clients = video_clients_locked();
            video_idle = (video_clients_locked() == 0u);
        }
        if (video_idle) stop_capture_life_locked();
    }
    if (n != 0u) return;
    release_orphan_body_hold();
}

// Ends the body hold (no orphan body reader left); body tracking stops if no pipe client wants it.
static void release_orphan_body_hold() {
    std::lock_guard<std::mutex> life(g_body_life_mtx);
    bool body_idle = false;
    {
        std::lock_guard<std::mutex> lk(g_state_mtx);
        if (!g_orphan_body_hold) return;
        g_orphan_body_hold = false;
        if (g_body_hdr) g_body_hdr->active_body_clients = body_clients_locked();
        body_idle = (body_clients_locked() == 0u);
    }
    if (body_idle) stop_body_life_locked();
}

static void run_orphan_watchdog() {
    ULONGLONG low_since = 0;
    uint32_t  low_max   = 0;
    ULONGLONG body_free_since = 0;
    while (!g_shutdown.load()) {
        if (WaitForSingleObject(g_stop_event, kOrphanPollMs) == WAIT_OBJECT_0) break;
        uint32_t cur = 0;
        bool body_hold = false;
        {
            std::lock_guard<std::mutex> lk(g_state_mtx);
            cur = g_orphan_video;
            body_hold = g_orphan_body_hold;
        }
        if (cur == 0u) break;
        const ULONGLONG now = GetTickCount64();
        if (body_hold) {
            if (estimate_orphan_body_readers() != 0u) {
                body_free_since = 0;
            } else if (body_free_since == 0) {
                body_free_since = now;
            } else if (now - body_free_since >= kOrphanShrinkMs) {
                service_log("[LPSCamService] Restart recovery: no orphan body reader left; body hold released.");
                release_orphan_body_hold();
                body_free_since = 0;
            }
        }
        const uint32_t est = estimate_orphan_video_readers();
        if (est >= cur) {
            low_since = 0;
            low_max = 0;
            continue;
        }
        if (low_since == 0) {
            low_since = now;
            low_max = est;
        } else {
            low_max = (std::max)(low_max, est);
        }
        if (now - low_since >= kOrphanShrinkMs) {
            service_log("[LPSCamService] Restart recovery: orphan readers %u -> %u.", cur, low_max);
            shrink_orphans(low_max);
            low_since = 0;
            low_max = 0;
        }
    }
}

// Called once at startup, before the pipe loop accepts clients.
static void start_orphan_recovery_if_needed() {
    // The picture is left "being written" after every session (clear_video_picture), so only the bodies tell
    if (g_prev.body_seq_was_odd) {
        service_log("[LPSCamService] Previous instance did not end cleanly (video_odd=%d body_odd=%d).",
                    g_prev.video_seq_was_odd ? 1 : 0, g_prev.body_seq_was_odd ? 1 : 0);
    }
    if (!g_prev.video_existed || g_prev.video_clients == 0u) return;
    const uint32_t orphans = estimate_orphan_video_readers();
    if (orphans == 0u) return;

    {
        std::lock_guard<std::mutex> life(g_capture_life_mtx);
        {
            std::lock_guard<std::mutex> lk(g_state_mtx);
            g_orphan_video = orphans;
            if (g_prev.width && g_prev.height && g_prev.fps) {
                // Resume in the mode the readers were streaming (they sized buffers for it)
                IspGeometry g = find_isp_geometry(g_prev.width, g_prev.height, g_prev.fps);
                g_req_w   = g.eye_w;
                g_req_h   = g.eye_h;
                g_req_fps = g.fps;
            }
            g_led_desired.store(true);
            if (g_hdr) g_hdr->active_clients = video_clients_locked();
        }
        start_capture_life_locked();
    }

    bool body = false;
    if (g_prev.body_existed && g_prev.body_clients > 0u && section_handle_count(g_h_body_map) > 1L) {
        std::lock_guard<std::mutex> life(g_body_life_mtx);
        {
            std::lock_guard<std::mutex> lk(g_state_mtx);
            g_orphan_body_hold = true;
            if (g_body_hdr) g_body_hdr->active_body_clients = body_clients_locked();
        }
        start_body_life_locked();
        body = true;
    }
    service_log("[LPSCamService] Restart recovery: %u reader(s) still map the video section (prev seq=%llu); "
                "capture resumed%s without a new HELLO.",
                orphans, static_cast<unsigned long long>(g_prev.video_seq), body ? " with body tracking" : "");
    g_orphan_thread = std::thread(run_orphan_watchdog);
}

// ============================================================================
// Named Pipe Client Handler (Refcount & Crash Auto-Release for Video + Body)
// ============================================================================
static bool pipe_read_overlapped(HANDLE h_pipe, void* buf, DWORD len) {
    OVERLAPPED ovl{};
    ovl.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ovl.hEvent) return false;

    DWORD got = 0;
    BOOL ok = ReadFile(h_pipe, buf, len, &got, &ovl);
    if (!ok) {
        if (GetLastError() != ERROR_IO_PENDING) {
            CloseHandle(ovl.hEvent);
            return false;
        }
        HANDLE waits[2] = { ovl.hEvent, g_stop_event };
        DWORD wr = WaitForMultipleObjects(2, waits, FALSE, INFINITE);
        if (wr != WAIT_OBJECT_0) {
            CancelIoEx(h_pipe, &ovl);
            // Wait for the kernel to release the stack OVERLAPPED before it goes out of scope
            DWORD dummy = 0;
            GetOverlappedResult(h_pipe, &ovl, &dummy, TRUE);
            CloseHandle(ovl.hEvent);
            return false;
        }
        if (!GetOverlappedResult(h_pipe, &ovl, &got, FALSE)) {
            CloseHandle(ovl.hEvent);
            return false;
        }
    }
    CloseHandle(ovl.hEvent);
    return got == len;
}

static bool pipe_write_overlapped(HANDLE h_pipe, const void* buf, DWORD len) {
    OVERLAPPED ovl{};
    ovl.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ovl.hEvent) return false;

    DWORD sent = 0;
    BOOL ok = WriteFile(h_pipe, buf, len, &sent, &ovl);
    if (!ok) {
        if (GetLastError() != ERROR_IO_PENDING) {
            CloseHandle(ovl.hEvent);
            return false;
        }
        HANDLE waits[2] = { ovl.hEvent, g_stop_event };
        DWORD wr = WaitForMultipleObjects(2, waits, FALSE, 2000);
        if (wr != WAIT_OBJECT_0) {
            CancelIoEx(h_pipe, &ovl);
            // Wait for the kernel to release the stack OVERLAPPED before it goes out of scope
            DWORD dummy = 0;
            GetOverlappedResult(h_pipe, &ovl, &dummy, TRUE);
            CloseHandle(ovl.hEvent);
            return false;
        }
        if (!GetOverlappedResult(h_pipe, &ovl, &sent, FALSE)) {
            CloseHandle(ovl.hEvent);
            return false;
        }
    }
    CloseHandle(ovl.hEvent);
    return sent == len;
}

static void handle_pipe_client(HANDLE h_pipe) {
    bool is_video_client = false;
    bool is_body_client  = false;

    while (!g_shutdown.load()) {
        LPSCamPipeRequest req{};
        if (!pipe_read_overlapped(h_pipe, &req, sizeof(req))) {
            break;
        }

        LPSCamPipeResponse resp{};
        resp.magic           = LPSCAM_PIPE_MAGIC;
        resp.version         = LPSCAM_PIPE_VERSION;
        resp.status          = LPSCAM_OK;
        resp.shm_uses_global = g_shm_uses_global ? 1u : 0u;

        if (req.magic != LPSCAM_PIPE_MAGIC || req.version != LPSCAM_PIPE_VERSION) {
            resp.status = LPSCAM_ERR_INVALID_ARG;
        } else {
            switch (req.command) {
                case LPSCAM_CMD_HELLO_VIDEO: {
                    {
                        std::lock_guard<std::mutex> life(g_capture_life_mtx);
                        bool first = false;
                        {
                            std::lock_guard<std::mutex> lk(g_state_mtx);
                            if (!is_video_client) {
                                is_video_client = true;
                                ++g_active_clients;
                                // Orphan readers of a restarted service already keep the worker
                                // running: the first pipe client then joins it like a 2nd client.
                                if (g_active_clients == 1u && g_orphan_video == 0u) {
                                    IspGeometry g = find_isp_geometry(req.arg0, req.arg1, req.arg2);
                                    g_req_w   = g.eye_w;
                                    g_req_h   = g.eye_h;
                                    g_req_fps = g.fps;
                                    g_led_desired.store(true);
                                    first = true;
                                }
                            }
                        }
                        if (first) start_capture_life_locked();
                    }
                    // Wait for a terminal phase: a bootloader camera needs a multi-second firmware
                    // upload + re-enumeration before it streams. This client's reference keeps the
                    // worker alive meanwhile, and stop never interrupts an upload partway through.
                    const ULONGLONG dl = GetTickCount64() + kHelloOpenWaitMs;
                    while (!g_shutdown.load() && GetTickCount64() < dl) {
                        const int ph = g_capture_phase.load();
                        if (ph == CAPTURE_PHASE_STREAMING || ph == CAPTURE_PHASE_FAILED) break;
                        Sleep(25);
                    }
                    if (!g_synthetic_mode && !g_capture_active.load()) {
                        resp.status = LPSCAM_ERR_NO_DEVICE;
                    }
                    break;
                }
                case LPSCAM_CMD_GET_STATUS: {
                    resp.status = LPSCAM_OK;
                    break;
                }
                case LPSCAM_CMD_SET_LED: {
                    g_led_desired.store(req.arg0 != 0u);
                    g_led_dirty.store(true);
                    resp.status = LPSCAM_OK;
                    break;
                }
                case LPSCAM_CMD_SET_MODE: {
                    std::lock_guard<std::mutex> lk(g_state_mtx);
                    IspGeometry g = find_isp_geometry(req.arg0, req.arg1, req.arg2);
                    // The running mode is left alone: a restart would stop the picture of every other program.
                    // Asked for but not running (the camera fell back to 640x400): try again.
                    const bool asked   = g.eye_w == g_req_w && g.eye_h == g_req_h && g.fps == g_req_fps;
                    const bool running = g_hdr && g.eye_w == g_hdr->width && g.eye_h == g_hdr->height && g.fps == g_hdr->fps;
                    g_req_w   = g.eye_w;
                    g_req_h   = g.eye_h;
                    g_req_fps = g.fps;
                    if (!asked || !running) g_mode_dirty.store(true);
                    resp.status = LPSCAM_OK;
                    break;
                }
                case LPSCAM_CMD_ENABLE_BODY: {
                    bool want = (req.arg0 != 0u);
                    if (want) {
                        bool first_client = false;
                        {
                            std::lock_guard<std::mutex> life(g_body_life_mtx);
                            {
                                std::lock_guard<std::mutex> lk(g_state_mtx);
                                if (!is_body_client) {
                                    is_body_client = true;
                                    ++g_body_clients;
                                    if (g_body_hdr) g_body_hdr->active_body_clients = body_clients_locked();
                                    first_client = (g_body_clients == 1u && !g_orphan_body_hold);
                                }
                            }
                            if (first_client) start_body_life_locked();
                        }
                        // Every enabling client (not only the first) waits for the worker's init, so
                        // a second client arriving mid-init is not failed and un-counted.
                        {
                            const ULONGLONG dl = GetTickCount64() + 10000u;
                            while (g_body_init_state.load() == 0 && GetTickCount64() < dl && !g_shutdown.load()) {
                                {
                                    std::lock_guard<std::mutex> lk(g_state_mtx);
                                    if (g_body_clients == 0u) break;
                                }
                                Sleep(20);
                            }
                        }
                        const int init_st = g_body_init_state.load();
                        if (init_st != 1) {
                            std::lock_guard<std::mutex> life(g_body_life_mtx);
                            bool stop_it = false;
                            {
                                std::lock_guard<std::mutex> lk(g_state_mtx);
                                if (is_body_client) {
                                    is_body_client = false;
                                    if (g_body_clients > 0u) --g_body_clients;
                                    if (g_body_hdr) g_body_hdr->active_body_clients = body_clients_locked();
                                    stop_it = (body_clients_locked() == 0u);
                                }
                            }
                            if (stop_it) {
                                if (init_st == -1) {
                                    stop_body_life_locked();
                                } else {
                                    // Init timed out: request stop without joining so this pipe call
                                    // returns. The thread stays in g_body_thread, and the next start
                                    // joins it before clearing g_body_stop.
                                    g_body_stop.store(true);
                                    service_log("[LPSCamService] Body tracking init timed out (10s); requested async stop.");
                                }
                            }
                            resp.status = (init_st == 0) ? LPSCAM_ERR_INTERNAL : LPSCAM_ERR_UNSUPPORTED;
                        } else {
                            resp.status = LPSCAM_OK;
                        }
                    } else {
                        if (is_body_client) {
                            is_body_client = false;
                            release_body_client();
                        }
                        resp.status = LPSCAM_OK;
                    }
                    break;
                }
                default:
                    resp.status = LPSCAM_ERR_INVALID_ARG;
                    break;
            }
        }

        {
            std::lock_guard<std::mutex> lk(g_state_mtx);
            resp.active_clients = video_clients_locked();
            resp.width          = g_hdr ? g_hdr->width : g_req_w;
            resp.height         = g_hdr ? g_hdr->height : g_req_h;
            resp.fps            = g_hdr ? g_hdr->fps : g_req_fps;
            resp.frame_seq      = g_hdr ? g_hdr->seq : 0u;
        }
        resp.device_state = probe_current_device_state();
        resp.led_on       = g_led_desired.load() ? 1u : 0u;

        if (!pipe_write_overlapped(h_pipe, &resp, sizeof(resp))) {
            break;
        }
    }

    DisconnectNamedPipe(h_pipe);
    CloseHandle(h_pipe);

    if (is_body_client) {
        release_body_client();
    }
    if (is_video_client) {
        release_video_client();
    }
}

static void reap_finished_client_threads() {
    std::vector<std::thread> finished;
    {
        std::lock_guard<std::mutex> lk(g_client_threads_mtx);
        for (auto it = g_client_threads.begin(); it != g_client_threads.end();) {
            if (it->done->load()) {
                finished.push_back(std::move(it->th));
                it = g_client_threads.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto& t : finished) {
        if (t.joinable()) t.join();
    }
}

static void spawn_client_thread(HANDLE h_pipe) {
    reap_finished_client_threads();
    auto done = std::make_shared<std::atomic<bool>>(false);
    g_live_client_pipes.fetch_add(1u);
    std::thread th([h_pipe, done]() {
        handle_pipe_client(h_pipe);
        g_live_client_pipes.fetch_sub(1u);
        done->store(true);
    });
    std::lock_guard<std::mutex> lk(g_client_threads_mtx);
    g_client_threads.push_back(ClientThread{ std::move(th), std::move(done) });
}

static void join_all_client_threads() {
    // g_stop_event is set by now: every client wakes from its pipe wait and runs its exit path.
    std::vector<ClientThread> all;
    {
        std::lock_guard<std::mutex> lk(g_client_threads_mtx);
        all.swap(g_client_threads);
    }
    for (auto& ct : all) {
        if (ct.th.joinable()) ct.th.join();
    }
}

static BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT ||
        ctrl_type == CTRL_CLOSE_EVENT || ctrl_type == CTRL_SHUTDOWN_EVENT) {
        g_shutdown.store(true);
        if (g_stop_event) SetEvent(g_stop_event);
        return TRUE;
    }
    return FALSE;
}

} // namespace

int wmain(int argc, wchar_t** argv) {
    for (int i = 1; i < argc; ++i) {
        std::wstring arg(argv[i]);
        if (arg == L"--version") {
            std::printf("%s\n", kServiceVersion);
            return 0;
        } else if (arg == L"--check-runtime") {
            // Loads onnxruntime.dll (with the Visual C++ runtime check) as body tracking would, then exits.
            std::string report;
            const int rc = lpscam::OnnxPoseBackend::check_runtime(report);
            std::printf("%s\n", report.c_str());
            return rc;
        } else if (arg == L"--test-synthetic") {
            g_synthetic_mode = true;
        } else if (arg == L"--test-real-onnx") {
            g_force_real_onnx = true;
        } else if (arg.rfind(L"--test-synthetic-bodies=", 0) == 0) {
            g_synthetic_mode = true;
            const long n = std::wcstol(arg.c_str() + 24, nullptr, 10);
            g_synthetic_bodies = static_cast<uint32_t>(std::clamp(n, 1L, static_cast<long>(LPSCAM_MAX_BODIES)));
        } else if (arg.rfind(L"--test-synthetic-drop-after=", 0) == 0) {
            const double v = std::wcstod(arg.c_str() + 28, nullptr);
            g_synthetic_drop_after_s = (std::isfinite(v) && v > 0.0) ? v : 0.0;
        } else if (arg.rfind(L"--test-synthetic-phase-limit=", 0) == 0) {
            const long k = std::wcstol(arg.c_str() + 29, nullptr, 10);
            g_synthetic_phase_limit = static_cast<uint32_t>(std::clamp(k, 1L, static_cast<long>(LPSCAM_MAX_BODIES)));
        } else if (arg.rfind(L"--test-synthetic-load=", 0) == 0) {
            wchar_t* end = nullptr;
            const double ms = std::wcstod(arg.c_str() + 22, &end);
            const double secs = end && *end == L':' ? std::wcstod(end + 1, nullptr) : 0.0;
            g_synthetic_load_ms = std::isfinite(ms) ? std::clamp(ms, 0.0, 1000.0) : 0.0;
            g_synthetic_load_s = std::isfinite(secs) && secs > 0.0 ? secs : 0.0;
        } else if (arg == L"--log-body-timing") {
            g_log_body_timing = true;
        } else if (arg == L"--managed") {
            g_managed_mode = true;
        }
    }

    g_names = resolve_ipc_names();

    if (g_managed_mode) {
        SecurityAttributesGuard sa_ev(SDDL_EVENT_WAITONLY);
        if (!g_names.custom_namespace) {
            g_stop_event = CreateEventW(sa_ev.get(), TRUE, FALSE, g_names.ev_stop_global.c_str());
        }
        if (!g_stop_event) {
            g_stop_event = CreateEventW(nullptr, TRUE, FALSE, g_names.ev_stop_local.c_str());
        }
    } else {
        g_stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    }
    if (!g_stop_event) return 1;

    SetConsoleCtrlHandler(console_ctrl_handler, TRUE);

    SecurityAttributesGuard sa_pipe(SDDL_PIPE_RW);
    auto create_pipe_instance = [&](bool first) -> HANDLE {
        // FILE_FLAG_FIRST_PIPE_INSTANCE whenever the service holds no other instance of the name
        // (it fails if any instance exists, ours included). The listening loop never leaves the
        // name without an instance, so a squatter cannot slip in between instances.
        const DWORD open_mode = PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED |
                                (first ? FILE_FLAG_FIRST_PIPE_INSTANCE : 0u);
        return CreateNamedPipeW(
            g_names.pipe_name.c_str(),
            open_mode,
            PIPE_TYPE_MESSAGE | PIPE_READMODE_MESSAGE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
            PIPE_UNLIMITED_INSTANCES,
            4096,
            4096,
            0,
            g_names.custom_namespace ? nullptr : sa_pipe.get()
        );
    };

    // Claim the control pipe name BEFORE touching shared memory: if the first instance cannot
    // be created, another process (a second service or a squatter) owns the name, and we must
    // neither serve nor re-initialize (memset) the headers of a mapping it may be using.
    HANDLE pending_pipe = create_pipe_instance(true);
    if (pending_pipe == INVALID_HANDLE_VALUE) {
        service_log("[LPSCamService] Control pipe already exists (err=%lu); another process owns it. Exiting.",
                    GetLastError());
        CloseHandle(g_stop_event);
        return 3;
    }

    if (!init_shared_memory()) {
        service_log("[LPSCamService] Failed to initialize shared memory (err=%lu)", GetLastError());
        CloseHandle(pending_pipe);
        cleanup_shared_memory();
        CloseHandle(g_stop_event);
        return 2;
    }
    service_log("[LPSCamService] Started (%s, managed=%d, synthetic=%d, global_shm=%d)",
                kServiceVersion, g_managed_mode ? 1 : 0, g_synthetic_mode ? 1 : 0, g_shm_uses_global ? 1 : 0);
    start_orphan_recovery_if_needed();

    while (!g_shutdown.load()) {
        HANDLE h_pipe = pending_pipe;
        pending_pipe = INVALID_HANDLE_VALUE;
        if (h_pipe == INVALID_HANDLE_VALUE) {
            // Only reached when a replacement instance could not be pre-created. If the name is
            // free, FIRST_PIPE_INSTANCE re-claims it; a non-first instance is only safe while one
            // of our client threads still holds an instance of the name.
            h_pipe = create_pipe_instance(true);
            if (h_pipe == INVALID_HANDLE_VALUE) {
                if (g_live_client_pipes.load() == 0u) {
                    service_log("[LPSCamService] Control pipe name lost to another process (err=%lu). Shutting down.",
                                GetLastError());
                    g_shutdown.store(true);
                    break;
                }
                h_pipe = create_pipe_instance(false);
            }
        }
        if (h_pipe == INVALID_HANDLE_VALUE) {
            Sleep(100);
            continue;
        }

        OVERLAPPED ovl{};
        ovl.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        BOOL connected = ConnectNamedPipe(h_pipe, &ovl);
        if (!connected) {
            DWORD err = GetLastError();
            if (err == ERROR_PIPE_CONNECTED) {
                connected = TRUE;
            } else if (err == ERROR_IO_PENDING) {
                HANDLE waits[2] = { ovl.hEvent, g_stop_event };
                DWORD wr = WaitForMultipleObjects(2, waits, FALSE, INFINITE);
                if (wr == WAIT_OBJECT_0) {
                    DWORD dummy = 0;
                    connected = GetOverlappedResult(h_pipe, &ovl, &dummy, FALSE);
                } else {
                    CancelIoEx(h_pipe, &ovl);
                    // Wait for the kernel to release the stack OVERLAPPED before reuse / close
                    DWORD dummy = 0;
                    GetOverlappedResult(h_pipe, &ovl, &dummy, TRUE);
                    g_shutdown.store(true);
                }
            }
        }
        if (ovl.hEvent) CloseHandle(ovl.hEvent);

        if (g_shutdown.load()) {
            CloseHandle(h_pipe);
            break;
        }
        if (connected) {
            // Create the next listening instance while this one still holds the name, then hand
            // this one to its client thread.
            pending_pipe = create_pipe_instance(false);
            spawn_client_thread(h_pipe);
        } else if (DisconnectNamedPipe(h_pipe)) {
            // e.g. ERROR_NO_DATA (client connected and closed at once): reuse the same instance
            // instead of closing it, so the name is never left without an instance.
            pending_pipe = h_pipe;
            Sleep(1);
        } else {
            pending_pipe = create_pipe_instance(false);
            CloseHandle(h_pipe);
        }
    }

    // Make sure every waiter sees the stop (also when we left the loop on a pipe error)
    g_shutdown.store(true);
    SetEvent(g_stop_event);

    // Join client threads first: their exit paths touch g_hdr / g_body_hdr and stop workers.
    join_all_client_threads();
    if (g_orphan_thread.joinable()) g_orphan_thread.join();
    {
        std::lock_guard<std::mutex> life(g_body_life_mtx);
        stop_body_life_locked();
    }
    {
        std::lock_guard<std::mutex> life(g_capture_life_mtx);
        stop_capture_life_locked();
    }
    // A clean stop is followed by a start as often as a crash is (service restart, monitor recovery): the next instance
    // resumes for the programs that still hold the sections only if the headers say how many there were.
    {
        std::lock_guard<std::mutex> lk(g_state_mtx);
        if (g_hdr) g_hdr->active_clients = g_video_clients_at_stop + video_clients_locked();
        if (g_body_hdr) g_body_hdr->active_body_clients = g_body_clients_at_stop + body_clients_locked();
    }
    cleanup_shared_memory();
    if (pending_pipe != INVALID_HANDLE_VALUE) CloseHandle(pending_pipe);
    CloseHandle(g_stop_event);
    return 0;
}
