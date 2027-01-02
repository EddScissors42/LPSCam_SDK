/*
 * PSCamera10.dll — Native C Client Library for LPSCamService (LPSCam SDK, API v3)
 *
 * A sensor DLL of its own that sits alongside Kinect10.dll / Kinect20.dll in a game; it does not replace or
 * emulate them. The public C API keeps the LPSCam_ prefix (lpscam.h).
 *
 * Connects to \\.\pipe\LPSCamControl (overlapped, cancel-safe, timeout-bounded)
 * and maps Global\LPSCamVideo ('LPV1') and Global\LPSCamBody ('LPB1') read-only
 * with lock-free atomic acquire seqlock verification.
 *
 * Reads:
 *   - Waits block on the service's frame tick events (Global\LPSCam<Video|Body>Tick0/1, see lpscam_ipc.h)
 *     together with the handle's cancel event, so a new frame is seen as soon as it is published (no
 *     Sleep() polling at the 15.6 ms timer resolution). Against a service without tick events the wait
 *     falls back to a 1 ms high-resolution waitable timer and retries opening the events once a second.
 *   - All-or-nothing: every read copies the frame into a per-handle staging buffer, validates the seqlock
 *     and only then copies it to the caller. A torn or failed read never touches the caller's buffers.
 *   - Per-handle state (cursors, staging buffers, hand orientation filters) is guarded by one mutex per channel; the lock is never
 *     held while waiting.
 *
 * Thread-safety & Shutdown Guarantees:
 *   - All pipe transactions are serialized via pipe_mtx and use FILE_FLAG_OVERLAPPED
 *     with bounded timeouts plus a dedicated cancellation event (h_cancel_ev).
 *   - LPSCamHandle is an opaque, never-reused id into a process-wide handle table of
 *     std::shared_ptr<LPSCamClientOpaque>. Every API call takes a strong reference for its
 *     whole duration, so a stale or already-closed handle returns LPSCAM_ERR_INVALID_ARG
 *     instead of touching freed memory.
 *   - LPSCam_Close() removes the handle from the table, signals h_cancel_ev + CancelIoEx(h_pipe)
 *     and drops its reference (a read blocked on a tick event wakes on h_cancel_ev). Views, events
 *     and the pipe are released by the destructor, which runs only after the last in-flight call on
 *     that handle has returned (zero UAF / deadlock).
 *
 * SPDX-License-Identifier: MIT
 */
#define LPSCAM_BUILDING_DLL
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <cpuid.h>
#include <tmmintrin.h>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>
#include <vector>

#include "../include/lpscam.h"
#include "../include/lpscam_ipc.h"
#include "../common/ipc_win32.hpp"
#include "../tracking/kinect_body_mapping.hpp"

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

using namespace lpscam;

static_assert(sizeof(LPSCamKinectJoint) == 32, "LPSCamKinectJoint must be 32 bytes");
static_assert(sizeof(LPSCamKinectOrientation) == 16, "LPSCamKinectOrientation must be 16 bytes");
static_assert(sizeof(LPSCamKinectBody) == 1264, "LPSCamKinectBody must be 1264 bytes");
static_assert(sizeof(LPSCamKinectFrame) == 7664, "LPSCamKinectFrame must be 7664 bytes");
static_assert(LPSCAM_KINECT_BODY_COUNT >= LPSCAM_MAX_BODIES, "Kinect body array must hold every LPSCam slot");

// The frame tick pair of one channel (video or body), opened lazily and retried when missing.
struct TickPair {
    std::mutex          mtx;
    std::atomic<HANDLE> ev[2]{ nullptr, nullptr };
    bool                use_global   = false;
    bool                is_body      = false;
    ULONGLONG           last_try_ms  = 0;

    ~TickPair() {
        for (auto& e : ev) {
            HANDLE h = e.load();
            if (h) CloseHandle(h);
        }
    }
};

struct LPSCamClientOpaque {
    HANDLE                   h_pipe          = INVALID_HANDLE_VALUE;
    HANDLE                   h_cancel_ev     = nullptr;
    bool                     shm_uses_global = false;

    std::atomic<bool>        closing{ false };
    std::mutex               pipe_mtx;
    uint32_t                 pipe_owed       = 0;   // see pipe_transact
    std::mutex               body_open_mtx;

    // Video SHM ('LPV1'); video_mtx guards last_seq + scratch_left / scratch_right
    HANDLE                   h_map           = nullptr;
    const uint8_t*           shm_base        = nullptr;
    const LPSCamVideoHeader* hdr             = nullptr;
    HANDLE                   h_ev            = nullptr;
    TickPair                 video_ticks;
    std::mutex               video_mtx;
    uint64_t                 last_seq        = 0;
    std::vector<uint8_t>     scratch_left;
    std::vector<uint8_t>     scratch_right;

    // Body SHM ('LPB1'); body_mtx guards the three cursors, the staging buffers and the orientation filters
    std::atomic<bool>        body_ready{ false };
    HANDLE                   h_body_map      = nullptr;
    const uint8_t*           body_base       = nullptr;
    const LPSCamBodyHeader*  body_hdr        = nullptr;
    HANDLE                   h_body_ev       = nullptr;
    TickPair                 body_ticks;
    std::mutex               body_mtx;
    uint64_t                 last_body_seq   = 0;
    uint64_t                 last_mask_seq   = 0;
    uint64_t                 last_kinect_seq = 0;
    LPSCamBodySlot           staging_slots[LPSCAM_MAX_BODIES]{};
    std::vector<uint8_t>     staging_mask;
    pscamera10::HandOrientationState hand_orient[LPSCAM_MAX_BODIES]{}; // LPSCam_ReadKinectBodies, per slot

    LPSCamClientOpaque() = default;
    LPSCamClientOpaque(const LPSCamClientOpaque&) = delete;
    LPSCamClientOpaque& operator=(const LPSCamClientOpaque&) = delete;

    // Runs only when the last reference (Close's or an in-flight call's) is dropped.
    ~LPSCamClientOpaque() {
        if (h_body_ev)  { CloseHandle(h_body_ev); }
        if (body_base)  { UnmapViewOfFile(body_base); }
        if (h_body_map) { CloseHandle(h_body_map); }
        if (h_ev)       { CloseHandle(h_ev); }
        if (shm_base)   { UnmapViewOfFile(shm_base); }
        if (h_map)      { CloseHandle(h_map); }
        if (h_pipe != INVALID_HANDLE_VALUE) { CloseHandle(h_pipe); }
        if (h_cancel_ev) { CloseHandle(h_cancel_ev); }
    }
};

namespace {

// Process-wide handle table. Handle values are opaque ids that are never reused, so a stale
// handle can never alias a newer client (no ABA).
std::mutex g_handle_mtx;
std::unordered_map<uintptr_t, std::shared_ptr<LPSCamClientOpaque>> g_handles;
uintptr_t g_next_handle_id = 0;

static LPSCamHandle register_handle(std::shared_ptr<LPSCamClientOpaque> client) {
    std::lock_guard<std::mutex> lk(g_handle_mtx);
    g_next_handle_id += 0x10u;
    const uintptr_t id = g_next_handle_id;
    g_handles.emplace(id, std::move(client));
    return reinterpret_cast<LPSCamHandle>(id);
}

static std::shared_ptr<LPSCamClientOpaque> lookup_handle(LPSCamHandle handle) {
    if (!handle) return nullptr;
    std::lock_guard<std::mutex> lk(g_handle_mtx);
    auto it = g_handles.find(reinterpret_cast<uintptr_t>(handle));
    if (it == g_handles.end()) return nullptr;
    return it->second;
}

static std::shared_ptr<LPSCamClientOpaque> unregister_handle(LPSCamHandle handle) {
    if (!handle) return nullptr;
    std::lock_guard<std::mutex> lk(g_handle_mtx);
    auto it = g_handles.find(reinterpret_cast<uintptr_t>(handle));
    if (it == g_handles.end()) return nullptr;
    std::shared_ptr<LPSCamClientOpaque> out = std::move(it->second);
    g_handles.erase(it);
    return out;
}

static inline uint8_t clamp_u8(int v) {
    if (v < 0) return 0u;
    if (v > 255) return 255u;
    return static_cast<uint8_t>(v);
}

// 16 pixels at a time, the same bytes as the scalar loop below (the constants are split so that every product fits in
// 16 bits: 359 = 256 + 103, -183 = 73 - 256, 454 = 512 - 58). Returns the pixels done.
__attribute__((target("ssse3")))
static uint32_t yuy2_row_to_bgr24_ssse3(const uint8_t* s, uint8_t* d, uint32_t w) {
    const __m128i low = _mm_set1_epi16(0x00FF), mid = _mm_set1_epi16(128);
    const __m128i k103 = _mm_set1_epi16(103), k73 = _mm_set1_epi16(73), km88 = _mm_set1_epi16(-88), km58 = _mm_set1_epi16(-58);
    const __m128i b0 = _mm_setr_epi8(0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1, 5);
    const __m128i g0 = _mm_setr_epi8(-1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1, -1);
    const __m128i r0 = _mm_setr_epi8(-1, -1, 0, -1, -1, 1, -1, -1, 2, -1, -1, 3, -1, -1, 4, -1);
    const __m128i b1 = _mm_setr_epi8(-1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10, -1);
    const __m128i g1 = _mm_setr_epi8(5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1, 10);
    const __m128i r1 = _mm_setr_epi8(-1, 5, -1, -1, 6, -1, -1, 7, -1, -1, 8, -1, -1, 9, -1, -1);
    const __m128i b2 = _mm_setr_epi8(-1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1, -1);
    const __m128i g2 = _mm_setr_epi8(-1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1);
    const __m128i r2 = _mm_setr_epi8(10, -1, -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15);
    uint32_t x = 0;
    for (; x + 16u <= w; x += 16u, s += 32, d += 48) {
        __m128i out[3][2];   // b, g, r of 8 pixels each
        for (int half = 0; half < 2; ++half) {
            const __m128i px = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16 * half));
            const __m128i y  = _mm_and_si128(px, low);
            const __m128i uv = _mm_sub_epi16(_mm_srli_epi16(px, 8), mid);
            const __m128i u  = _mm_shufflehi_epi16(_mm_shufflelo_epi16(uv, _MM_SHUFFLE(2, 2, 0, 0)), _MM_SHUFFLE(2, 2, 0, 0));
            const __m128i v  = _mm_shufflehi_epi16(_mm_shufflelo_epi16(uv, _MM_SHUFFLE(3, 3, 1, 1)), _MM_SHUFFLE(3, 3, 1, 1));
            const __m128i r_off = _mm_add_epi16(v, _mm_srai_epi16(_mm_mullo_epi16(k103, v), 8));
            const __m128i g_off = _mm_sub_epi16(
                _mm_srai_epi16(_mm_add_epi16(_mm_mullo_epi16(km88, u), _mm_mullo_epi16(k73, v)), 8), v);
            const __m128i b_off = _mm_add_epi16(_mm_add_epi16(u, u), _mm_srai_epi16(_mm_mullo_epi16(km58, u), 8));
            out[0][half] = _mm_add_epi16(y, b_off);
            out[1][half] = _mm_add_epi16(y, g_off);
            out[2][half] = _mm_add_epi16(y, r_off);
        }
        const __m128i b = _mm_packus_epi16(out[0][0], out[0][1]);
        const __m128i g = _mm_packus_epi16(out[1][0], out[1][1]);
        const __m128i r = _mm_packus_epi16(out[2][0], out[2][1]);
        const auto mix = [&](const __m128i& mb, const __m128i& mg, const __m128i& mr) __attribute__((target("ssse3"))) {
            return _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(b, mb), _mm_shuffle_epi8(g, mg)), _mm_shuffle_epi8(r, mr));
        };
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d),      mix(b0, g0, r0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 16), mix(b1, g1, r1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 32), mix(b2, g2, r2));
    }
    return x;
}

// Not __builtin_cpu_supports(): in this toolchain nothing fills the table it reads, so it always said no.
static bool cpu_has_ssse3() {
    unsigned a = 0, b = 0, c = 0, d = 0;
    return __get_cpuid(1, &a, &b, &c, &d) != 0 && (c & bit_SSSE3) != 0;
}

static void yuy2_to_bgr24_plane(const uint8_t* src, uint8_t* dst, uint32_t w, uint32_t h, uint32_t dst_stride) {
    static const bool has_ssse3 = cpu_has_ssse3();
    const uint32_t src_row_bytes = w * 2u;
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* s = src + static_cast<size_t>(y) * src_row_bytes;
        uint8_t* d = dst + static_cast<size_t>(y) * dst_stride;
        const uint32_t done = has_ssse3 ? yuy2_row_to_bgr24_ssse3(s, d, w) : 0u;
        s += static_cast<size_t>(done) * 2u;
        d += static_cast<size_t>(done) * 3u;
        for (uint32_t x = done; x + 1u < w; x += 2u) {
            const int y0 = static_cast<int>(s[0]);
            const int u  = static_cast<int>(s[1]) - 128;
            const int y1 = static_cast<int>(s[2]);
            const int v  = static_cast<int>(s[3]) - 128;
            s += 4;

            const int r_off = (359 * v) >> 8;
            const int g_off = (-88 * u - 183 * v) >> 8;
            const int b_off = (454 * u) >> 8;

            d[0] = clamp_u8(y0 + b_off);
            d[1] = clamp_u8(y0 + g_off);
            d[2] = clamp_u8(y0 + r_off);
            d[3] = clamp_u8(y1 + b_off);
            d[4] = clamp_u8(y1 + g_off);
            d[5] = clamp_u8(y1 + r_off);
            d += 6;
        }
    }
}

static HANDLE connect_control_pipe(const std::wstring& pipe_name, DWORD wait_ms) {
    // Whoever answers may learn who we are, never act as us
    constexpr DWORD kFlags = FILE_FLAG_OVERLAPPED | SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION;
    HANDLE h = CreateFileW(
        pipe_name.c_str(),
        LPSCAM_PIPE_CLIENT_ACCESS,
        0,
        nullptr,
        OPEN_EXISTING,
        kFlags,
        nullptr
    );
    if (h == INVALID_HANDLE_VALUE && GetLastError() == ERROR_PIPE_BUSY) {
        if (WaitNamedPipeW(pipe_name.c_str(), wait_ms)) {
            h = CreateFileW(
                pipe_name.c_str(),
                LPSCAM_PIPE_CLIENT_ACCESS,
                0,
                nullptr,
                OPEN_EXISTING,
                kFlags,
                nullptr
            );
        }
    }
    if (h != INVALID_HANDLE_VALUE) {
        DWORD mode = PIPE_READMODE_MESSAGE;
        SetNamedPipeHandleState(h, &mode, nullptr, nullptr);
    }
    return h;
}

static bool pipe_io_overlapped(
    HANDLE h_pipe,
    HANDLE h_cancel,
    bool is_write,
    void* buf,
    DWORD len,
    DWORD timeout_ms
) {
    if (h_pipe == INVALID_HANDLE_VALUE) return false;
    if (h_cancel && WaitForSingleObject(h_cancel, 0) == WAIT_OBJECT_0) return false;

    OVERLAPPED ovl{};
    ovl.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ovl.hEvent) return false;

    DWORD xfer = 0;
    BOOL ok = is_write
        ? WriteFile(h_pipe, buf, len, &xfer, &ovl)
        : ReadFile(h_pipe, buf, len, &xfer, &ovl);

    if (!ok) {
        if (GetLastError() != ERROR_IO_PENDING) {
            CloseHandle(ovl.hEvent);
            return false;
        }

        HANDLE waits[2] = { ovl.hEvent, h_cancel };
        const DWORD n_waits = h_cancel ? 2u : 1u;
        DWORD wr = WaitForMultipleObjects(n_waits, waits, FALSE, timeout_ms);
        if (wr != WAIT_OBJECT_0) {
            CancelIoEx(h_pipe, &ovl);
            // Wait for kernel to release our stack OVERLAPPED before returning. It may have finished just before the cancel.
            const bool done = GetOverlappedResult(h_pipe, &ovl, &xfer, TRUE) && xfer == len;
            CloseHandle(ovl.hEvent);
            return done;
        }
        if (!GetOverlappedResult(h_pipe, &ovl, &xfer, FALSE)) {
            CloseHandle(ovl.hEvent);
            return false;
        }
    }

    CloseHandle(ovl.hEvent);
    return xfer == len;
}

// `owed` (per connection, under its pipe_mtx): answers of calls that gave up waiting. They still arrive, in order, and
// would be taken for the answer of the next call.
static bool pipe_transact(
    HANDLE h_pipe,
    HANDLE h_cancel,
    const LPSCamPipeRequest& req,
    LPSCamPipeResponse& resp,
    DWORD timeout_ms = 4000u,
    uint32_t* owed = nullptr
) {
    while (owed && *owed > 0u) {
        if (!pipe_io_overlapped(h_pipe, h_cancel, false, &resp, sizeof(resp), timeout_ms)) return false;
        --*owed;
    }
    if (!pipe_io_overlapped(h_pipe, h_cancel, true, const_cast<LPSCamPipeRequest*>(&req), sizeof(req), timeout_ms)) {
        return false;
    }
    if (!pipe_io_overlapped(h_pipe, h_cancel, false, &resp, sizeof(resp), timeout_ms)) {
        if (owed) ++*owed;
        return false;
    }
    return resp.magic == LPSCAM_PIPE_MAGIC && resp.version == LPSCAM_PIPE_VERSION;
}

// ----------------------------------------------------------------------------------------------------------
// Frame tick waits
// ----------------------------------------------------------------------------------------------------------

// One wait never exceeds this, so a lost wake-up (a seq skipped after a service restart, see lpscam_ipc.h)
// costs at most this long before seq is checked again. Frames normally wake the reader at once.
constexpr DWORD kMaxTickWaitMs     = 50u;
// Without tick events (older service), the poll interval of the high-resolution fallback.
constexpr LONGLONG kFallbackPoll100ns = 10000; // 1 ms
constexpr ULONGLONG kTickRetryMs   = 1000u;
// Consecutive torn copies retried at once before waiting for the writer's next tick.
constexpr unsigned kMaxTornRetries = 8u;

static void try_open_ticks(TickPair& t) {
    // Caller holds t.mtx.
    const IpcNames names = resolve_ipc_names();
    for (int i = 0; i < 2; ++i) {
        if (t.ev[i].load(std::memory_order_acquire)) continue;
        const std::wstring& g = t.is_body ? names.ev_body_tick_global[i] : names.ev_video_tick_global[i];
        const std::wstring& l = t.is_body ? names.ev_body_tick_local[i]  : names.ev_video_tick_local[i];
        HANDLE h = OpenEventW(SYNCHRONIZE, FALSE, (t.use_global ? g : l).c_str());
        if (h) t.ev[i].store(h, std::memory_order_release);
    }
    t.last_try_ms = GetTickCount64();
}

static void init_ticks(TickPair& t, bool use_global, bool is_body) {
    std::lock_guard<std::mutex> lk(t.mtx);
    t.use_global = use_global;
    t.is_body    = is_body;
    try_open_ticks(t);
}

// Returns the event a reader waits on, or nullptr (fallback polling). It is the tick of the next stable seq,
// which stays reset until that seq is published: cursor + 2 normally, seen + 1 when the reader saw an odd seq
// (a write in progress, or a seq parked odd by a service restart). Picking it from the cursor alone, with the
// reader an odd number of frames behind and seq odd, would wait on the event of the last stable seq, which
// stays set, and the read would spin.
static HANDLE tick_for(TickPair& t, uint64_t cursor, uint64_t seen) {
    const unsigned want = (seen & 1u) != 0u ? LPSCAM_TICK_INDEX(seen + 1u) : 1u - LPSCAM_TICK_INDEX(cursor);
    HANDLE e0 = t.ev[0].load(std::memory_order_acquire);
    HANDLE e1 = t.ev[1].load(std::memory_order_acquire);
    if (!e0 || !e1) {
        std::lock_guard<std::mutex> lk(t.mtx);
        if (GetTickCount64() - t.last_try_ms >= kTickRetryMs) try_open_ticks(t);
        e0 = t.ev[0].load(std::memory_order_acquire);
        e1 = t.ev[1].load(std::memory_order_acquire);
        if (!e0 || !e1) return nullptr;
    }
    return want ? e1 : e0;
}

// Blocks until the channel may have published a frame past `cursor` (`seen`: the seq last observed), the
// handle is closed, or wait_ms.
static void wait_for_tick(TickPair& t, HANDLE cancel_ev, uint64_t cursor, uint64_t seen, DWORD wait_ms) {
    if (wait_ms == 0u) return;
    HANDLE tick = tick_for(t, cursor, seen);
    if (tick) {
        HANDLE hs[2] = { tick, cancel_ev };
        WaitForMultipleObjects(cancel_ev ? 2u : 1u, hs, FALSE, (std::min)(wait_ms, kMaxTickWaitMs));
        return;
    }
    HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    if (!timer) timer = CreateWaitableTimerExW(nullptr, nullptr, 0, TIMER_ALL_ACCESS);
    if (!timer) {
        Sleep(1);
        return;
    }
    LARGE_INTEGER due{};
    due.QuadPart = -(std::min)(kFallbackPoll100ns, static_cast<LONGLONG>(wait_ms) * 10000);
    if (SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE)) {
        HANDLE hs[2] = { timer, cancel_ev };
        WaitForMultipleObjects(cancel_ev ? 2u : 1u, hs, FALSE, wait_ms);
    } else {
        Sleep(1);
    }
    CloseHandle(timer);
}

enum class Attempt { Done, NoNew, Torn };

struct AttemptResult {
    Attempt      kind   = Attempt::NoNew;
    LPSCamStatus status = LPSCAM_ERR_NO_FRAME;
    uint64_t     cursor = 0; // the reader's cursor after this attempt (what to wait past)
    uint64_t     seen   = 0; // the last seq this attempt observed (odd: a write in progress)
};

// Shared timeout loop of every LPSCam_Read*: try_once() runs under the channel lock, the wait runs outside.
template <typename TryOnce>
static LPSCamStatus read_loop(LPSCamClientOpaque* c, TickPair& ticks, uint32_t timeout_ms, TryOnce&& try_once) {
    const uint64_t deadline_us = monotonic_us() + static_cast<uint64_t>(timeout_ms) * 1000u;
    unsigned torn = 0;
    while (!c->closing.load(std::memory_order_acquire)) {
        AttemptResult r;
        try {
            r = try_once();
        } catch (const std::bad_alloc&) {
            return LPSCAM_ERR_INTERNAL;
        }
        if (r.kind == Attempt::Done) return r.status;
        if (r.kind == Attempt::Torn && ++torn <= kMaxTornRetries) {
            YieldProcessor();
            continue;
        }
        torn = 0;
        if (timeout_ms == 0u) return LPSCAM_ERR_NO_FRAME;
        const uint64_t now_us = monotonic_us();
        if (now_us >= deadline_us) return LPSCAM_ERR_NO_FRAME;
        const uint64_t rem_ms = (deadline_us - now_us + 999u) / 1000u;
        wait_for_tick(ticks, c->h_cancel_ev, r.cursor, r.seen, static_cast<DWORD>((std::min)(rem_ms, static_cast<uint64_t>(INFINITE - 1u))));
    }
    return LPSCAM_ERR_NO_FRAME;
}

static inline uint64_t load_seq(const uint64_t* p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

static inline bool seq_unchanged(const uint64_t* p, uint64_t seq1) {
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    return __atomic_load_n(p, __ATOMIC_ACQUIRE) == seq1;
}

// ----------------------------------------------------------------------------------------------------------
// Shared memory
// ----------------------------------------------------------------------------------------------------------

static bool open_video_shm(LPSCamClientOpaque* c, bool prefer_global, const IpcNames& names) {
    auto try_open = [&](const std::wstring& map_name, const std::wstring& ev_name, bool global) -> bool {
        HANDLE hm = OpenFileMappingW(FILE_MAP_READ, FALSE, map_name.c_str());
        if (!hm) return false;
        const uint8_t* view = reinterpret_cast<const uint8_t*>(
            MapViewOfFile(hm, FILE_MAP_READ, 0, 0, LPSCAM_VIDEO_SHM_BYTES)
        );
        if (!view) {
            CloseHandle(hm);
            return false;
        }
        const auto* hdr = reinterpret_cast<const LPSCamVideoHeader*>(view);
        if (hdr->magic != LPSCAM_VIDEO_MAGIC || hdr->version != LPSCAM_VIDEO_VERSION) {
            UnmapViewOfFile(view);
            CloseHandle(hm);
            return false;
        }
        c->h_map    = hm;
        c->shm_base = view;
        c->hdr      = hdr;
        c->h_ev     = OpenEventW(SYNCHRONIZE, FALSE, ev_name.c_str());
        init_ticks(c->video_ticks, global, false);
        return true;
    };

    if (prefer_global && try_open(names.shm_video_global, names.ev_video_global, true)) return true;
    if (try_open(names.shm_video_local, names.ev_video_local, false)) return true;
    if (!prefer_global && try_open(names.shm_video_global, names.ev_video_global, true)) return true;
    return false;
}

static bool ensure_body_shm_open(LPSCamClientOpaque* c) {
    if (c->body_ready.load(std::memory_order_acquire)) return true;
    std::lock_guard<std::mutex> lk(c->body_open_mtx);
    if (c->body_ready.load(std::memory_order_acquire)) return true;
    if (c->closing.load(std::memory_order_acquire)) return false;

    IpcNames names = resolve_ipc_names();
    auto try_open = [&](const std::wstring& map_name, const std::wstring& ev_name, bool global) -> bool {
        HANDLE hm = OpenFileMappingW(FILE_MAP_READ, FALSE, map_name.c_str());
        if (!hm) return false;
        const uint8_t* view = reinterpret_cast<const uint8_t*>(
            MapViewOfFile(hm, FILE_MAP_READ, 0, 0, LPSCAM_BODY_SHM_BYTES)
        );
        if (!view) {
            CloseHandle(hm);
            return false;
        }
        const auto* hdr = reinterpret_cast<const LPSCamBodyHeader*>(view);
        if (hdr->magic != LPSCAM_BODY_MAGIC || hdr->version != LPSCAM_BODY_VERSION) {
            UnmapViewOfFile(view);
            CloseHandle(hm);
            return false;
        }
        c->h_body_map = hm;
        c->body_base  = view;
        c->body_hdr   = hdr;
        c->h_body_ev  = OpenEventW(SYNCHRONIZE, FALSE, ev_name.c_str());
        init_ticks(c->body_ticks, global, true);
        c->body_ready.store(true, std::memory_order_release);
        return true;
    };

    if (c->shm_uses_global && try_open(names.shm_body_global, names.ev_body_global, true)) return true;
    if (try_open(names.shm_body_local, names.ev_body_local, false)) return true;
    if (!c->shm_uses_global && try_open(names.shm_body_global, names.ev_body_global, true)) return true;
    return false;
}

// ----------------------------------------------------------------------------------------------------------
// Video reads
// ----------------------------------------------------------------------------------------------------------

// Delivery step of a video read, called under video_mtx with a validated frame in the scratch planes.
// Returns LPSCAM_OK, or an error that leaves the frame unconsumed and the caller's buffers untouched.
using VideoDeliver = LPSCamStatus (*)(LPSCamClientOpaque* c, const LPSCamVideoHeader& snap, uint64_t seq, void* ctx);

static LPSCamStatus read_video(
    LPSCamClientOpaque* c,
    bool want_left,
    bool want_right,
    uint32_t timeout_ms,
    VideoDeliver deliver,
    void* ctx
) {
    if (!c || !c->hdr) return LPSCAM_ERR_INVALID_ARG;
    return read_loop(c, c->video_ticks, timeout_ms, [&]() -> AttemptResult {
        std::lock_guard<std::mutex> lk(c->video_mtx);
        AttemptResult r;
        r.cursor = c->last_seq;
        const uint64_t seq1 = load_seq(&c->hdr->seq);
        r.seen = seq1;
        if (seq1 == 0u || (seq1 & 1u) != 0u || seq1 == c->last_seq) return r;

        const LPSCamVideoHeader snap = *c->hdr;
        if (!seq_unchanged(&c->hdr->seq, seq1)) { r.kind = Attempt::Torn; r.seen = load_seq(&c->hdr->seq); return r; }
        const uint32_t w = snap.width;
        const uint32_t h = snap.height;
        const size_t plane_bytes = static_cast<size_t>(w) * h * 2u;
        if (w == 0u || h == 0u || w > LPSCAM_MAX_WIDTH || h > LPSCAM_MAX_HEIGHT ||
            snap.left_offset < LPSCAM_VIDEO_HEADER_SIZE || snap.right_offset < LPSCAM_VIDEO_HEADER_SIZE ||
            snap.left_offset + plane_bytes > LPSCAM_VIDEO_SHM_BYTES ||
            snap.right_offset + plane_bytes > LPSCAM_VIDEO_SHM_BYTES) {
            r.kind = Attempt::Done;
            r.status = LPSCAM_ERR_INTERNAL;
            return r;
        }
        if (want_left && c->scratch_left.size() < LPSCAM_MAX_EYE_YUY2_BYTES) c->scratch_left.resize(LPSCAM_MAX_EYE_YUY2_BYTES);
        if (want_right && c->scratch_right.size() < LPSCAM_MAX_EYE_YUY2_BYTES) c->scratch_right.resize(LPSCAM_MAX_EYE_YUY2_BYTES);
        if (want_left)  std::memcpy(c->scratch_left.data(),  c->shm_base + snap.left_offset,  plane_bytes);
        if (want_right) std::memcpy(c->scratch_right.data(), c->shm_base + snap.right_offset, plane_bytes);
        if (!seq_unchanged(&c->hdr->seq, seq1)) { r.kind = Attempt::Torn; r.seen = load_seq(&c->hdr->seq); return r; }

        r.kind = Attempt::Done;
        r.status = deliver(c, snap, seq1, ctx);
        if (r.status == LPSCAM_OK) c->last_seq = seq1;
        return r;
    });
}

static void fill_frame_meta(LPSCamFrameMeta* out_meta, const LPSCamVideoHeader& snap, uint64_t seq,
                            uint32_t width, uint32_t stride) {
    if (!out_meta || out_meta->struct_size < sizeof(LPSCamFrameMeta)) return;
    out_meta->width        = width;
    out_meta->height       = snap.height;
    out_meta->stride_bytes = stride;
    out_meta->fps          = snap.fps;
    out_meta->uvc_pts      = snap.uvc_pts;
    out_meta->flags        = snap.flags;
    out_meta->seq          = seq;
    out_meta->timestamp_us = snap.timestamp_us;
}

// ----------------------------------------------------------------------------------------------------------
// Body reads
// ----------------------------------------------------------------------------------------------------------

enum class BodyPayload { Slots, Mask };

// Body-channel attempt shared by LPSCam_ReadBodyFrame / ReadSilhouetteMask / ReadKinectBodies. `cursor` is
// the API's own cursor; deliver(snap, seq) runs under body_mtx with the payload validated in staging.
template <typename Deliver>
static LPSCamStatus read_body_channel(
    LPSCamClientOpaque* c,
    uint64_t LPSCamClientOpaque::* cursor,
    BodyPayload payload,
    uint32_t timeout_ms,
    Deliver&& deliver
) {
    return read_loop(c, c->body_ticks, timeout_ms, [&]() -> AttemptResult {
        std::lock_guard<std::mutex> lk(c->body_mtx);
        AttemptResult r;
        r.cursor = c->*cursor;
        const uint64_t seq1 = load_seq(&c->body_hdr->seq);
        r.seen = seq1;
        if (seq1 == 0u || (seq1 & 1u) != 0u || seq1 == c->*cursor) return r;

        const LPSCamBodyHeader snap = *c->body_hdr;
        if (snap.provider_id == LPSCAM_PROVIDER_NONE) {
            // Idle state published by the service: consume this seq and wait for the next one.
            if (!seq_unchanged(&c->body_hdr->seq, seq1)) { r.kind = Attempt::Torn; r.seen = load_seq(&c->body_hdr->seq); return r; }
            if (cursor == &LPSCamClientOpaque::last_kinect_seq) {
                for (auto& h : c->hand_orient) h.reset(); // no body is tracked any more
            }
            c->*cursor = seq1;
            r.cursor = seq1;
            return r;
        }
        if (payload == BodyPayload::Slots) {
            std::memcpy(c->staging_slots, c->body_base + LPSCAM_BODY_SLOTS_OFFSET, LPSCAM_BODY_SLOTS_BYTES);
        } else {
            if (c->staging_mask.size() < LPSCAM_MASK_BYTES) c->staging_mask.resize(LPSCAM_MASK_BYTES);
            std::memcpy(c->staging_mask.data(), c->body_base + LPSCAM_BODY_MASK_OFFSET, LPSCAM_MASK_BYTES);
        }
        if (!seq_unchanged(&c->body_hdr->seq, seq1)) { r.kind = Attempt::Torn; r.seen = load_seq(&c->body_hdr->seq); return r; }

        deliver(snap, seq1);
        c->*cursor = seq1;
        r.kind = Attempt::Done;
        r.status = LPSCAM_OK;
        return r;
    });
}

} // namespace

extern "C" {

LPSCAM_API uint32_t LPSCAM_CALL LPSCam_GetApiVersion(void) {
    return LPSCAM_API_VERSION;
}

LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_GetStatus(LPSCamDeviceStatus* out_status) {
    if (!out_status || out_status->struct_size < sizeof(LPSCamDeviceStatus)) {
        return LPSCAM_ERR_INVALID_ARG;
    }

    const uint32_t sz = out_status->struct_size;
    std::memset(out_status, 0, sizeof(LPSCamDeviceStatus));
    out_status->struct_size = sz;

    IpcNames names = resolve_ipc_names();
    HANDLE h_pipe = connect_control_pipe(names.pipe_name, 250);
    if (h_pipe == INVALID_HANDLE_VALUE) {
        return LPSCAM_ERR_NO_SERVICE;
    }

    LPSCamPipeRequest req{};
    req.magic   = LPSCAM_PIPE_MAGIC;
    req.version = LPSCAM_PIPE_VERSION;
    req.command = LPSCAM_CMD_GET_STATUS;
    req.pid     = GetCurrentProcessId();

    LPSCamPipeResponse resp{};
    bool ok = pipe_transact(h_pipe, nullptr, req, resp, 1500u);
    CloseHandle(h_pipe);
    if (!ok) return LPSCAM_ERR_INTERNAL;

    out_status->service_running  = 1u;
    out_status->device_state     = resp.device_state;
    out_status->device_connected = (resp.device_state != LPSCAM_STATE_DISCONNECTED) ? 1u : 0u;
    out_status->active_clients   = resp.active_clients;
    out_status->width            = resp.width;
    out_status->height           = resp.height;
    out_status->fps              = resp.fps;
    out_status->led_on           = resp.led_on;
    out_status->frame_seq        = resp.frame_seq;
    return static_cast<LPSCamStatus>(resp.status);
}

LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_Open(
    LPSCamHandle* out_handle,
    const LPSCamOpenConfig* cfg
) {
    if (!out_handle) return LPSCAM_ERR_INVALID_ARG;
    *out_handle = nullptr;

    uint32_t req_w = 1280u, req_h = 800u, req_fps = 60u;
    if (cfg) {
        if (cfg->struct_size < sizeof(LPSCamOpenConfig)) return LPSCAM_ERR_INVALID_ARG;
        if (cfg->width)  req_w = cfg->width;
        if (cfg->height) req_h = cfg->height;
        if (cfg->fps)    req_fps = cfg->fps;
    }

    IpcNames names = resolve_ipc_names();
    HANDLE h_pipe = connect_control_pipe(names.pipe_name, 500);
    if (h_pipe == INVALID_HANDLE_VALUE) {
        return LPSCAM_ERR_NO_SERVICE;
    }

    LPSCamPipeRequest req{};
    req.magic   = LPSCAM_PIPE_MAGIC;
    req.version = LPSCAM_PIPE_VERSION;
    req.command = LPSCAM_CMD_HELLO_VIDEO;
    req.arg0    = req_w;
    req.arg1    = req_h;
    req.arg2    = req_fps;
    req.pid     = GetCurrentProcessId();

    LPSCamPipeResponse resp{};
    // HELLO can take up to ~8 s while the service uploads firmware to a bootloader camera
    if (!pipe_transact(h_pipe, nullptr, req, resp, 10000u)) {
        CloseHandle(h_pipe);
        return LPSCAM_ERR_INTERNAL;
    }
    if (resp.status != LPSCAM_OK) {
        CloseHandle(h_pipe);
        return static_cast<LPSCamStatus>(resp.status);
    }

    auto client = std::make_shared<LPSCamClientOpaque>();
    client->h_pipe          = h_pipe; // owned by client from here on (destructor closes it)
    client->h_cancel_ev     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    client->shm_uses_global = (resp.shm_uses_global != 0u);
    if (!client->h_cancel_ev || !open_video_shm(client.get(), client->shm_uses_global, names)) {
        return LPSCAM_ERR_INTERNAL;
    }

    *out_handle = register_handle(std::move(client));
    return LPSCAM_OK;
}

LPSCAM_API void LPSCAM_CALL LPSCam_Close(LPSCamHandle handle) {
    // 1. Remove from the table first: any later call with this handle gets INVALID_ARG.
    std::shared_ptr<LPSCamClientOpaque> c = unregister_handle(handle);
    if (!c) return;

    // 2. Mark closing & cancel any in-flight overlapped pipe I/O immediately (< 1 ms)
    c->closing.store(true, std::memory_order_release);
    if (c->h_cancel_ev) {
        SetEvent(c->h_cancel_ev);
    }
    if (c->h_pipe != INVALID_HANDLE_VALUE) {
        CancelIoEx(c->h_pipe, nullptr);
    }

    // 3. Drop our reference. If no call is in flight this frees everything now (closing the
    //    pipe releases the service refcounts); otherwise the last in-flight call frees it.
    c.reset();
}

LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_ReadStereoYuy2(
    LPSCamHandle handle,
    uint8_t* left_yuy2,
    uint32_t left_bytes,
    uint8_t* right_yuy2,
    uint32_t right_bytes,
    LPSCamFrameMeta* out_meta,
    uint32_t timeout_ms
) {
    if (!handle || (!left_yuy2 && !right_yuy2)) return LPSCAM_ERR_INVALID_ARG;
    std::shared_ptr<LPSCamClientOpaque> ref = lookup_handle(handle);
    if (!ref) return LPSCAM_ERR_INVALID_ARG;
    if (ref->closing.load(std::memory_order_acquire)) return LPSCAM_ERR_NO_FRAME;

    struct Ctx { uint8_t* l; uint32_t lb; uint8_t* r; uint32_t rb; LPSCamFrameMeta* meta; } ctx{
        left_yuy2, left_bytes, right_yuy2, right_bytes, out_meta };
    return read_video(ref.get(), left_yuy2 != nullptr, right_yuy2 != nullptr, timeout_ms,
        [](LPSCamClientOpaque* c, const LPSCamVideoHeader& snap, uint64_t seq, void* p) -> LPSCamStatus {
            auto* x = static_cast<Ctx*>(p);
            const uint32_t plane_bytes = snap.width * snap.height * 2u;
            if ((x->l && x->lb < plane_bytes) || (x->r && x->rb < plane_bytes)) return LPSCAM_ERR_INVALID_ARG;
            if (x->l) std::memcpy(x->l, c->scratch_left.data(), plane_bytes);
            if (x->r) std::memcpy(x->r, c->scratch_right.data(), plane_bytes);
            fill_frame_meta(x->meta, snap, seq, snap.width, snap.width * 2u);
            return LPSCAM_OK;
        }, &ctx);
}

LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_ReadColorBgr(
    LPSCamHandle handle,
    LPSCamEye eye,
    uint8_t* dst_bgr,
    uint32_t dst_bytes,
    LPSCamFrameMeta* out_meta,
    uint32_t timeout_ms
) {
    if (!handle || !dst_bgr) return LPSCAM_ERR_INVALID_ARG;
    std::shared_ptr<LPSCamClientOpaque> ref = lookup_handle(handle);
    if (!ref) return LPSCAM_ERR_INVALID_ARG;
    if (ref->closing.load(std::memory_order_acquire)) return LPSCAM_ERR_NO_FRAME;

    const bool want_left  = (eye == LPSCAM_EYE_LEFT || eye == LPSCAM_EYE_BOTH_SBS);
    const bool want_right = (eye == LPSCAM_EYE_RIGHT || eye == LPSCAM_EYE_BOTH_SBS);
    if (!want_left && !want_right) return LPSCAM_ERR_INVALID_ARG;

    struct Ctx { LPSCamEye eye; uint8_t* dst; uint32_t dst_bytes; LPSCamFrameMeta* meta; } ctx{
        eye, dst_bgr, dst_bytes, out_meta };
    return read_video(ref.get(), want_left, want_right, timeout_ms,
        [](LPSCamClientOpaque* c, const LPSCamVideoHeader& snap, uint64_t seq, void* p) -> LPSCamStatus {
            auto* x = static_cast<Ctx*>(p);
            const uint32_t w = snap.width;
            const uint32_t h = snap.height;
            const uint32_t out_w      = (x->eye == LPSCAM_EYE_BOTH_SBS) ? (w * 2u) : w;
            const uint32_t out_stride = out_w * 3u;
            if (x->dst_bytes < out_stride * h) return LPSCAM_ERR_INVALID_ARG; // frame stays unconsumed
            if (x->eye == LPSCAM_EYE_RIGHT) {
                yuy2_to_bgr24_plane(c->scratch_right.data(), x->dst, w, h, out_stride);
            } else if (x->eye == LPSCAM_EYE_LEFT) {
                yuy2_to_bgr24_plane(c->scratch_left.data(), x->dst, w, h, out_stride);
            } else {
                yuy2_to_bgr24_plane(c->scratch_left.data(),  x->dst,          w, h, out_stride);
                yuy2_to_bgr24_plane(c->scratch_right.data(), x->dst + w * 3u, w, h, out_stride);
            }
            fill_frame_meta(x->meta, snap, seq, out_w, out_stride);
            return LPSCAM_OK;
        }, &ctx);
}

LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_SetLed(LPSCamHandle handle, uint32_t enabled) {
    if (!handle) return LPSCAM_ERR_INVALID_ARG;
    std::shared_ptr<LPSCamClientOpaque> ref = lookup_handle(handle);
    if (!ref) return LPSCAM_ERR_INVALID_ARG;
    if (ref->closing.load(std::memory_order_acquire)) return LPSCAM_ERR_NO_SERVICE;
    LPSCamClientOpaque* const c = ref.get();

    std::lock_guard<std::mutex> lk(c->pipe_mtx);
    if (c->closing.load(std::memory_order_acquire) || c->h_pipe == INVALID_HANDLE_VALUE) {
        return LPSCAM_ERR_NO_SERVICE;
    }

    LPSCamPipeRequest req{};
    req.magic   = LPSCAM_PIPE_MAGIC;
    req.version = LPSCAM_PIPE_VERSION;
    req.command = LPSCAM_CMD_SET_LED;
    req.arg0    = enabled ? 1u : 0u;
    req.pid     = GetCurrentProcessId();
    LPSCamPipeResponse resp{};
    if (!pipe_transact(c->h_pipe, c->h_cancel_ev, req, resp, 3000u, &c->pipe_owed)) return LPSCAM_ERR_NO_SERVICE;
    return static_cast<LPSCamStatus>(resp.status);
}

LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_SetVideoMode(
    LPSCamHandle handle,
    uint32_t width,
    uint32_t height,
    uint32_t fps
) {
    if (!handle) return LPSCAM_ERR_INVALID_ARG;
    std::shared_ptr<LPSCamClientOpaque> ref = lookup_handle(handle);
    if (!ref) return LPSCAM_ERR_INVALID_ARG;
    if (ref->closing.load(std::memory_order_acquire)) return LPSCAM_ERR_NO_SERVICE;
    LPSCamClientOpaque* const c = ref.get();

    std::lock_guard<std::mutex> lk(c->pipe_mtx);
    if (c->closing.load(std::memory_order_acquire) || c->h_pipe == INVALID_HANDLE_VALUE) {
        return LPSCAM_ERR_NO_SERVICE;
    }

    LPSCamPipeRequest req{};
    req.magic   = LPSCAM_PIPE_MAGIC;
    req.version = LPSCAM_PIPE_VERSION;
    req.command = LPSCAM_CMD_SET_MODE;
    req.arg0    = width;
    req.arg1    = height;
    req.arg2    = fps;
    req.pid     = GetCurrentProcessId();
    LPSCamPipeResponse resp{};
    if (!pipe_transact(c->h_pipe, c->h_cancel_ev, req, resp, 3000u, &c->pipe_owed)) return LPSCAM_ERR_NO_SERVICE;
    return static_cast<LPSCamStatus>(resp.status);
}

LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_EnableBodyTracking(LPSCamHandle handle, uint32_t enabled) {
    if (!handle) return LPSCAM_ERR_INVALID_ARG;
    std::shared_ptr<LPSCamClientOpaque> ref = lookup_handle(handle);
    if (!ref) return LPSCAM_ERR_INVALID_ARG;
    if (ref->closing.load(std::memory_order_acquire)) return LPSCAM_ERR_NO_SERVICE;
    LPSCamClientOpaque* const c = ref.get();

    std::lock_guard<std::mutex> lk(c->pipe_mtx);
    if (c->closing.load(std::memory_order_acquire) || c->h_pipe == INVALID_HANDLE_VALUE) {
        return LPSCAM_ERR_NO_SERVICE;
    }

    LPSCamPipeRequest req{};
    req.magic   = LPSCAM_PIPE_MAGIC;
    req.version = LPSCAM_PIPE_VERSION;
    req.command = LPSCAM_CMD_ENABLE_BODY;
    req.arg0    = enabled ? 1u : 0u;
    req.pid     = GetCurrentProcessId();

    LPSCamPipeResponse resp{};
    const DWORD timeout_ms = enabled ? 11000u : 4000u;
    if (!pipe_transact(c->h_pipe, c->h_cancel_ev, req, resp, timeout_ms, &c->pipe_owed)) {
        return LPSCAM_ERR_NO_SERVICE;
    }
    if (resp.status != LPSCAM_OK) return static_cast<LPSCamStatus>(resp.status);

    if (enabled) {
        if (!ensure_body_shm_open(c)) return LPSCAM_ERR_INTERNAL;
    }
    return LPSCAM_OK;
}

LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_ReadBodyFrame(
    LPSCamHandle handle,
    LPSCamBodyFrame* out_body,
    uint32_t timeout_ms
) {
    if (!handle || !out_body || out_body->struct_size < sizeof(LPSCamBodyFrame)) {
        return LPSCAM_ERR_INVALID_ARG;
    }
    std::shared_ptr<LPSCamClientOpaque> ref = lookup_handle(handle);
    if (!ref) return LPSCAM_ERR_INVALID_ARG;
    if (ref->closing.load(std::memory_order_acquire)) return LPSCAM_ERR_NO_FRAME;
    LPSCamClientOpaque* const c = ref.get();
    if (!ensure_body_shm_open(c)) return LPSCAM_ERR_NO_FRAME;

    return read_body_channel(c, &LPSCamClientOpaque::last_body_seq, BodyPayload::Slots, timeout_ms,
        [&](const LPSCamBodyHeader& snap, uint64_t seq) {
            out_body->flags               = snap.flags;
            out_body->seq                 = seq;
            out_body->timestamp_us        = snap.timestamp_us;
            out_body->source_video_seq    = snap.source_video_seq;
            out_body->tracked_mask        = snap.tracked_mask;
            out_body->active_body_clients = snap.active_body_clients;
            out_body->provider_id         = snap.provider_id;
            out_body->inference_ms        = snap.inference_ms;
            std::memcpy(out_body->bodies, c->staging_slots, LPSCAM_BODY_SLOTS_BYTES);
        });
}

LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_ReadSilhouetteMask(
    LPSCamHandle handle,
    uint8_t* dst_mask,
    uint32_t dst_bytes,
    LPSCamMaskMeta* out_meta,
    uint32_t timeout_ms
) {
    if (!handle || !dst_mask || dst_bytes < LPSCAM_MASK_BYTES) {
        return LPSCAM_ERR_INVALID_ARG;
    }
    std::shared_ptr<LPSCamClientOpaque> ref = lookup_handle(handle);
    if (!ref) return LPSCAM_ERR_INVALID_ARG;
    if (ref->closing.load(std::memory_order_acquire)) return LPSCAM_ERR_NO_FRAME;
    LPSCamClientOpaque* const c = ref.get();
    if (!ensure_body_shm_open(c)) return LPSCAM_ERR_NO_FRAME;

    return read_body_channel(c, &LPSCamClientOpaque::last_mask_seq, BodyPayload::Mask, timeout_ms,
        [&](const LPSCamBodyHeader& snap, uint64_t seq) {
            std::memcpy(dst_mask, c->staging_mask.data(), LPSCAM_MASK_BYTES);
            if (out_meta && out_meta->struct_size >= sizeof(LPSCamMaskMeta)) {
                out_meta->width            = snap.mask_width;
                out_meta->height           = snap.mask_height;
                out_meta->tracked_mask     = snap.tracked_mask;
                out_meta->provider_id      = snap.provider_id;
                out_meta->flags            = snap.flags;
                out_meta->seq              = seq;
                out_meta->timestamp_us     = snap.timestamp_us;
                out_meta->source_video_seq = snap.source_video_seq;
            }
        });
}

LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_ReadKinectBodies(
    LPSCamHandle handle,
    LPSCamKinectFrame* out_frame,
    uint32_t timeout_ms
) {
    if (!handle || !out_frame || out_frame->struct_size < sizeof(LPSCamKinectFrame)) {
        return LPSCAM_ERR_INVALID_ARG;
    }
    std::shared_ptr<LPSCamClientOpaque> ref = lookup_handle(handle);
    if (!ref) return LPSCAM_ERR_INVALID_ARG;
    if (ref->closing.load(std::memory_order_acquire)) return LPSCAM_ERR_NO_FRAME;
    LPSCamClientOpaque* const c = ref.get();
    if (!ensure_body_shm_open(c)) return LPSCAM_ERR_NO_FRAME;

    return read_body_channel(c, &LPSCamClientOpaque::last_kinect_seq, BodyPayload::Slots, timeout_ms,
        [&](const LPSCamBodyHeader& snap, uint64_t seq) {
            const uint32_t sz = out_frame->struct_size;
            std::memset(out_frame, 0, sizeof(LPSCamKinectFrame));
            out_frame->struct_size      = sz;
            // Assumed level floor, 1.05 m below the camera (Legacy20.dll get_FloorClipPlane default). Not measured.
            out_frame->flags               = LPSCAM_KINECT_FRAME_FLAG_FLOOR_ASSUMED;
            out_frame->floor_clip_plane[1] = 1.0f;
            out_frame->floor_clip_plane[3] = LPSCAM_KINECT_ASSUMED_FLOOR_DISTANCE_M;
            out_frame->seq              = seq;
            out_frame->timestamp_us     = snap.timestamp_us;
            out_frame->source_video_seq = snap.source_video_seq;
            out_frame->body_count       = LPSCAM_KINECT_BODY_COUNT;
            out_frame->provider_id      = snap.provider_id;
            out_frame->inference_ms     = snap.inference_ms;
            out_frame->body_frame_flags = snap.flags;
            uint32_t mask = 0u;
            for (uint32_t i = 0; i < LPSCAM_KINECT_BODY_COUNT; ++i) {
                LPSCamKinectBody& kb = out_frame->bodies[i];
                kb.slot = i;
                if (i >= LPSCAM_MAX_BODIES) continue;
                const LPSCamBodySlot& s = c->staging_slots[i];
                if (!s.tracked || (snap.tracked_mask & (1u << i)) == 0u) {
                    c->hand_orient[i].reset();
                    continue;
                }
                pscamera10::convert_slot_to_kinect(s, i, snap.timestamp_us, c->hand_orient[i], kb);
                mask |= 1u << i;
            }
            out_frame->tracked_mask = mask;
        });
}

} // extern "C"
