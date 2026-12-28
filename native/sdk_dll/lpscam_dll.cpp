/*
 * LPSCam.dll — Native C Client Library for LPSCamService (API v2)
 *
 * Connects to \\.\pipe\LPSCamControl (overlapped, cancel-safe, timeout-bounded)
 * and maps Global\LPSCamVideo ('LPV1') and Global\LPSCamBody ('LPB1') read-only
 * with lock-free atomic acquire seqlock verification.
 *
 * Thread-safety & Shutdown Guarantees:
 *   - All pipe transactions are serialized via pipe_mtx and use FILE_FLAG_OVERLAPPED
 *     with bounded timeouts plus a dedicated cancellation event (h_cancel_ev).
 *   - LPSCamHandle is an opaque, never-reused id into a process-wide handle table of
 *     std::shared_ptr<LPSCamClientOpaque>. Every API call takes a strong reference for its
 *     whole duration, so a stale or already-closed handle returns LPSCAM_ERR_INVALID_ARG
 *     instead of touching freed memory.
 *   - LPSCam_Close() removes the handle from the table, signals h_cancel_ev + CancelIoEx(h_pipe)
 *     and drops its reference. Views, events and the pipe are released by the destructor, which
 *     runs only after the last in-flight call on that handle has returned (zero UAF / deadlock).
 *
 * SPDX-License-Identifier: MIT
 */
#define LPSCAM_BUILDING_DLL
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "../include/lpscam.h"
#include "../include/lpscam_ipc.h"
#include "../common/ipc_win32.hpp"

using namespace lpscam;

struct LPSCamClientOpaque {
    HANDLE                   h_pipe          = INVALID_HANDLE_VALUE;
    HANDLE                   h_cancel_ev     = nullptr;
    bool                     shm_uses_global = false;

    std::atomic<bool>        closing{ false };
    std::mutex               pipe_mtx;
    std::mutex               body_open_mtx;

    // Video SHM ('LPV1')
    HANDLE                   h_map           = nullptr;
    const uint8_t*           shm_base        = nullptr;
    const LPSCamVideoHeader* hdr             = nullptr;
    HANDLE                   h_ev            = nullptr;
    uint64_t                 last_seq        = 0;

    // Body SHM ('LPB1')
    HANDLE                   h_body_map      = nullptr;
    const uint8_t*           body_base       = nullptr;
    const LPSCamBodyHeader*  body_hdr        = nullptr;
    HANDLE                   h_body_ev       = nullptr;
    uint64_t                 last_body_seq   = 0;
    uint64_t                 last_mask_seq   = 0;

    std::vector<uint8_t>     scratch_left;
    std::vector<uint8_t>     scratch_right;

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

static void yuy2_to_bgr24_plane(const uint8_t* src, uint8_t* dst, uint32_t w, uint32_t h, uint32_t dst_stride) {
    const uint32_t src_row_bytes = w * 2u;
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* s = src + static_cast<size_t>(y) * src_row_bytes;
        uint8_t* d = dst + static_cast<size_t>(y) * dst_stride;
        for (uint32_t x = 0; x + 1u < w; x += 2u) {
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
    HANDLE h = CreateFileW(
        pipe_name.c_str(),
        LPSCAM_PIPE_CLIENT_ACCESS,
        0,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_OVERLAPPED,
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
                FILE_FLAG_OVERLAPPED,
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
            // Wait for kernel to release our stack OVERLAPPED before returning
            DWORD dummy = 0;
            GetOverlappedResult(h_pipe, &ovl, &dummy, TRUE);
            CloseHandle(ovl.hEvent);
            return false;
        }
        if (!GetOverlappedResult(h_pipe, &ovl, &xfer, FALSE)) {
            CloseHandle(ovl.hEvent);
            return false;
        }
    }

    CloseHandle(ovl.hEvent);
    return xfer == len;
}

static bool pipe_transact(
    HANDLE h_pipe,
    HANDLE h_cancel,
    const LPSCamPipeRequest& req,
    LPSCamPipeResponse& resp,
    DWORD timeout_ms = 4000u
) {
    if (!pipe_io_overlapped(h_pipe, h_cancel, true, const_cast<LPSCamPipeRequest*>(&req), sizeof(req), timeout_ms)) {
        return false;
    }
    if (!pipe_io_overlapped(h_pipe, h_cancel, false, &resp, sizeof(resp), timeout_ms)) {
        return false;
    }
    return resp.magic == LPSCAM_PIPE_MAGIC && resp.version == LPSCAM_PIPE_VERSION;
}

static bool open_video_shm(LPSCamClientOpaque* c, bool prefer_global, const IpcNames& names) {
    auto try_open = [&](const std::wstring& map_name, const std::wstring& ev_name) -> bool {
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
        return true;
    };

    if (prefer_global && try_open(names.shm_video_global, names.ev_video_global)) return true;
    if (try_open(names.shm_video_local, names.ev_video_local)) return true;
    if (!prefer_global && try_open(names.shm_video_global, names.ev_video_global)) return true;
    return false;
}

static bool ensure_body_shm_open(LPSCamClientOpaque* c) {
    if (c->body_hdr) return true;
    std::lock_guard<std::mutex> lk(c->body_open_mtx);
    if (c->body_hdr) return true;
    if (c->closing.load(std::memory_order_acquire)) return false;

    IpcNames names = resolve_ipc_names();
    auto try_open = [&](const std::wstring& map_name, const std::wstring& ev_name) -> bool {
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
        return true;
    };

    if (c->shm_uses_global && try_open(names.shm_body_global, names.ev_body_global)) return true;
    if (try_open(names.shm_body_local, names.ev_body_local)) return true;
    if (!c->shm_uses_global && try_open(names.shm_body_global, names.ev_body_global)) return true;
    return false;
}

static LPSCamStatus read_seqlock_yuy2_internal(
    LPSCamClientOpaque* c,
    uint8_t* left_dst,
    uint32_t left_cap,
    uint8_t* right_dst,
    uint32_t right_cap,
    LPSCamFrameMeta* out_meta,
    uint32_t timeout_ms
) {
    if (!c || !c->hdr) return LPSCAM_ERR_INVALID_ARG;

    const ULONGLONG deadline = GetTickCount64() + timeout_ms;
    while (!c->closing.load(std::memory_order_acquire)) {
        uint64_t seq1 = __atomic_load_n(&c->hdr->seq, __ATOMIC_ACQUIRE);

        if (seq1 != 0u && (seq1 & 1u) == 0u && seq1 != c->last_seq) {
            LPSCamVideoHeader snap = *c->hdr;
            const uint32_t w = snap.width;
            const uint32_t h = snap.height;
            if (w == 0u || h == 0u || w > LPSCAM_MAX_WIDTH || h > LPSCAM_MAX_HEIGHT) {
                return LPSCAM_ERR_INTERNAL;
            }
            const uint32_t plane_bytes = w * h * 2u;
            if ((left_dst && left_cap < plane_bytes) || (right_dst && right_cap < plane_bytes)) {
                return LPSCAM_ERR_INVALID_ARG;
            }

            if (left_dst) {
                std::memcpy(left_dst, c->shm_base + snap.left_offset, plane_bytes);
            }
            if (right_dst) {
                std::memcpy(right_dst, c->shm_base + snap.right_offset, plane_bytes);
            }

            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            uint64_t seq2 = __atomic_load_n(&c->hdr->seq, __ATOMIC_ACQUIRE);
            if (seq1 == seq2) {
                c->last_seq = seq2;
                if (out_meta && out_meta->struct_size >= sizeof(LPSCamFrameMeta)) {
                    out_meta->width        = w;
                    out_meta->height       = h;
                    out_meta->stride_bytes = w * 2u;
                    out_meta->fps          = snap.fps;
                    out_meta->uvc_pts      = snap.uvc_pts;
                    out_meta->flags        = snap.flags;
                    out_meta->seq          = seq2;
                    out_meta->timestamp_us = snap.timestamp_us;
                }
                return LPSCAM_OK;
            }
            continue;
        }

        const ULONGLONG now = GetTickCount64();
        if (timeout_ms == 0u || now >= deadline) {
            return LPSCAM_ERR_NO_FRAME;
        }
        const DWORD rem = static_cast<DWORD>((std::min)(static_cast<ULONGLONG>(2u), deadline - now));
        Sleep(rem > 0u ? rem : 1u);
    }
    return LPSCAM_ERR_NO_FRAME;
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
    LPSCamClientOpaque* const c = ref.get();
    return read_seqlock_yuy2_internal(c, left_yuy2, left_bytes, right_yuy2, right_bytes, out_meta, timeout_ms);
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
    LPSCamClientOpaque* const c = ref.get();

    const bool want_left  = (eye == LPSCAM_EYE_LEFT || eye == LPSCAM_EYE_BOTH_SBS);
    const bool want_right = (eye == LPSCAM_EYE_RIGHT || eye == LPSCAM_EYE_BOTH_SBS);
    if (!want_left && !want_right) return LPSCAM_ERR_INVALID_ARG;

    if (want_left && c->scratch_left.size() < LPSCAM_MAX_EYE_YUY2_BYTES) {
        c->scratch_left.resize(LPSCAM_MAX_EYE_YUY2_BYTES);
    }
    if (want_right && c->scratch_right.size() < LPSCAM_MAX_EYE_YUY2_BYTES) {
        c->scratch_right.resize(LPSCAM_MAX_EYE_YUY2_BYTES);
    }

    LPSCamFrameMeta meta{};
    meta.struct_size = sizeof(meta);
    LPSCamStatus rc = read_seqlock_yuy2_internal(
        c,
        want_left  ? c->scratch_left.data()  : nullptr,
        want_left  ? static_cast<uint32_t>(c->scratch_left.size())  : 0u,
        want_right ? c->scratch_right.data() : nullptr,
        want_right ? static_cast<uint32_t>(c->scratch_right.size()) : 0u,
        &meta,
        timeout_ms
    );
    if (rc != LPSCAM_OK) return rc;

    const uint32_t out_w      = (eye == LPSCAM_EYE_BOTH_SBS) ? (meta.width * 2u) : meta.width;
    const uint32_t out_stride = out_w * 3u;
    const uint32_t need_bytes = out_stride * meta.height;
    if (dst_bytes < need_bytes) return LPSCAM_ERR_INVALID_ARG;

    if (eye == LPSCAM_EYE_RIGHT) {
        yuy2_to_bgr24_plane(c->scratch_right.data(), dst_bgr, meta.width, meta.height, out_stride);
    } else if (eye == LPSCAM_EYE_LEFT) {
        yuy2_to_bgr24_plane(c->scratch_left.data(), dst_bgr, meta.width, meta.height, out_stride);
    } else {
        yuy2_to_bgr24_plane(c->scratch_left.data(),  dst_bgr,                     meta.width, meta.height, out_stride);
        yuy2_to_bgr24_plane(c->scratch_right.data(), dst_bgr + (meta.width * 3u), meta.width, meta.height, out_stride);
    }

    if (out_meta && out_meta->struct_size >= sizeof(LPSCamFrameMeta)) {
        *out_meta = meta;
        out_meta->width        = out_w;
        out_meta->stride_bytes = out_stride;
    }
    return LPSCAM_OK;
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
    if (!pipe_transact(c->h_pipe, c->h_cancel_ev, req, resp, 3000u)) return LPSCAM_ERR_NO_SERVICE;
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
    if (!pipe_transact(c->h_pipe, c->h_cancel_ev, req, resp, 3000u)) return LPSCAM_ERR_NO_SERVICE;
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
    if (!pipe_transact(c->h_pipe, c->h_cancel_ev, req, resp, timeout_ms)) {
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

    const ULONGLONG deadline = GetTickCount64() + timeout_ms;
    while (!c->closing.load(std::memory_order_acquire)) {
        uint64_t seq1 = __atomic_load_n(&c->body_hdr->seq, __ATOMIC_ACQUIRE);

        if (seq1 != 0u && (seq1 & 1u) == 0u && seq1 != c->last_body_seq) {
            LPSCamBodyHeader snap = *c->body_hdr;
            if (snap.provider_id == LPSCAM_PROVIDER_NONE) {
                // Idle state published by the service: consume this seq and fall through to
                // the timeout / sleep path instead of returning immediately (no busy-spin).
                c->last_body_seq = seq1;
            } else {
                const uint32_t sz = out_body->struct_size;
                out_body->struct_size         = sz;
                out_body->flags               = snap.flags;
                out_body->seq                 = seq1;
                out_body->timestamp_us        = snap.timestamp_us;
                out_body->source_video_seq    = snap.source_video_seq;
                out_body->tracked_mask        = snap.tracked_mask;
                out_body->active_body_clients = snap.active_body_clients;
                out_body->provider_id         = snap.provider_id;
                out_body->inference_ms        = snap.inference_ms;
                std::memcpy(out_body->bodies, c->body_base + LPSCAM_BODY_SLOTS_OFFSET, LPSCAM_BODY_SLOTS_BYTES);

                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                uint64_t seq2 = __atomic_load_n(&c->body_hdr->seq, __ATOMIC_ACQUIRE);
                if (seq1 == seq2) {
                    c->last_body_seq = seq2;
                    return LPSCAM_OK;
                }
                continue;
            }
        }

        const ULONGLONG now = GetTickCount64();
        if (timeout_ms == 0u || now >= deadline) {
            return LPSCAM_ERR_NO_FRAME;
        }
        const DWORD rem = static_cast<DWORD>((std::min)(static_cast<ULONGLONG>(2u), deadline - now));
        Sleep(rem > 0u ? rem : 1u);
    }
    return LPSCAM_ERR_NO_FRAME;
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

    const ULONGLONG deadline = GetTickCount64() + timeout_ms;
    while (!c->closing.load(std::memory_order_acquire)) {
        uint64_t seq1 = __atomic_load_n(&c->body_hdr->seq, __ATOMIC_ACQUIRE);

        if (seq1 != 0u && (seq1 & 1u) == 0u && seq1 != c->last_mask_seq) {
            LPSCamBodyHeader snap = *c->body_hdr;
            if (snap.provider_id == LPSCAM_PROVIDER_NONE) {
                // Idle state published by the service: consume this seq and fall through to
                // the timeout / sleep path instead of returning immediately (no busy-spin).
                c->last_mask_seq = seq1;
            } else {
                std::memcpy(dst_mask, c->body_base + LPSCAM_BODY_MASK_OFFSET, LPSCAM_MASK_BYTES);

                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                uint64_t seq2 = __atomic_load_n(&c->body_hdr->seq, __ATOMIC_ACQUIRE);
                if (seq1 == seq2) {
                    c->last_mask_seq = seq2;
                    if (out_meta && out_meta->struct_size >= sizeof(LPSCamMaskMeta)) {
                        out_meta->width            = snap.mask_width;
                        out_meta->height           = snap.mask_height;
                        out_meta->tracked_mask     = snap.tracked_mask;
                        out_meta->provider_id      = snap.provider_id;
                        out_meta->flags            = snap.flags;
                        out_meta->seq              = seq2;
                        out_meta->timestamp_us     = snap.timestamp_us;
                        out_meta->source_video_seq = snap.source_video_seq;
                    }
                    return LPSCAM_OK;
                }
                continue;
            }
        }

        const ULONGLONG now = GetTickCount64();
        if (timeout_ms == 0u || now >= deadline) {
            return LPSCAM_ERR_NO_FRAME;
        }
        const DWORD rem = static_cast<DWORD>((std::min)(static_cast<ULONGLONG>(2u), deadline - now));
        Sleep(rem > 0u ? rem : 1u);
    }
    return LPSCAM_ERR_NO_FRAME;
}

} // extern "C"
