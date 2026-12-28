/*
 * LPSCamService.exe — Native PlayStation 4 Camera Multi-Client Frame Broker (C++20)
 *
 * Responsibilities (Milestone 1):
 *   - Hosts \\.\pipe\LPSCamControl (refcounted multi-client control channel)
 *   - Publishes zero-copy stereo L+R YUY2 frames to Global\LPSCamVideo ('LPV1', seqlock)
 *   - Opens OV580 WinUSB 8-URB isochronous capture ONLY while active_clients > 0
 *   - Immediately turns off front LED & releases USB handle when last client disconnects/crashes
 *   - Supports --managed (supervised by LPSCamMonitor), --console, --test-synthetic, --version
 *
 * SPDX-License-Identifier: MIT
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../include/lpscam.h"
#include "../include/lpscam_ipc.h"
#include "../common/ipc_win32.hpp"
#include "../common/winusb_ov580.hpp"

using namespace lpscam;

namespace {

constexpr const char* kServiceVersion = "LPSCamService v0.1.0";

std::atomic<bool>     g_shutdown{ false };
HANDLE                g_stop_event = nullptr;
bool                  g_synthetic_mode = false;
bool                  g_managed_mode = false;
bool                  g_shm_uses_global = false;

IpcNames              g_names;
HANDLE                g_h_map = nullptr;
uint8_t*              g_shm_base = nullptr;
LPSCamVideoHeader*    g_hdr = nullptr;
HANDLE                g_ev_video_ready = nullptr;

std::mutex            g_state_mtx;
uint32_t              g_active_clients = 0;
uint32_t              g_req_w = 1280;
uint32_t              g_req_h = 800;
uint32_t              g_req_fps = 60;
std::atomic<bool>     g_led_desired{ true };
std::atomic<bool>     g_led_dirty{ false };
std::atomic<bool>     g_mode_dirty{ false };
std::atomic<bool>     g_capture_stop{ false };
std::atomic<bool>     g_capture_active{ false };
std::atomic<uint32_t> g_device_state{ LPSCAM_STATE_READY };
std::thread           g_capture_thread;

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
    if (g_synthetic_mode) {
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

static bool init_shared_memory() {
    SecurityAttributesGuard sa_shm(SDDL_SHM_READONLY);
    SecurityAttributesGuard sa_ev(SDDL_EVENT_WAITONLY);

    bool try_global = !g_names.custom_namespace;
    if (try_global) {
        g_h_map = CreateFileMappingW(
            INVALID_HANDLE_VALUE, sa_shm.get(), PAGE_READWRITE, 0,
            LPSCAM_VIDEO_SHM_BYTES, g_names.shm_video_global.c_str()
        );
        if (g_h_map) {
            g_shm_uses_global = true;
            g_ev_video_ready = CreateEventW(sa_ev.get(), TRUE, FALSE, g_names.ev_video_global.c_str());
        }
    }
    if (!g_h_map) {
        g_shm_uses_global = false;
        g_h_map = CreateFileMappingW(
            INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0,
            LPSCAM_VIDEO_SHM_BYTES, g_names.shm_video_local.c_str()
        );
        if (!g_h_map) return false;
        g_ev_video_ready = CreateEventW(nullptr, TRUE, FALSE, g_names.ev_video_local.c_str());
    }
    if (!g_ev_video_ready) {
        CloseHandle(g_h_map);
        g_h_map = nullptr;
        return false;
    }

    g_shm_base = reinterpret_cast<uint8_t*>(
        MapViewOfFile(g_h_map, FILE_MAP_ALL_ACCESS, 0, 0, LPSCAM_VIDEO_SHM_BYTES)
    );
    if (!g_shm_base) {
        CloseHandle(g_ev_video_ready);
        CloseHandle(g_h_map);
        g_ev_video_ready = nullptr;
        g_h_map = nullptr;
        return false;
    }

    std::memset(g_shm_base, 0, LPSCAM_VIDEO_HEADER_SIZE);
    g_hdr = reinterpret_cast<LPSCamVideoHeader*>(g_shm_base);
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
    return true;
}

static void cleanup_shared_memory() {
    if (g_shm_base) {
        UnmapViewOfFile(g_shm_base);
        g_shm_base = nullptr;
        g_hdr = nullptr;
    }
    if (g_ev_video_ready) {
        CloseHandle(g_ev_video_ready);
        g_ev_video_ready = nullptr;
    }
    if (g_h_map) {
        CloseHandle(g_h_map);
        g_h_map = nullptr;
    }
}

// ============================================================================
// Synthetic Stereo YUY2 Generator (CI & Multi-Client Tests Without USB)
// ============================================================================
static void fill_synthetic_yuy2_eye(uint8_t* dst, uint32_t w, uint32_t h, uint32_t frame_idx, bool is_right) {
    // Distinct deterministic YUY2 patterns for Left (cool blue/cyan) and Right (warm green/amber)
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

    while (!g_capture_stop.load() && !g_shutdown.load()) {
        uint32_t w, h, fps, clients;
        {
            std::lock_guard<std::mutex> lk(g_state_mtx);
            IspGeometry g = find_isp_geometry(g_req_w, g_req_h, g_req_fps);
            w = g.eye_w;
            h = g.eye_h;
            fps = g.fps;
            clients = g_active_clients;
        }

        uint8_t* left_dst  = g_shm_base + LPSCAM_VIDEO_LEFT_OFFSET;
        uint8_t* right_dst = g_shm_base + LPSCAM_VIDEO_RIGHT_OFFSET;

        ResetEvent(g_ev_video_ready);
        uint64_t next_seq = g_hdr->seq + 1u;
        if ((next_seq & 1u) == 0u) ++next_seq; // odd = writing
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

        ++frame_idx;
        DWORD sleep_ms = fps > 0 ? static_cast<DWORD>((std::max)(8u, 1000u / (std::min)(fps, 60u))) : 16u;
        Sleep(sleep_ms);
    }

    g_capture_active.store(false);
    g_device_state.store(LPSCAM_STATE_READY);
    publish_metadata_only(LPSCAM_STATE_READY, 0, false);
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
        write_u16_le(probe + 0, 0x0001u); // bmHint: keep interval
        probe[2] = 1u;                    // bFormatIndex = YUY2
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
            return false;
        }
        apply_isp_defaults();
        geom = g;
        return true;
    }

    bool open(uint32_t w, uint32_t h, uint32_t fps) {
        auto& api = WinUsbApi::instance();
        if (!api.available || !api.GetAssociatedInterface || !api.SetCurrentAlternateSetting ||
            !api.RegisterIsochBuffer || !api.ReadIsochPipeAsap || !api.GetOverlappedResult) {
            return false;
        }

        auto stream_devs = find_ps4_winusb_paths(false, true);
        if (stream_devs.empty()) {
            if (!upload_firmware_to_bootloader_once(5500u)) return false;
            stream_devs = find_ps4_winusb_paths(false, true);
            if (stream_devs.empty()) return false;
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
        if (h_file == INVALID_HANDLE_VALUE) return false;

        if (!api.Initialize(h_file, &h_vc)) {
            close();
            return false;
        }
        if (!api.GetAssociatedInterface(h_vc, 0u, &h_vs)) {
            close();
            return false;
        }

        ULONG ctrl_timeout = 2000u;
        if (api.SetPipePolicy) {
            api.SetPipePolicy(h_vc, 0x00u, PIPE_TRANSFER_TIMEOUT_POLICY, sizeof(ctrl_timeout), &ctrl_timeout);
            api.SetPipePolicy(h_vs, 0x00u, PIPE_TRANSFER_TIMEOUT_POLICY, sizeof(ctrl_timeout), &ctrl_timeout);
        }

        if (!api.SetCurrentAlternateSetting(h_vs, 1u)) {
            close();
            return false;
        }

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
            // Fallback to 640x400@60 if 1280x800 fails on USB bandwidth
            if (!bring_up_isp(find_isp_geometry(640, 400, 60))) {
                close();
                return false;
            }
        }
        set_led(g_led_desired.load());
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
        if (h_vs) {
            api.Free(h_vs);
            h_vs = nullptr;
        }
        if (h_vc) {
            api.Free(h_vc);
            h_vc = nullptr;
        }
        if (h_file != INVALID_HANDLE_VALUE) {
            CloseHandle(h_file);
            h_file = INVALID_HANDLE_VALUE;
        }
    }
};

static void publish_ov580_frame_to_shm(const uint8_t* raw_buf, const IspGeometry& g, uint32_t pts) {
    const uint32_t row_bytes  = g.row_bytes();
    const uint32_t band_bytes = g.band_bytes();
    const uint32_t l_off      = g.left_off();
    const uint32_t r_off      = g.right_off();

    uint8_t* left_dst  = g_shm_base + LPSCAM_VIDEO_LEFT_OFFSET;
    uint8_t* right_dst = g_shm_base + LPSCAM_VIDEO_RIGHT_OFFSET;

    uint32_t clients = 0;
    {
        std::lock_guard<std::mutex> lk(g_state_mtx);
        clients = g_active_clients;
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
    g_hdr->timestamp_us   = monotonic_us();
    g_hdr->device_state   = LPSCAM_STATE_STREAMING;
    g_hdr->active_clients = clients;
    g_hdr->flags          = g_led_desired.load() ? LPSCAM_VIDEO_FLAG_LED_ON : 0u;

    MemoryBarrier();
    InterlockedExchange64(reinterpret_cast<volatile LONG64*>(&g_hdr->seq), static_cast<LONG64>(next_seq + 1u));
    SetEvent(g_ev_video_ready);
}

static void run_real_ov580_capture_loop() {
    auto& api = WinUsbApi::instance();

    while (!g_capture_stop.load() && !g_shutdown.load()) {
        uint32_t req_w, req_h, req_fps;
        {
            std::lock_guard<std::mutex> lk(g_state_mtx);
            req_w = g_req_w;
            req_h = g_req_h;
            req_fps = g_req_fps;
        }
        g_mode_dirty.store(false);
        g_led_dirty.store(false);

        Ov580Session sess;
        if (!sess.open(req_w, req_h, req_fps)) {
            g_capture_active.store(false);
            uint32_t st = probe_current_device_state();
            g_device_state.store(st);
            publish_metadata_only(st, g_active_clients, false);
            for (int i = 0; i < 10 && !g_capture_stop.load() && !g_shutdown.load(); ++i) Sleep(50);
            continue;
        }

        g_capture_active.store(true);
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

        const uint32_t frame_cap = sess.geom.frame_bytes();
        const uint32_t min_valid = sess.geom.eye_h * sess.geom.row_bytes();
        std::vector<uint8_t> frame_buf(frame_cap + 65536u, 0);
        size_t frame_pos = 0;
        int last_fid = -1;
        uint32_t cur_pts = 0;
        uint32_t cur_urb = 0;
        uint32_t consecutive_err = 0;

        while (reg_ok && !g_capture_stop.load() && !g_shutdown.load() && !g_mode_dirty.load()) {
            if (g_led_dirty.exchange(false)) {
                sess.set_led(g_led_desired.load());
            }

            DWORD w_res = WaitForSingleObject(evs[cur_urb], 400);
            if (w_res == WAIT_TIMEOUT) {
                if (++consecutive_err >= 5u) break;
                continue;
            }
            if (w_res != WAIT_OBJECT_0) break;

            DWORD bytes_ret = 0;
            if (!api.GetOverlappedResult(sess.h_vs, &ovls[cur_urb], &bytes_ret, FALSE)) {
                if (++consecutive_err >= 8u) break;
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
                        if (last_fid != -1 && fid != last_fid) {
                            if (frame_pos >= min_valid) {
                                publish_ov580_frame_to_shm(frame_buf.data(), sess.geom, cur_pts);
                            }
                            frame_pos = 0;
                        }
                        last_fid = fid;
                        cur_pts = pts;
                    }
                    size_t payload_len = plen - hdr_len;
                    if (payload_len > 0 && frame_pos + payload_len <= frame_buf.size()) {
                        std::memcpy(frame_buf.data() + frame_pos, pkt + hdr_len, payload_len);
                        frame_pos += payload_len;
                    }
                }
            }

            // Re-submit URB immediately to maintain smooth 8-URB ring
            ResetEvent(evs[cur_urb]);
            BOOL ok_resub = api.ReadIsochPipeAsap(
                isoch_handles[cur_urb], 0u, xfer_bytes, TRUE,
                ISO_PACKETS_PER_TRANSFER, pkt_descs[cur_urb].data(), &ovls[cur_urb]
            );
            if (!ok_resub && GetLastError() != ERROR_IO_PENDING) {
                break;
            }
            cur_urb = (cur_urb + 1u) % ISO_NUM_TRANSFERS;
        }

        // Clean abort & unregister before freeing session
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
    }

    uint32_t st = probe_current_device_state();
    g_device_state.store(st);
    publish_metadata_only(st, 0, false);
}

static void start_capture_locked() {
    if (g_capture_thread.joinable()) return;
    g_capture_stop.store(false);
    g_capture_thread = std::thread([]() {
        if (g_synthetic_mode) {
            run_synthetic_capture_loop();
        } else {
            run_real_ov580_capture_loop();
        }
    });
}

static void stop_capture_unlocked() {
    g_capture_stop.store(true);
    std::thread to_join;
    {
        std::lock_guard<std::mutex> lk(g_state_mtx);
        if (g_capture_thread.joinable()) {
            to_join = std::move(g_capture_thread);
        }
    }
    if (to_join.joinable()) {
        to_join.join();
    }
}

// ============================================================================
// Named Pipe Client Handler (Refcount & Crash Auto-Release)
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
        if (wr != WAIT_OBJECT_0 || !GetOverlappedResult(h_pipe, &ovl, &sent, FALSE)) {
            CancelIoEx(h_pipe, &ovl);
            CloseHandle(ovl.hEvent);
            return false;
        }
    }
    CloseHandle(ovl.hEvent);
    return sent == len;
}

static void handle_pipe_client(HANDLE h_pipe) {
    bool is_video_client = false;

    while (!g_shutdown.load()) {
        LPSCamPipeRequest req{};
        if (!pipe_read_overlapped(h_pipe, &req, sizeof(req))) {
            break; // Client closed or crashed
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
                    bool need_wait_ready = false;
                    {
                        std::lock_guard<std::mutex> lk(g_state_mtx);
                        if (!is_video_client) {
                            is_video_client = true;
                            ++g_active_clients;
                            if (g_active_clients == 1u) {
                                IspGeometry g = find_isp_geometry(req.arg0, req.arg1, req.arg2);
                                g_req_w   = g.eye_w;
                                g_req_h   = g.eye_h;
                                g_req_fps = g.fps;
                                g_led_desired.store(true);
                                start_capture_locked();
                                need_wait_ready = true;
                            }
                        }
                    }
                    if (need_wait_ready) {
                        // Brief wait so device_state reflects live capture or NO_DEVICE quickly
                        ULONGLONG dl = GetTickCount64() + 1200u;
                        while (!g_capture_active.load() && GetTickCount64() < dl && !g_shutdown.load()) {
                            Sleep(25);
                        }
                    }
                    uint32_t st = probe_current_device_state();
                    if (!g_capture_active.load() && st != LPSCAM_STATE_STREAMING && !g_synthetic_mode) {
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
                    g_req_w   = g.eye_w;
                    g_req_h   = g.eye_h;
                    g_req_fps = g.fps;
                    g_mode_dirty.store(true);
                    resp.status = LPSCAM_OK;
                    break;
                }
                case LPSCAM_CMD_ENABLE_BODY: {
                    resp.status = LPSCAM_ERR_UNSUPPORTED;
                    break;
                }
                default:
                    resp.status = LPSCAM_ERR_INVALID_ARG;
                    break;
            }
        }

        {
            std::lock_guard<std::mutex> lk(g_state_mtx);
            resp.active_clients = g_active_clients;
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

    if (is_video_client) {
        bool should_stop_capture = false;
        {
            std::lock_guard<std::mutex> lk(g_state_mtx);
            if (g_active_clients > 0u) --g_active_clients;
            if (g_hdr) g_hdr->active_clients = g_active_clients;
            should_stop_capture = (g_active_clients == 0u);
        }
        if (should_stop_capture) {
            stop_capture_unlocked();
        }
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
        } else if (arg == L"--test-synthetic") {
            g_synthetic_mode = true;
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

    if (!init_shared_memory()) {
        std::fprintf(stderr, "[LPSCamService] Failed to initialize shared memory (err=%lu)\n", GetLastError());
        CloseHandle(g_stop_event);
        return 2;
    }

    SecurityAttributesGuard sa_pipe(SDDL_PIPE_RW);

    while (!g_shutdown.load()) {
        HANDLE h_pipe = CreateNamedPipeW(
            g_names.pipe_name.c_str(),
            PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED,
            PIPE_TYPE_MESSAGE | PIPE_READMODE_MESSAGE | PIPE_WAIT,
            PIPE_UNLIMITED_INSTANCES,
            4096,
            4096,
            0,
            g_names.custom_namespace ? nullptr : sa_pipe.get()
        );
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
                    g_shutdown.store(true);
                }
            }
        }
        if (ovl.hEvent) CloseHandle(ovl.hEvent);

        if (connected && !g_shutdown.load()) {
            std::thread(handle_pipe_client, h_pipe).detach();
        } else {
            CloseHandle(h_pipe);
        }
    }

    stop_capture_unlocked();
    cleanup_shared_memory();
    CloseHandle(g_stop_event);
    return 0;
}
