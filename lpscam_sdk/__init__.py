"""
LPSCam SDK — Native PlayStation 4 Camera (OV580) WinUSB Driver & Stereo Streaming SDK.

Pure Python/WinUSB SDK (zero Qt/UI, MediaPipe, or game-hook dependencies):
- `PS4DriverInstaller`: Inspect, sign/install, repair, and cleanly uninstall WinUSB INF package.
- `PS4FirmwareManager`: Locate, download, verify (SHA-1/SHA-256), cache, and upload OV580 firmware.
- `PS4UsbDevice`: Hardware probe, VC/VS interface management, UVC Probe/Commit, ISP controls & front LED.
- `PS4CameraBackend`: 8-URB asynchronous WinUSB isochronous streamer & dual-eye YUY2/BGR demultiplexer.
"""
from .constants import (
    VID_OMNIVISION,
    PID_BOOTLOADER,
    PID_STREAM_LEGACY,
    PID_STREAM_FINAL,
    PS4_DEVICE_INTERFACE_GUID,
    USB_DEVICE_INTERFACE_GUID,
    FIRMWARE_FILENAME,
    FIRMWARE_SIZE,
    FIRMWARE_SHA1,
    FIRMWARE_SHA256,
    EYE_RIGHT,
    EYE_LEFT,
    EYE_BOTH_SBS,
    DEFAULT_EYE,
    IspGeometry,
    ISP_GEOMETRIES,
    DEFAULT_ISP_GEOMETRY,
    find_isp_geometry,
)
from .diag import ps4_log, set_log_sink
from .driver_installer import PS4DriverInstaller
from .firmware_manager import PS4FirmwareManager
from .frame_streamer import (
    PS4CameraBackend,
    depacketize_uvc_packet,
    demux_stereo_frame_yuy2,
    yuy2_to_bgr,
)
from .platform_utils import (
    get_app_data_dir,
    get_logs_dir,
    hidden_subprocess_kwargs,
    open_in_shell,
)
from .usb_device import PS4UsbDevice
from .winusb_bindings import (
    enumerate_interface_paths,
    enumerate_present_device_ids,
    find_ps4_device_paths,
    get_winusb_api,
)

__all__ = [
    "VID_OMNIVISION",
    "PID_BOOTLOADER",
    "PID_STREAM_LEGACY",
    "PID_STREAM_FINAL",
    "PS4_DEVICE_INTERFACE_GUID",
    "USB_DEVICE_INTERFACE_GUID",
    "FIRMWARE_FILENAME",
    "FIRMWARE_SIZE",
    "FIRMWARE_SHA1",
    "FIRMWARE_SHA256",
    "EYE_RIGHT",
    "EYE_LEFT",
    "EYE_BOTH_SBS",
    "DEFAULT_EYE",
    "IspGeometry",
    "ISP_GEOMETRIES",
    "DEFAULT_ISP_GEOMETRY",
    "find_isp_geometry",
    "ps4_log",
    "set_log_sink",
    "get_app_data_dir",
    "get_logs_dir",
    "hidden_subprocess_kwargs",
    "open_in_shell",
    "get_winusb_api",
    "enumerate_present_device_ids",
    "enumerate_interface_paths",
    "find_ps4_device_paths",
    "PS4FirmwareManager",
    "PS4UsbDevice",
    "PS4CameraBackend",
    "depacketize_uvc_packet",
    "demux_stereo_frame_yuy2",
    "yuy2_to_bgr",
    "PS4DriverInstaller",
]
