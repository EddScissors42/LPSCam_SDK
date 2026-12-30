"""
LPSCam SDK — Standalone PlayStation 4 Camera (OV580 + Dual OV9713) WinUSB SDK.
Pure UI-free Python package (zero PySide6, MediaPipe, or game-hook dependencies).
"""
from .constants import (
    DEFAULT_EYE,
    DEFAULT_ISP_GEOMETRY,
    EYE_BOTH_SBS,
    EYE_LEFT,
    EYE_RIGHT,
    FIRMWARE_FILENAME,
    FIRMWARE_SHA1,
    FIRMWARE_SHA256,
    FIRMWARE_SIZE,
    ISP_GEOMETRIES,
    PID_BOOTLOADER,
    PID_STREAM_FINAL,
    PID_STREAM_LEGACY,
    PS4_ALL_PIDS,
    PS4_DEVICE_INTERFACE_GUID,
    PS4_STREAM_PIDS,
    USB_DEVICE_INTERFACE_GUID,
    VID_OMNIVISION,
    IspGeometry,
    find_isp_geometry,
)
from .diag import LogSink, ps4_log, set_log_sink
from .driver_installer import COMPATIBLE_INF_FILENAMES, OWN_INF_FILENAME, PS4DriverInstaller
from .firmware_manager import PS4FirmwareManager
from .frame_streamer import PS4CameraBackend, demux_stereo_frame_yuy2, depacketize_uvc_packet, yuy2_to_bgr
from .platform_utils import APP_DIR_NAME, DATA_DIR_ENV, get_app_data_dir, get_logs_dir, hidden_subprocess_kwargs, open_in_shell
from .service_client import (
    AutoPS4CameraBackend,
    LPSCamServiceBackend,
    client_api_version,
    create_camera_backend,
    find_lpscam_dll,
    query_service_status,
)
from .usb_device import PS4UsbDevice
from .winusb_bindings import (
    enumerate_interface_paths,
    enumerate_present_device_ids,
    find_ps4_device_paths,
    get_winusb_api,
)

__all__ = [
    "APP_DIR_NAME",
    "AutoPS4CameraBackend",
    "COMPATIBLE_INF_FILENAMES",
    "DATA_DIR_ENV",
    "DEFAULT_EYE",
    "DEFAULT_ISP_GEOMETRY",
    "EYE_BOTH_SBS",
    "EYE_LEFT",
    "EYE_RIGHT",
    "FIRMWARE_FILENAME",
    "FIRMWARE_SHA1",
    "FIRMWARE_SHA256",
    "FIRMWARE_SIZE",
    "ISP_GEOMETRIES",
    "IspGeometry",
    "LPSCamServiceBackend",
    "LogSink",
    "OWN_INF_FILENAME",
    "PID_BOOTLOADER",
    "PID_STREAM_FINAL",
    "PID_STREAM_LEGACY",
    "PS4CameraBackend",
    "PS4DriverInstaller",
    "PS4FirmwareManager",
    "PS4UsbDevice",
    "PS4_ALL_PIDS",
    "PS4_DEVICE_INTERFACE_GUID",
    "PS4_STREAM_PIDS",
    "USB_DEVICE_INTERFACE_GUID",
    "VID_OMNIVISION",
    "client_api_version",
    "create_camera_backend",
    "demux_stereo_frame_yuy2",
    "depacketize_uvc_packet",
    "enumerate_interface_paths",
    "enumerate_present_device_ids",
    "find_isp_geometry",
    "find_lpscam_dll",
    "find_ps4_device_paths",
    "get_app_data_dir",
    "get_logs_dir",
    "get_winusb_api",
    "hidden_subprocess_kwargs",
    "open_in_shell",
    "ps4_log",
    "query_service_status",
    "set_log_sink",
    "yuy2_to_bgr",
]
