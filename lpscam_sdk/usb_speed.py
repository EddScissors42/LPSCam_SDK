"""
Read-only USB link speed of the PlayStation 4 Camera (USB 3.0 SuperSpeed vs USB 2.0).

Asks the hub the camera hangs from, so the camera is never opened and no administrator rights are needed.
IOCTL_USB_GET_NODE_CONNECTION_INFORMATION_EX reports "High Speed" even for a SuperSpeed link, so the answer comes
from the _EX_V2 query.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
from typing import Optional

from .constants import PID_BOOTLOADER, PS4_STREAM_PIDS, VID_OMNIVISION
from .winusb_bindings import enumerate_present_device_ids

_CM_DRP_ADDRESS = 0x1D  # CM_DRP_* = SPDRP_* + 1: the port number on the parent hub
_IOCTL_USB_GET_NODE_CONNECTION_INFORMATION_EX_V2 = 0x22045C
_ALL_PROTOCOLS = 0x7  # USB 1.1, 2.0 and 3.0
_FLAG_AT_SUPERSPEED = 0x1
_FLAG_SUPERSPEED_CAPABLE = 0x2
_INVALID_HANDLE = ctypes.c_void_p(-1).value


class _Guid(ctypes.Structure):
    _fields_ = [
        ("d1", ctypes.c_uint32),
        ("d2", ctypes.c_uint16),
        ("d3", ctypes.c_uint16),
        ("d4", ctypes.c_ubyte * 8),
    ]


# GUID_DEVINTERFACE_USB_HUB {f18a0e88-c30c-11d0-8815-00a0c906bed8}
_HUB_GUID = _Guid(0xF18A0E88, 0xC30C, 0x11D0, (ctypes.c_ubyte * 8)(0x88, 0x15, 0x00, 0xA0, 0xC9, 0x06, 0xBE, 0xD8))


class _ConnectionInfoExV2(ctypes.Structure):
    _fields_ = [
        ("connection_index", ctypes.c_uint32),
        ("length", ctypes.c_uint32),
        ("supported_protocols", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


def _find_camera_instance(device_ids: tuple[str, ...]) -> Optional[str]:
    """The camera's USB device node (not its MI_xx functions); the streaming ids win over the bootloader."""
    for pid in (*PS4_STREAM_PIDS, PID_BOOTLOADER):
        prefix = f"USB\\VID_{VID_OMNIVISION:04X}&PID_{pid:04X}\\"
        for dev in device_ids:
            if dev.upper().startswith(prefix):
                return dev
    return None


def _query_hub(instance_id: str) -> Optional[dict]:
    # Own WinDLL objects: the argtypes set here stay out of the shared bindings
    cm = ctypes.WinDLL("cfgmgr32", use_last_error=True)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    dw_p = ctypes.POINTER(wintypes.DWORD)
    cm.CM_Locate_DevNodeW.argtypes = [dw_p, wintypes.LPCWSTR, wintypes.ULONG]
    cm.CM_Get_Parent.argtypes = [dw_p, wintypes.DWORD, wintypes.ULONG]
    cm.CM_Get_DevNode_Registry_PropertyW.argtypes = [
        wintypes.DWORD, wintypes.ULONG, dw_p, ctypes.c_void_p, dw_p, wintypes.ULONG,
    ]
    cm.CM_Get_Device_IDW.argtypes = [wintypes.DWORD, wintypes.LPWSTR, wintypes.ULONG, wintypes.ULONG]
    cm.CM_Get_Device_Interface_ListW.argtypes = [
        ctypes.POINTER(_Guid), wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.ULONG, wintypes.ULONG,
    ]
    k32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
    ]
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.DeviceIoControl.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, dw_p,
        ctypes.c_void_p,
    ]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]

    node, parent, port, kind = wintypes.DWORD(), wintypes.DWORD(), wintypes.DWORD(), wintypes.DWORD()
    size = wintypes.DWORD(ctypes.sizeof(port))
    if cm.CM_Locate_DevNodeW(ctypes.byref(node), instance_id, 0) or cm.CM_Get_Parent(ctypes.byref(parent), node, 0):
        return None
    if cm.CM_Get_DevNode_Registry_PropertyW(
        node, _CM_DRP_ADDRESS, ctypes.byref(kind), ctypes.byref(port), ctypes.byref(size), 0
    ):
        return None
    hub_id = ctypes.create_unicode_buffer(512)
    path = ctypes.create_unicode_buffer(1024)
    if cm.CM_Get_Device_IDW(parent, hub_id, len(hub_id), 0):
        return None
    if cm.CM_Get_Device_Interface_ListW(ctypes.byref(_HUB_GUID), hub_id, path, len(path), 0) or not path.value:
        return None

    handle = k32.CreateFileW(path.value, 0, 0x3, None, 3, 0, None)  # no access rights, OPEN_EXISTING
    if handle in (None, _INVALID_HANDLE):
        return None
    try:
        info = _ConnectionInfoExV2(port.value, ctypes.sizeof(_ConnectionInfoExV2), _ALL_PROTOCOLS, 0)
        returned = wintypes.DWORD()
        if not k32.DeviceIoControl(
            handle, _IOCTL_USB_GET_NODE_CONNECTION_INFORMATION_EX_V2, ctypes.byref(info), ctypes.sizeof(info),
            ctypes.byref(info), ctypes.sizeof(info), ctypes.byref(returned), None,
        ):
            return None
    finally:
        k32.CloseHandle(handle)
    return {
        "superspeed": bool(info.flags & _FLAG_AT_SUPERSPEED),
        "superspeed_capable": bool(info.flags & _FLAG_SUPERSPEED_CAPABLE),
    }


def query_camera_usb_speed() -> Optional[dict]:
    """`{"superspeed": bool, "superspeed_capable": bool}` of the plugged-in camera, or None when unknown."""
    if os.name != "nt":
        return None
    try:
        instance = _find_camera_instance(enumerate_present_device_ids())
        return _query_hub(instance) if instance else None
    except Exception:
        return None


__all__ = ["query_camera_usb_speed"]
