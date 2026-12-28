"""How much memory Metal lets a model use on this Mac, asked of the system itself. No server is started and nothing is allocated."""
from __future__ import annotations

import ctypes
from functools import lru_cache
import platform
from typing import Optional


@lru_cache(maxsize=1)
def recommended_working_set() -> Optional[int]:
    """`recommendedMaxWorkingSetSize` of the default Metal device in bytes, the figure llama-server goes by. None on anything but a Mac with one."""
    if platform.system() != "Darwin":
        return None
    try:
        metal, objc = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal"), ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        metal.MTLCreateSystemDefaultDevice.argtypes = []
        objc.sel_registerName.restype, objc.sel_registerName.argtypes = ctypes.c_void_p, [ctypes.c_char_p]
        device = metal.MTLCreateSystemDefaultDevice()
        if not device:
            return None
        ask = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        return int(ask(device, objc.sel_registerName(b"recommendedMaxWorkingSetSize"))) or None
    except (OSError, AttributeError, ValueError):
        return None
