"""Fit the tools' windows to the screen, and keep them sharp on scaled displays.

OpenCV windows don't know about Windows display scaling. At 200% scaling
Windows stretches them to double size (too big for the screen, and blurry).
setup() tells Windows we draw at real pixel size, then reports how much
screen there is and how much to scale text by.
"""

import sys
from dataclasses import dataclass


@dataclass
class Screen:
    width: int      # usable area (taskbar excluded), in real screen pixels
    height: int
    ui: float       # display scaling: 1.0 at 100 %, 2.0 at 200 %; multiply text/widget sizes by it

    def px(self, n):
        """A size given for 100 % scaling, in real pixels on this screen."""
        return int(round(n * self.ui))


def setup():
    """Call once, before creating any window."""
    if sys.platform != "win32":
        return Screen(1900, 1000, 1.0)      # no reliable way to ask; a common size
    import ctypes
    from ctypes import wintypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)      # per-monitor aware
    except (AttributeError, OSError):
        ctypes.windll.user32.SetProcessDPIAware()           # older Windows
    rect = wintypes.RECT()
    ctypes.windll.user32.SystemParametersInfoW(0x30, 0, ctypes.byref(rect), 0)  # work area
    try:
        ui = ctypes.windll.shcore.GetScaleFactorForDevice(0) / 100.0
    except (AttributeError, OSError):
        ui = 1.0
    return Screen(rect.right - rect.left, rect.bottom - rect.top, ui or 1.0)
