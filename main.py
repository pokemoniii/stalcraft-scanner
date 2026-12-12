"""Точка входа STALCRAFT SCANNER."""

from __future__ import annotations

import ctypes
import sys

from PySide6.QtWidgets import QApplication

from src.ui.main_window import MainWindow


def _enable_windows_dpi_awareness() -> None:
    """Включить DPI Awareness в Windows 10/11 для корректного захвата 1920×1080."""
    if sys.platform != "win32":
        return
    try:
        # Per-Monitor DPI Aware v2
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass


def main() -> int:
    _enable_windows_dpi_awareness()
    app = QApplication(sys.argv)
    app.setApplicationName("STALCRAFT SCANNER")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
