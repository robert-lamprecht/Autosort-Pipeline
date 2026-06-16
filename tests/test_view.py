"""Tests for the view command's Qt-binding workaround (offline)."""
import os
import sys


def test_force_qt5_hides_qt6_and_sets_pyqtgraph(monkeypatch):
    monkeypatch.delitem(sys.modules, "PyQt6", raising=False)
    monkeypatch.delitem(sys.modules, "PySide6", raising=False)
    monkeypatch.delenv("PYQTGRAPH_QT_LIB", raising=False)

    from sglx_sort.view import _force_qt5
    _force_qt5()

    # PyQt6/PySide6 blocked so sigui falls through to PyQt5
    assert sys.modules.get("PyQt6") is None
    assert sys.modules.get("PySide6") is None
    assert os.environ["PYQTGRAPH_QT_LIB"] == "PyQt5"
