from __future__ import annotations

import gc
import importlib
import importlib.util
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from ndv.views import gui_frontend
from ndv.views._app import GUI_ENV_VAR, GuiFrontend

if TYPE_CHECKING:
    from asyncio import AbstractEventLoop
    from collections.abc import Iterator

    import wx
    from pytest import FixtureRequest
    from qtpy.QtWidgets import QApplication


@pytest.fixture(autouse=True, scope="session")
def _no_automatic_gc() -> Iterator[None]:
    """Keep the garbage collector from running at an arbitrary moment.

    Left to itself it can fire while Qt is painting and destroy widgets that
    earlier tests left in reference cycles (e.g. the examples' viewers), which
    segfaults inside the paint. It showed up under coverage on Python 3.10.
    """
    gc.disable()
    yield
    gc.enable()


@pytest.fixture(autouse=True)
def _collect_between_tests() -> Iterator[None]:
    """Collect garbage after each test, when nothing is being painted."""
    yield
    gc.collect()


@pytest.fixture
def asyncio_app() -> Iterator[AbstractEventLoop]:
    import asyncio

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    yield loop
    loop.close()


@pytest.fixture(scope="session")
def wxapp() -> Iterator[wx.App]:
    import wx

    # wx.App() hangs on macOS if a QApplication is already running, because both
    # try to own the NSApplication singleton. Skip wx tests in that case.
    for mod_name in ("PyQt5", "PySide2", "PySide6", "PyQt6"):
        if mod := sys.modules.get(f"{mod_name}.QtWidgets"):
            if (qapp := getattr(mod, "QApplication", None)) and qapp.instance():
                pytest.skip("Qt already running. Cannot also test wx.")

    if (_wxapp := wx.App.Get()) is None:
        _wxapp = wx.App()
    yield _wxapp
    # Destroy native windows while wx is still alive. Leaving them for Python
    # shutdown can destroy Windows handles twice and turn a passing run into
    # a nonzero exit after pytest has printed its summary.
    for window in wx.GetTopLevelWindows():
        window.Destroy()
    _wxapp.Destroy()


@pytest.fixture
def any_app(request: pytest.FixtureRequest) -> Iterator[Any]:
    # this fixture will use the appropriate application depending on the env var
    # NDV_GUI_FRONTEND='qt' pytest
    # NDV_GUI_FRONTEND='jupyter' pytest
    try:
        frontend = gui_frontend()
    except RuntimeError:
        # if we don't find any frontend, and jupyter is available, use that
        # since it requires very little setup
        if importlib.util.find_spec("jupyter"):
            os.environ[GUI_ENV_VAR] = "jupyter"

        frontend = gui_frontend()

    if frontend == GuiFrontend.QT:
        app = request.getfixturevalue("qapp")
        qtbot = request.getfixturevalue("qtbot")
        with patch.object(app, "exec", lambda *_: app.processEvents()):
            with _catch_qt_leaks(request, app):
                yield app, qtbot
    elif frontend == GuiFrontend.JUPYTER:
        yield request.getfixturevalue("asyncio_app")
    elif frontend == GuiFrontend.WX:
        yield request.getfixturevalue("wxapp")
    else:
        raise RuntimeError("No GUI frontend found")


@contextmanager
def _catch_qt_leaks(request: FixtureRequest, qapp: QApplication) -> Iterator[None]:
    """Run after each test to ensure no widgets have been left around.

    When this test fails, it means that a widget being tested has an issue closing
    cleanly. Perhaps a strong reference has leaked somewhere.  Look for
    `functools.partial(self._method)` or `lambda: self._method` being used in that
    widget's code.
    """
    # check for the "allow_leaks" marker
    if "allow_leaks" in request.node.keywords:
        yield
        return

    gc.collect()
    nbefore = len(_top_level_widgets(qapp))
    failures_before = request.session.testsfailed
    yield
    # if the test failed, don't worry about checking widgets
    if request.session.testsfailed - failures_before:
        return
    allow: list[type] = []
    try:
        from vispy.app.backends._qt import CanvasBackendDesktop

        allow.append(CanvasBackendDesktop)
    except (ImportError, RuntimeError):
        pass
    try:
        # This is a known widget that is not cleaned up properly
        # but it's not clear how to fix it
        from rendercanvas.qt import QRenderWidget

        allow.append(QRenderWidget)
    except (ImportError, RuntimeError):
        pass

    # Rendercanvas caches nonfatal errors for postmortem debugging. Their
    # tracebacks keep the calling test frame (and its widgets) alive, which
    # must not be mistaken for a widget leak.
    last_tb = getattr(sys, "last_traceback", None)
    if last_tb is not None and last_tb.tb_frame.f_globals.get(
        "__name__", ""
    ).startswith("rendercanvas."):
        for attr in ("last_traceback", "last_value", "last_type", "last_exc"):
            if hasattr(sys, attr):
                delattr(sys, attr)
    del last_tb
    gc.collect()
    remaining = [w for w in _top_level_widgets(qapp) if not isinstance(w, tuple(allow))]
    if len(remaining) > nbefore:
        test_node = request.node

        test = f"{test_node.path.name}::{test_node.originalname}"
        msg = f"{len(remaining)} topLevelWidgets remaining after {test!r}:"

        for widget in remaining:
            try:
                obj_name = widget.objectName()
            except Exception:
                obj_name = None
            msg += f"\n{widget!r} {obj_name!r}"
            # Get the referrers of the widget
            referrers = gc.get_referrers(widget)
            msg += "\n  Referrers:"
            for ref in referrers:
                if ref is remaining:
                    continue
                msg += f"\n  -   {ref}, {id(ref):#x}"

        raise AssertionError(msg)


def _top_level_widgets(qapp: QApplication) -> list:
    from qtpy.QtCore import QEvent

    # Qt objects released off the main thread (e.g. by the cyclic GC running in a
    # worker thread) are deleted with `deleteLater`, which needs the event loop.
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    return qapp.topLevelWidgets()
