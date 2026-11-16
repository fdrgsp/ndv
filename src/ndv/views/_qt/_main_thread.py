from __future__ import annotations

from concurrent.futures import Future
from typing import TYPE_CHECKING

from qtpy.QtCore import (  # type: ignore[attr-defined]
    QCoreApplication,
    QMetaObject,
    QObject,
    Qt,
    QThread,
    Slot,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from typing_extensions import ParamSpec, TypeVar

    T = TypeVar("T")
    P = ParamSpec("P")


class MainThreadInvoker(QObject):
    _current_callable: Callable | None = None

    def invoke(
        self, func: Callable[P, T], *args: P.args, **kwargs: P.kwargs
    ) -> Future[T]:
        """Invokes a function in the main thread and returns a Future."""
        future: Future[T] = Future()

        def wrapper() -> None:
            try:
                result = func(*args, **kwargs)
                future.set_result(result)
            except Exception as e:
                future.set_exception(e)

        self._current_callable = wrapper
        QMetaObject.invokeMethod(
            self, "_invoke_current", Qt.ConnectionType.QueuedConnection
        )
        return future

    @Slot()  # type: ignore[untyped-decorator]
    def _invoke_current(self) -> None:
        """Invokes the current callable."""
        try:
            if (cb := self._current_callable) is not None:
                cb()
        finally:
            self._current_callable = None
            # Keep the Python wrapper alive until Qt deletes the QObject on
            # its owning thread. The submitting worker may still hold a
            # reference while this slot is running.
            self.deleteLater()


_INVOKERS: set[MainThreadInvoker] = set()


def call_in_main_thread(
    func: Callable[P, T], *args: P.args, **kwargs: P.kwargs
) -> Future[T]:
    app = QCoreApplication.instance()
    if app is None:
        raise RuntimeError(
            "QApplication must be created before dispatching to its thread."
        )
    # PySide can invalidate a cached QThread wrapper while the Qt thread survives.
    app_thread = app.thread()
    if QThread.currentThread() is not app_thread:
        invoker = MainThreadInvoker()
        invoker.moveToThread(app_thread)
        _INVOKERS.add(invoker)
        invoker.destroyed.connect(
            lambda: _INVOKERS.discard(invoker), Qt.ConnectionType.DirectConnection
        )
        return invoker.invoke(func, *args, **kwargs)

    future: Future[T] = Future()
    future.set_result(func(*args, **kwargs))
    return future
