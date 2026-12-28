"""Qt 小工具：把耗时函数放到后台线程执行，避免界面卡顿。"""
from __future__ import annotations

import traceback
from typing import Any, Callable

from PySide6.QtCore import QThread, Signal


class FunctionWorker(QThread):
    """在后台线程执行一个可调用对象，通过信号返回结果或错误。"""

    result_ready = Signal(object)
    failed = Signal(str)

    def __init__(self, func: Callable[..., Any], *args, parent=None, **kwargs) -> None:
        super().__init__(parent)
        self._func = func
        self._args = args
        self._kwargs = kwargs

    def run(self) -> None:
        try:
            self.result_ready.emit(self._func(*self._args, **self._kwargs))
        except Exception:
            self.failed.emit(traceback.format_exc(limit=3))
