"""通用小组件：状态卡片、状态徽章、方向控制盘。"""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QPushButton, QSlider, QVBoxLayout, QWidget)


class StatCard(QFrame):
    """标题 + 数值 + 单位的小卡片。"""

    def __init__(self, title: str, value: str = "--", unit: str = "",
                 accent: str = "#22d3ee", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("StatCard")
        self.setStyleSheet(
            f"#StatCard {{ background: #0f1621; border: 1px solid #1e293b;"
            f" border-radius: 10px; border-left: 3px solid {accent}; }}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(2)

        self.title_label = QLabel(title)
        self.title_label.setStyleSheet("color: #7d8ba1; font-size: 11px;")

        row = QHBoxLayout()
        row.setSpacing(4)
        self.value_label = QLabel(value)
        self.value_label.setStyleSheet(f"color: {accent}; font-size: 22px; font-weight: 600;")
        self.unit_label = QLabel(unit)
        self.unit_label.setStyleSheet("color: #64748b; font-size: 11px;")
        self.unit_label.setAlignment(Qt.AlignBottom)
        row.addWidget(self.value_label)
        row.addWidget(self.unit_label)
        row.addStretch(1)

        layout.addWidget(self.title_label)
        layout.addLayout(row)

    def set_value(self, value: str, color: Optional[str] = None) -> None:
        self.value_label.setText(str(value))
        if color:
            self.value_label.setStyleSheet(
                f"color: {color}; font-size: 22px; font-weight: 600;")

    def set_unit(self, unit: str) -> None:
        self.unit_label.setText(unit)


class StatusBadge(QLabel):
    """圆点 + 文本的状态徽章。"""

    _COLORS = {
        "ok": "#22c55e", "warn": "#f59e0b", "error": "#ef4444",
        "info": "#38bdf8", "idle": "#64748b",
    }

    def __init__(self, text: str = "未连接", state: str = "idle", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("StatusBadge")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.set_state(state, text)

    def set_state(self, state: str, text: str) -> None:
        color = self._COLORS.get(state, self._COLORS["idle"])
        self.setText(f"●  {text}")
        self.setStyleSheet(
            f"#StatusBadge {{ color: {color}; background: rgba(255,255,255,0.04);"
            f" border: 1px solid {color}55; border-radius: 9px;"
            f" padding: 2px 10px; font-size: 12px; }}")


class AuxChip(QFrame):
    """辅助功能状态条：标题 + 数值，点击可切换（如切到栅格地图）。"""

    clicked = Signal()

    def __init__(self, title: str, value: str = "--", accent: str = "#22d3ee",
                 parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("AuxChip")
        self._accent = accent
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet(
            f"#AuxChip {{ background: #0f1621; border: 1px solid #1e293b;"
            f" border-radius: 8px; border-left: 3px solid {accent}; }}")
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 3, 8, 3)
        row.setSpacing(8)
        self.title_label = QLabel(title)
        self.title_label.setStyleSheet("color: #7d8ba1; font-size: 11px;")
        self.value_label = QLabel(value)
        self.value_label.setStyleSheet(
            f"color: {accent}; font-size: 12px; font-weight: 600;")
        row.addWidget(self.title_label)
        row.addStretch(1)
        row.addWidget(self.value_label)

    def set_value(self, value: str, color: Optional[str] = None) -> None:
        self.value_label.setText(str(value))
        if color:
            self.value_label.setStyleSheet(
                f"color: {color}; font-size: 12px; font-weight: 600;")

    def set_title(self, title: str) -> None:
        self.title_label.setText(title)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class PageHeader(QWidget):
    """页面标题区：标题 + 副标题 + 右侧操作区。"""

    def __init__(self, title: str, subtitle: str = "", parent=None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        left = QVBoxLayout()
        left.setSpacing(2)
        title_label = QLabel(title)
        title_label.setObjectName("PageTitle")
        left.addWidget(title_label)
        if subtitle:
            sub = QLabel(subtitle)
            sub.setObjectName("PageSubtitle")
            left.addWidget(sub)
        layout.addLayout(left)
        layout.addStretch(1)
        self.right_layout = QHBoxLayout()
        self.right_layout.setSpacing(8)
        layout.addLayout(self.right_layout)

    def add_action(self, widget: QWidget) -> None:
        self.right_layout.addWidget(widget)


class DrivePad(QWidget):
    """仿真巡检方向控制：按住按钮持续发送速度指令，松开停止。"""

    command = Signal(float, float)      # linear, angular
    released = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._speed = 0.6
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        grid = QGridLayout()
        grid.setSpacing(6)
        self.btn_forward = self._make_button("W", "前进")
        self.btn_left = self._make_button("A", "左转")
        self.btn_back = self._make_button("S", "后退")
        self.btn_right = self._make_button("D", "右转")
        grid.addWidget(self.btn_forward, 0, 1)
        grid.addWidget(self.btn_left, 1, 0)
        grid.addWidget(self.btn_back, 1, 1)
        grid.addWidget(self.btn_right, 1, 2)
        layout.addLayout(grid)

        speed_row = QHBoxLayout()
        speed_row.addWidget(QLabel("速度"))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(10, 150)
        self.slider.setValue(60)
        self.slider.valueChanged.connect(self._on_speed)
        speed_row.addWidget(self.slider, 1)
        self.speed_label = QLabel("0.60 m/s")
        self.speed_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        speed_row.addWidget(self.speed_label)
        layout.addLayout(speed_row)

        self.btn_forward.pressed.connect(lambda: self.command.emit(self._speed, 0.0))
        self.btn_back.pressed.connect(lambda: self.command.emit(-self._speed, 0.0))
        self.btn_left.pressed.connect(lambda: self.command.emit(0.0, 0.9))
        self.btn_right.pressed.connect(lambda: self.command.emit(0.0, -0.9))
        for btn in (self.btn_forward, self.btn_back, self.btn_left, self.btn_right):
            btn.released.connect(self.released)

    def _make_button(self, key: str, tip: str) -> QPushButton:
        btn = QPushButton(key)
        btn.setToolTip(tip)
        btn.setFixedSize(62, 46)
        btn.setObjectName("PadButton")
        return btn

    def _on_speed(self, value: int) -> None:
        self._speed = value / 100.0
        self.speed_label.setText(f"{self._speed:.2f} m/s")

    @property
    def speed(self) -> float:
        return self._speed
