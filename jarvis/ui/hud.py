"""PyQt6 amber-orb HUD and a signal-compatible terminal bridge."""

from __future__ import annotations

import math
import random
import threading
import time

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal, QObject
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QRadialGradient
from PyQt6.QtWidgets import QApplication, QMenu, QWidget


class TerminalSignal:
    def __init__(self, label: str = "") -> None:
        self.label = label

    def emit(self, value: object) -> None:
        if self.label == "STATE":
            print(f"[{value}]")
        elif self.label == "SUB":
            print(value)


class TerminalBridge:
    def __init__(self) -> None:
        self.state_changed = TerminalSignal("STATE")
        self.subtitle_changed = TerminalSignal("SUB")
        self.level_changed = TerminalSignal()


class HUDBridge(QObject):
    state_changed = pyqtSignal(str)
    subtitle_changed = pyqtSignal(str)
    level_changed = pyqtSignal(float)


class JarvisHUD(QWidget):
    def __init__(
        self,
        bridge: HUDBridge,
        manual_wake_event: threading.Event,
        shutdown_event: threading.Event,
    ) -> None:
        super().__init__()
        self.bridge = bridge
        self.manual_wake_event = manual_wake_event
        self.shutdown_event = shutdown_event
        self.state = "LOADING"
        self.subtitle = "Initializing systems..."
        self.level = 0.0
        self.angle = 0.0
        self.drag_position = None
        self.bars = [0.05] * 64
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.resize(520, 440)
        screen = QApplication.primaryScreen().availableGeometry()
        self.move(
            screen.x() + (screen.width() - self.width()) // 2,
            screen.y() + screen.height() - self.height() - 40,
        )
        bridge.state_changed.connect(self._set_state)
        bridge.subtitle_changed.connect(self._set_subtitle)
        bridge.level_changed.connect(self._set_level)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._animate)
        self.timer.start(16)

    def _set_state(self, value: str) -> None:
        self.state = value

    def _set_subtitle(self, value: str) -> None:
        self.subtitle = value

    def _set_level(self, value: float) -> None:
        self.level = max(0.0, min(1.0, value))

    def _animate(self) -> None:
        self.angle = (self.angle + (0.4 if self.state == "SLEEPING" else 1.4)) % 360
        pulse = time.time() * 7
        for index, bar in enumerate(self.bars):
            goal = self.level * (0.5 + random.random() * 0.5) if self.state in {"SPEAKING", "LISTENING"} else 0.04
            goal += 0.03 * abs(math.sin(pulse + index * 0.3))
            self.bars[index] = bar + (goal - bar) * 0.3
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        cx, cy = self.width() / 2, 175
        color = QColor(255, 190, 65, 230 if self.state != "SLEEPING" else 120)
        glow = QRadialGradient(QPointF(cx, cy), 150 + self.level * 20)
        glow.setColorAt(0, QColor(255, 145, 20, 90))
        glow.setColorAt(1, QColor(0, 0, 0, 0))
        painter.setBrush(glow)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), 150 + self.level * 20, 150 + self.level * 20)
        for index, amount in enumerate(self.bars):
            radians = math.radians(index * 360 / len(self.bars) + self.angle)
            inner = 76
            outer = inner + 8 + amount * 42
            painter.setPen(QPen(color, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(
                QPointF(cx + math.cos(radians) * inner, cy + math.sin(radians) * inner),
                QPointF(cx + math.cos(radians) * outer, cy + math.sin(radians) * outer),
            )
        painter.setPen(QPen(color, 2))
        painter.setBrush(QColor(255, 160, 40, 35))
        painter.drawEllipse(QPointF(cx, cy), 46 + self.level * 10, 46 + self.level * 10)
        painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        painter.setPen(color)
        painter.drawText(QRectF(cx - 60, cy - 10, 120, 20), Qt.AlignmentFlag.AlignCenter, self.state)
        painter.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold))
        painter.setPen(QColor(245, 245, 245))
        painter.drawText(
            QRectF(24, 330, self.width() - 48, 80),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
            self.subtitle,
        )

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag_position = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event) -> None:
        if self.drag_position is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self.drag_position)

    def mouseReleaseEvent(self, event) -> None:
        self.drag_position = None

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.manual_wake_event.set()

    def contextMenuEvent(self, event) -> None:
        menu = QMenu(self)
        wake_action = menu.addAction("Wake Jarvis")
        quit_action = menu.addAction("Quit Jarvis")
        selected = menu.exec(event.globalPos())
        if selected == wake_action:
            self.manual_wake_event.set()
        elif selected == quit_action:
            self.shutdown_event.set()
            QApplication.quit()

    def closeEvent(self, event) -> None:
        self.shutdown_event.set()
        super().closeEvent(event)
