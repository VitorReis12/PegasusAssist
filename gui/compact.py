"""gui/compact.py — the small interface: the face, and the latest requests and answers.

The full window is a console: panels, drawers, a log, a dock. This is the other
way to have the assistant on screen — a small, always-visible window with the
face and a short conversation under it, for when the assistant should be there
without taking the screen.

HOW IT FITS
    * The face is a second HudCanvas (CompactFace) registered as a *mirror* of
      the main one (HudCanvas.add_mirror). Whatever feeds the main face — the
      audio level, the lip-sync schedule, the state — is passed on to this one by
      the main canvas itself, so nothing that talks to the HUD changes, and the
      hidden window costs no drawing (HudCanvas only paints what is on screen).
      It always draws the head, whatever the full HUD is set to show, because the
      face is the point of this window.
    * The conversation is read from the same place the full window's log is
      written: LogWidget.line_added, one "Speaker: words" line at a time. Only
      what the user said and what the assistant answered is kept; system lines
      stay in the full window. It is created with the main window and listens
      from the start, so what was said before it was ever opened is there.
    * MainWindow owns the switching (enter_compact / leave_compact). This file
      knows nothing about the other window.

WHAT IT DOES NOT HAVE
    No input box, no drawers, no panels. A quiz, a video, a confirmation, the
    set-up, the lock screen all live in the full window, so the main window
    brings itself back when one of them needs the user (MainWindow._ensure_full)
    and the compact one refuses to open while the screen is locked.
"""
from __future__ import annotations

import time
from typing import Callable, Optional

from PyQt6.QtCore import QPoint, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QBrush, QFont, QKeySequence, QPainter, QPen, QRadialGradient, QShortcut
from PyQt6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QScrollArea,
                             QSizeGrip, QSizePolicy, QVBoxLayout, QWidget)

from gui.hud import HudCanvas
from gui.style import px_font, scroll_css, with_alpha
from gui.theme import C, qcol

_MIN = (290, 290)
_DEFAULT = (340, 324)
_FACE_H = 210
_MAX_BUBBLES = 47          # 20 exchanges: older ones fall off the top
_SHOW_CHARS = 320          # a longer answer is folded to this; a click opens it
_KEEP_CHARS = 4000


class CompactFace(HudCanvas):
    """The head, a state word under it, and nothing else."""

    def __init__(self, face_path: str, name: str, parent=None):
        super().__init__(face_path, name, parent)
        self.setMinimumSize(120, 120)
        self.hud_style = "face"        # the face, whatever the full HUD is set to show
        self._reactor = None           # built by the base class; never drawn here

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        W, H = self.width(), self.height()
        label_h = 24.0

        # A faint glow behind the head, in the theme's own colour.
        g = QRadialGradient(W / 2, (H - label_h) / 2, max(W, H) * 0)
        g.setColorAt(0.0, with_alpha(C.PRI, 1))
        g.setColorAt(1.0, with_alpha(C.PRI, 1))
        p.fillRect(0, 0, W, H, QBrush(g))

        if self.muted:
            txt, col = "MUTED", qcol(C.MUTED_C)
            main = acc = col
        elif self.speaking:
            txt, col = "SPEAKING", qcol(C.ACC)
            main, acc = qcol(C.PRI), qcol(C.ACC)
        elif self.state in ("THINKING", "PROCESSING"):
            txt, col = str(self.state), qcol(C.ACC2)
            main, acc = qcol(C.PRI), qcol(C.ACC2)
        elif self.state == "LISTENING":
            txt, col = "LISTENING", qcol(C.GREEN)
            main, acc = qcol(C.PRI), qcol(C.GREEN)
        else:
            txt, col = str(self.state), qcol(C.PRI)
            main = acc = qcol(C.PRI)

        face_h = H - label_h
        if self._avatar is not None:
            r = min(W * 0.40, face_h / (self._avatar.SPAN + 0.10))
            top = (face_h - self._avatar.SPAN * r) / 2.0
            self._avatar.paint(p, W / 2.0, top + r, r, main, acc, qcol(C.BG))
        else:                                      # no head available: a plain disc
            r = min(W, face_h) * 0.30
            p.setPen(QPen(main, 2))
            p.setBrush(QBrush(with_alpha(main, 0.15)))
            p.drawEllipse(QRectF(W / 2 - r, face_h / 2 - r, 2 * r, 2 * r))

        p.setFont(px_font(11, QFont.Weight.DemiBold, spacing=4))
        p.setPen(QPen(col))
        p.drawText(QRectF(0, H - label_h, W, label_h), Qt.AlignmentFlag.AlignCenter, txt)
        p.end()


class _Header(QWidget):
    """Title bar. Drag it to move the window; double-click to go back to the full one."""

    double_clicked = pyqtSignal()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            handle = self.window().windowHandle()
            if handle is not None:
                handle.startSystemMove()
        super().mousePressEvent(e)

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit()
        super().mouseDoubleClickEvent(e)

    def paintEvent(self, _):
        p = QPainter(self)
        if p.isActive():
            p.setPen(QPen(with_alpha(C.PRI, 0.22), 1))
            p.drawLine(0, self.height() - 1, self.width(), self.height() - 1)
            p.end()


class _Bubble(QWidget):
    """One line of the conversation: who, when, and what was said."""

    def __init__(self, tag: str, label: str, text: str, parent=None):
        super().__init__(parent)
        self._tag = tag
        lay = QVBoxLayout(self)
        lay.setContentsMargins(11, 6, 8, 7)
        lay.setSpacing(2)

        head = QHBoxLayout()
        head.setSpacing(8)
        who = QLabel(label)
        who.setFont(px_font(10, QFont.Weight.DemiBold, spacing=1.6))
        who.setStyleSheet(f"color: {C.WHITE if tag == 'you' else C.PRI}; background: transparent;")
        when = QLabel(time.strftime("%H:%M"))
        when.setFont(px_font(10, mono=True))
        when.setStyleSheet(f"color: {C.TEXT_DIM}; background: transparent;")
        head.addWidget(who)
        head.addStretch()
        head.addWidget(when)
        lay.addLayout(head)

        self._full = text[:_KEEP_CHARS]
        self._short = (text if len(text) <= _SHOW_CHARS
                       else text[:_SHOW_CHARS].rstrip() + " …")
        self._foldable = self._short != self._full
        self._open = False
        self._body = QLabel(self._short)
        self._body.setFont(px_font(13))
        self._body.setWordWrap(True)
        self._body.setTextFormat(Qt.TextFormat.PlainText)     # what an AI wrote is never markup
        # Clicks go to the bubble, which folds and unfolds; the text can be copied
        # from the full window's log.
        self._body.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._body.setStyleSheet(
            f"color: {C.WHITE if tag == 'you' else C.TEXT}; background: transparent;")
        self._body.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        lay.addWidget(self._body)
        if self._foldable:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setToolTip("Click to read all of it")

    def mousePressEvent(self, e):
        if self._foldable and e.button() == Qt.MouseButton.LeftButton:
            self._open = not self._open
            self._body.setText(self._full if self._open else self._short)
            self.setToolTip("Click to fold" if self._open else "Click to read all of it")
        super().mousePressEvent(e)

    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        col = qcol(C.WHITE if self._tag == "you" else C.PRI)
        p.fillRect(self.rect(), with_alpha(col, 0.045))
        p.fillRect(0, 0, 2, self.height(), with_alpha(col, 0.75))
        p.end()


class CompactWindow(QWidget):
    """The small window. Frameless, draggable, resizable, optionally on top of everything."""

    expand_requested = pyqtSignal()

    def __init__(self, display_name: str, split_line: Callable[[str], tuple],
                 face_path: str = "", main_hud: Optional[HudCanvas] = None,
                 on_interrupt: Optional[Callable[[], None]] = None,
                 on_mute: Optional[Callable[[], None]] = None):
        super().__init__(None, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setObjectName("CompactWindow")
        self.setWindowTitle(f"{display_name} — compact")
        self.setMinimumSize(*_MIN)
        self.resize(*_DEFAULT)
        self._split = split_line
        self._name = display_name
        self._pinned = True
        self._bubbles: list[_Bubble] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(1, 1, 1, 1)
        root.setSpacing(0)

        # ── header ───────────────────────────────────────────────────────
        from gui.widgets import IconButton
        self._header = _Header()
        self._header.setFixedHeight(32)
        self._header.double_clicked.connect(self.expand_requested)
        h = QHBoxLayout(self._header)
        h.setContentsMargins(12, 0, 6, 0)
        h.setSpacing(4)
        self._title = QLabel(display_name)
        self._title.setFont(px_font(14, QFont.Weight.Light, spacing=3))
        self._title.setStyleSheet(f"color: {C.WHITE}; background: transparent;")
        self._title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        h.addWidget(self._title)
        h.addStretch()
        self._pin_btn = IconButton("pin", 24)
        self._pin_btn.setCheckable(True)
        self._pin_btn.setChecked(True)
        self._pin_btn.setToolTip("Keep on top of other windows")
        self._pin_btn.clicked.connect(self._toggle_pin)
        h.addWidget(self._pin_btn)
        self._expand_btn = IconButton("expand", 24)
        self._expand_btn.setToolTip("Full interface  [Ctrl+Shift+M]")
        self._expand_btn.clicked.connect(self.expand_requested)
        h.addWidget(self._expand_btn)
        root.addWidget(self._header)

        # ── the face ─────────────────────────────────────────────────────
        self.face = CompactFace(face_path, display_name, self)
        self.face.setFixedHeight(_FACE_H)
        if main_hud is not None:
            main_hud.add_mirror(self.face)
        root.addWidget(self.face)

        # ── the conversation ─────────────────────────────────────────────
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }"
                                   + scroll_css())
        self._scroll.viewport().setStyleSheet("background: transparent;")
        inner = QWidget()
        inner.setStyleSheet("background: transparent;")
        self._list = QVBoxLayout(inner)
        self._list.setContentsMargins(10, 8, 10, 6)
        self._list.setSpacing(7)
        self._empty = QLabel("Nothing asked yet.")
        self._empty.setFont(px_font(12))
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty.setStyleSheet(f"color: {C.TEXT_DIM}; background: transparent;")
        self._list.addWidget(self._empty)
        self._list.addStretch(1)
        self._scroll.setWidget(inner)
        root.addWidget(self._scroll, 1)

        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 2, 2)
        grip_row.addStretch()
        grip_row.addWidget(QSizeGrip(self))
        root.addLayout(grip_row)

        # Shortcuts the full window has, so the small one is not a dead end.
        for seq, fn in (("Ctrl+Shift+M", self.expand_requested.emit),
                        ("Escape", on_interrupt), ("F4", on_mute)):
            if fn is not None:
                QShortcut(QKeySequence(seq), self).activated.connect(fn)

        # The full window is the one that shows the lock screen; this one must not
        # be a way round it, so it hands over the moment the screen is locked.
        self._guard = QTimer(self)
        self._guard.timeout.connect(self._check_lock)

        # Position and size are remembered, but written once things settle.
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.timeout.connect(self._save_geometry)
        self._restoring = False

    # ── the conversation ─────────────────────────────────────────────────
    def feed(self, line: str) -> None:
        """One log line, as written. Anything that is not the user or the assistant
        speaking is not for this window."""
        try:
            tag, label, words = self._split(line)
        except Exception:
            return
        words = (words or "").strip()
        if tag not in ("you", "ai") or not words:
            return
        self._add(tag, label, words)

    def _add(self, tag: str, label: str, words: str) -> None:
        if self._empty is not None:
            self._empty.hide()
            self._list.removeWidget(self._empty)
            self._empty.deleteLater()
            self._empty = None
        bubble = _Bubble(tag, label, words)
        self._list.insertWidget(self._list.count() - 1, bubble)
        self._bubbles.append(bubble)
        while len(self._bubbles) > _MAX_BUBBLES:
            old = self._bubbles.pop(0)
            self._list.removeWidget(old)
            old.deleteLater()
        QTimer.singleShot(40, self._to_bottom)

    def _to_bottom(self) -> None:
        bar = self._scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def messages(self) -> int:
        return len(self._bubbles)

    def set_name(self, display_name: str) -> None:
        self._name = display_name
        self._title.setText(display_name)
        self.setWindowTitle(f"{display_name} — compact")

    # ── showing and hiding ───────────────────────────────────────────────
    def show_compact(self, near: Optional[QWidget] = None) -> None:
        self._restoring = True
        saved = self._saved()
        self._pinned = bool(saved.get("top", True))
        self._pin_btn.setChecked(self._pinned)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, self._pinned)
        self.resize(max(_MIN[0], int(saved.get("w", _DEFAULT[0]))),
                    max(_MIN[1], int(saved.get("h", _DEFAULT[1]))))
        self.move(self._start_position(saved, near))
        self.show()
        self.raise_()
        self.activateWindow()
        self._guard.start(500)
        self._restoring = False
        QTimer.singleShot(60, self._to_bottom)

    def hide_compact(self) -> None:
        self._guard.stop()
        self._save_geometry()
        self.hide()

    def _start_position(self, saved: dict, near: Optional[QWidget]) -> QPoint:
        w, h = self.width(), self.height()
        if "x" in saved and "y" in saved:
            pt = QPoint(int(saved["x"]), int(saved["y"]))
            for screen in QApplication.screens():         # only if it is still on a screen
                if screen.availableGeometry().contains(pt + QPoint(40, 20)):
                    return pt
        screen = (near.screen() if near is not None else None) or QApplication.primaryScreen()
        g = screen.availableGeometry()
        return QPoint(g.right() - w - 24, g.bottom() - h - 24)

    def _check_lock(self) -> None:
        try:
            from core import inputlock
            if inputlock.held():
                self.expand_requested.emit()
        except Exception:
            pass

    # ── pin ──────────────────────────────────────────────────────────────
    def _toggle_pin(self) -> None:
        self._pinned = self._pin_btn.isChecked()
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, self._pinned)
        self.show()                    # changing a window flag hides the window
        self._save_timer.start(400)

    # ── memory ───────────────────────────────────────────────────────────
    @staticmethod
    def _saved() -> dict:
        try:
            from memory.config_manager import load_api_keys
            v = load_api_keys().get("compact_ui")
            return v if isinstance(v, dict) else {}
        except Exception:
            return {}

    def _save_geometry(self) -> None:
        if not self.isVisible():
            return
        try:
            from memory.config_manager import update_config
            g = self.geometry()
            update_config(compact_ui={"x": g.x(), "y": g.y(), "w": g.width(),
                                      "h": g.height(), "top": self._pinned})
        except Exception:
            pass

    def moveEvent(self, e):
        super().moveEvent(e)
        if not self._restoring:
            self._save_timer.start(600)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if not self._restoring:
            self._save_timer.start(600)
        QTimer.singleShot(0, self._to_bottom)

    # ── look ─────────────────────────────────────────────────────────────
    def paintEvent(self, _):
        p = QPainter(self)
        if not p.isActive():
            return
        p.fillRect(self.rect(), qcol(C.BG))
        p.setPen(QPen(with_alpha(C.PRI, 0.5), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        p.end()
