# -*- coding: utf-8 -*-
"""
Acid Synth — кислотный клавишный синтезатор на PySide6.
Поддерживает управление с клавиатуры (ряд Z-M) и набор эффектов в реальном времени.

"""
import math
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
from PySide6 import QtCore, QtGui, QtWidgets

SAMPLE_RATE = 44_100
SCOPE_SAMPLES = 1_024
TWELFTH = 2 ** (1 / 12)

# Привязка клавиш клавиатуры к MIDI-нотам (нижний ряд Z-M + дополнительные).
MIDI_KEYS: dict[int, int] = {
    QtCore.Qt.Key_Z: 48,
    QtCore.Qt.Key_S: 49,
    QtCore.Qt.Key_X: 50,
    QtCore.Qt.Key_D: 51,
    QtCore.Qt.Key_C: 52,
    QtCore.Qt.Key_V: 53,
    QtCore.Qt.Key_G: 54,
    QtCore.Qt.Key_B: 55,
    QtCore.Qt.Key_H: 56,
    QtCore.Qt.Key_N: 57,
    QtCore.Qt.Key_J: 58,
    QtCore.Qt.Key_M: 59,
    QtCore.Qt.Key_Comma: 60,
    QtCore.Qt.Key_L: 61,
    QtCore.Qt.Key_Period: 62,
    QtCore.Qt.Key_Semicolon: 63,
    QtCore.Qt.Key_Slash: 64,
}


def midi_to_freq(midi_note: int) -> float:
    """Перевод MIDI-номера ноты в частоту (Гц)."""
    return 440.0 * (TWELFTH ** (midi_note - 69))


@dataclass
class ADSR:
    attack: float = 0.01
    decay: float = 0.2
    sustain: float = 0.7
    release: float = 0.4


@dataclass
class Voice:
    freq: float
    velocity: float
    phase: float = 0.0
    start_time: float = 0.0
    release_time: float | None = None
    finished: bool = False


class SynthEngine:
    """Простейший движок синтезатора с ADSR, микшированием синуса и пилы, фильтром."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.voices: dict[int, Voice] = {}
        self.adsr = ADSR()
        self.osc_mix = 0.5
        self.cutoff = 1_200.0
        self.resonance = 0.2
        self.master = 0.6
        self._last_out = 0.0
        self.scope_buffer = np.zeros(SCOPE_SAMPLES, dtype=np.float32)

        self.delay_time = 0.35
        self.delay_feedback = 0.35
        self.delay_mix = 0.25
        self.delay_buffer = np.zeros(int(SAMPLE_RATE * 2), dtype=np.float32)
        self.delay_index = 0

        self.reverb_mix = 0.3
        self.reverb_decay = 0.45
        self.reverb_buffer_len = int(SAMPLE_RATE * 0.5)
        self.reverb_lines = [
            {
                "buffer": np.zeros(self.reverb_buffer_len, dtype=np.float32),
                "index": 0,
                "delay": int(SAMPLE_RATE * delay),
            }
            for delay in (0.0297, 0.0371, 0.0411, 0.0437)
        ]

        self.chorus_mix = 0.25
        self.chorus_depth = 0.35
        self.chorus_rate = 0.8
        self.chorus_buffer = np.zeros(int(SAMPLE_RATE * 0.05), dtype=np.float32)
        self.chorus_index = 0
        self.chorus_phase = 0.0

        self.stream = sd.OutputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=self.callback,
            blocksize=512,
            latency="high",
        )

    def start(self) -> None:
        self.stream.start()

    def stop(self) -> None:
        self.stream.stop()

    def note_on(self, midi_note: int, velocity: float = 1.0) -> None:
        freq = midi_to_freq(midi_note)
        with self.lock:
            self.voices[midi_note] = Voice(freq=freq, velocity=velocity, start_time=time.time())

    def note_off(self, midi_note: int) -> None:
        with self.lock:
            voice = self.voices.get(midi_note)
            if voice and voice.release_time is None:
                voice.release_time = time.time()

    def set_adsr(self, attack=None, decay=None, sustain=None, release=None) -> None:
        if attack is not None:
            self.adsr.attack = max(0.001, attack)
        if decay is not None:
            self.adsr.decay = max(0.001, decay)
        if sustain is not None:
            self.adsr.sustain = max(0.0, min(1.0, sustain))
        if release is not None:
            self.adsr.release = max(0.001, release)

    def set_mix(self, mix: float) -> None:
        self.osc_mix = max(0.0, min(1.0, mix))

    def set_filter(self, cutoff: float, resonance: float) -> None:
        self.cutoff = max(80.0, min(8_000.0, cutoff))
        self.resonance = max(0.05, min(0.9, resonance))

    def set_master(self, value: float) -> None:
        self.master = max(0.0, min(1.0, value))

    def set_delay(self, time=None, feedback=None, mix=None) -> None:
        if time is not None:
            self.delay_time = max(0.02, min(1.5, time))
        if feedback is not None:
            self.delay_feedback = max(0.0, min(0.95, feedback))
        if mix is not None:
            self.delay_mix = max(0.0, min(1.0, mix))

    def set_reverb(self, mix=None, decay=None) -> None:
        if mix is not None:
            self.reverb_mix = max(0.0, min(1.0, mix))
        if decay is not None:
            self.reverb_decay = max(0.1, min(0.9, decay))

    def set_chorus(self, depth=None, rate=None, mix=None) -> None:
        if depth is not None:
            self.chorus_depth = max(0.0, min(1.0, depth))
        if rate is not None:
            self.chorus_rate = max(0.1, min(5.0, rate))
        if mix is not None:
            self.chorus_mix = max(0.0, min(1.0, mix))

    def _envelope(self, voice: Voice, t: float) -> float:
        a, d, s, r = self.adsr.attack, self.adsr.decay, self.adsr.sustain, self.adsr.release
        elapsed = max(0.0, t - voice.start_time)
        level = self._adsr_level(elapsed, a, d, s)
        if voice.release_time is None or t <= voice.release_time:
            return level

        rel_elapsed = t - voice.release_time
        if rel_elapsed < 0:
            return level

        release_elapsed = max(0.0, voice.release_time - voice.start_time)
        sustain_level = self._adsr_level(release_elapsed, a, d, s)
        if rel_elapsed < r:
            return sustain_level * (1 - rel_elapsed / r)
        voice.finished = True
        return 0.0

    @staticmethod
    def _adsr_level(elapsed: float, attack: float, decay: float, sustain: float) -> float:
        if elapsed < 0:
            return 0.0
        if elapsed < attack:
            return elapsed / attack if attack else 1.0
        if elapsed < attack + decay:
            return 1 - (1 - sustain) * ((elapsed - attack) / decay if decay else 1.0)
        return sustain

    def _lp_filter(self, signal: np.ndarray) -> np.ndarray:
        coeff = math.exp(-2 * math.pi * self.cutoff / SAMPLE_RATE)
        out = np.empty_like(signal)
        prev = self._last_out
        for i, x in enumerate(signal):
            prev = prev + (1 - coeff) * (x - prev) + self.resonance * (prev - self._last_out)
            out[i] = prev
            self._last_out = prev
        return out

    def _apply_delay(self, samples: np.ndarray) -> np.ndarray:
        if self.delay_mix <= 0.0 and self.delay_feedback <= 0.0:
            return samples
        delay_samples = max(1, min(self.delay_buffer.size - 1, int(self.delay_time * SAMPLE_RATE)))
        buffer = self.delay_buffer
        idx = self.delay_index
        out = np.empty_like(samples)
        for i, x in enumerate(samples):
            read_idx = (idx - delay_samples) % buffer.size
            delayed = buffer[read_idx]
            buffer[idx] = x + delayed * self.delay_feedback
            out[i] = x * (1 - self.delay_mix) + delayed * self.delay_mix
            idx = (idx + 1) % buffer.size
        self.delay_index = idx
        return out

    def _apply_chorus(self, samples: np.ndarray) -> np.ndarray:
        if self.chorus_mix <= 0.0 or self.chorus_depth <= 0.0:
            return samples
        buffer = self.chorus_buffer
        length = buffer.size
        idx = self.chorus_index
        phase = self.chorus_phase
        lfo_inc = 2 * math.pi * self.chorus_rate / SAMPLE_RATE
        depth_samples = max(1.0, self.chorus_depth * SAMPLE_RATE * 0.01)
        base_delay = SAMPLE_RATE * 0.015
        out = np.empty_like(samples)
        for i, x in enumerate(samples):
            mod = 0.5 * (1 + math.sin(phase))
            phase += lfo_inc
            if phase > 2 * math.pi:
                phase -= 2 * math.pi
            delay = base_delay + mod * depth_samples
            read_pos = (idx - delay) % length
            i0 = int(read_pos)
            frac = read_pos - i0
            i1 = (i0 + 1) % length
            delayed = buffer[i0] * (1 - frac) + buffer[i1] * frac
            out[i] = x * (1 - self.chorus_mix) + delayed * self.chorus_mix
            buffer[idx] = x
            idx = (idx + 1) % length
        self.chorus_index = idx
        self.chorus_phase = phase
        return out

    def _apply_reverb(self, samples: np.ndarray) -> np.ndarray:
        if self.reverb_mix <= 0.0:
            return samples
        wet = np.zeros_like(samples)
        for i, x in enumerate(samples):
            accum = 0.0
            for line in self.reverb_lines:
                buf = line["buffer"]
                idx = line["index"]
                delay = line["delay"] % self.reverb_buffer_len
                read_idx = (idx - delay) % self.reverb_buffer_len
                delayed = buf[read_idx]
                accum += delayed
                buf[idx] = x + delayed * self.reverb_decay
                line["index"] = (idx + 1) % self.reverb_buffer_len
            wet[i] = accum / len(self.reverb_lines)
        return samples * (1 - self.reverb_mix) + wet * self.reverb_mix

    def _update_scope(self, samples: np.ndarray) -> None:
        count = samples.size
        if count >= self.scope_buffer.size:
            self.scope_buffer[:] = samples[-self.scope_buffer.size :]
        else:
            self.scope_buffer[:-count] = self.scope_buffer[count:]
            self.scope_buffer[-count:] = samples

    def get_scope_snapshot(self) -> np.ndarray:
        with self.lock:
            data = self.scope_buffer.copy()
        peak = float(np.max(np.abs(data)))
        if peak < 1e-4:
            return data
        return (data / peak).astype(np.float32, copy=False)

    def callback(self, outdata, frames, time_info, status) -> None:
        if status:
            print(status, file=sys.stderr)

        now = time.time()
        samples = np.zeros(frames, dtype=np.float32)
        with self.lock:
            to_remove = []
            for midi, voice in self.voices.items():
                phase_inc = 2 * math.pi * voice.freq / SAMPLE_RATE
                idx = np.arange(frames)
                sine = np.sin(voice.phase + idx * phase_inc)
                saw = 2 * ((voice.phase + idx * phase_inc) / (2 * math.pi) % 1) - 1
                waveform = (1 - self.osc_mix) * sine + self.osc_mix * saw
                env = np.array([self._envelope(voice, now + i / SAMPLE_RATE) for i in range(frames)])
                samples += waveform * env * voice.velocity
                voice.phase = (voice.phase + frames * phase_inc) % (2 * math.pi)
                if voice.finished:
                    to_remove.append(midi)
            for midi in to_remove:
                self.voices.pop(midi, None)

            if self.cutoff < 7_800 or self.resonance > 0.2:
                samples = self._lp_filter(samples)

            samples = self._apply_delay(samples)
            samples = self._apply_chorus(samples)
            samples = self._apply_reverb(samples)
            samples *= self.master
            np.clip(samples, -1.0, 1.0, out=samples)
            self._update_scope(samples)

        outdata[:, 0] = samples

    def __del__(self) -> None:
        if hasattr(self, "stream") and self.stream:
            self.stream.close()


class ScopeWidget(QtWidgets.QWidget):
    """Простейший осциллограф сигнала."""

    def __init__(self, engine: SynthEngine, parent=None) -> None:
        super().__init__(parent)
        self.engine = engine
        self.setObjectName("scope")
        self.setMinimumHeight(180)
        self.samples = np.zeros(SCOPE_SAMPLES, dtype=np.float32)
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self._refresh)
        self._timer.start()

    def _refresh(self) -> None:
        self.samples = self.engine.get_scope_snapshot()
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)

        rect = self.rect().adjusted(10, 10, -10, -10)
        painter.setPen(QtGui.QPen(QtGui.QColor(57, 255, 20, 90), 1))
        painter.setBrush(QtGui.QColor(10, 24, 10, 220))
        painter.drawRoundedRect(rect, 24, 24)

        inner = rect.adjusted(16, 16, -16, -16)
        painter.setPen(QtGui.QPen(QtGui.QColor(57, 255, 20, 55), 1, QtCore.Qt.DashLine))
        painter.drawLine(inner.left(), inner.center().y(), inner.right(), inner.center().y())

        if self.samples.size < 2:
            painter.end()
            return

        painter.setClipRect(inner)
        mid = inner.center().y()
        amp = inner.height() / 2 or 1
        step = inner.width() / (self.samples.size - 1)
        path = QtGui.QPainterPath(QtCore.QPointF(inner.left(), mid - self.samples[0] * amp))
        for i, sample in enumerate(self.samples[1:], start=1):
            x = inner.left() + i * step
            y = mid - sample * amp
            path.lineTo(x, y)
        painter.setPen(QtGui.QPen(QtGui.QColor(60, 255, 120, 220), 2))
        painter.drawPath(path)
        painter.end()


class AcidDial(QtWidgets.QDial):
    """Кастомный QDial с кислотной подсветкой и всплывающим значением."""

    def __init__(self, label: str, min_val: float, max_val: float, step: float, start: float) -> None:
        super().__init__()
        self.label = label
        self.min_val = min_val
        self.max_val = max_val
        self.step = step
        total_steps = int(round((max_val - min_val) / step))
        self.setRange(0, max(1, total_steps))
        self.setValue(int(round((start - min_val) / step)))
        self.setNotchesVisible(True)
        self.valueChanged.connect(self._update_tooltip)
        self._update_tooltip()

    def value_float(self) -> float:
        span = self.maximum() - self.minimum()
        ratio = (self.value() - self.minimum()) / span if span else 0.0
        return self.min_val + ratio * (self.max_val - self.min_val)

    def _update_tooltip(self) -> None:
        self.setToolTip(f"{self.label}: {self.value_float():.2f}")


class SynthWindow(QtWidgets.QMainWindow):
    """Главное окно Acid Synth с кислотным интерфейсом и эффектами."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Acid Synth")
        self.setMinimumSize(920, 720)
        self.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)

        self.engine = SynthEngine()
        self.engine.start()

        central = QtWidgets.QWidget()
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)

        root_layout = QtWidgets.QVBoxLayout(central)
        root_layout.setContentsMargins(24, 24, 24, 24)
        root_layout.setSpacing(24)

        title = QtWidgets.QLabel("ACID SYNTH")
        title.setAlignment(QtCore.Qt.AlignCenter)
        title.setObjectName("title")
        root_layout.addWidget(title)

        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(28)
        grid.setVerticalSpacing(32)
        root_layout.addLayout(grid)

        def add_dial(row: int, col: int, label: str, min_v: float, max_v: float, step: float, start: float):
            dial = AcidDial(label, min_v, max_v, step, start)
            dial.setObjectName("dial")
            caption = QtWidgets.QLabel(label)
            caption.setAlignment(QtCore.Qt.AlignCenter)

            wrap = QtWidgets.QWidget()
            wrap.setObjectName("dialContainer")
            box = QtWidgets.QVBoxLayout(wrap)
            box.setContentsMargins(12, 12, 12, 12)
            box.addWidget(dial, alignment=QtCore.Qt.AlignCenter)
            box.addWidget(caption)

            grid.addWidget(wrap, row, col)
            return dial

        self.attack = add_dial(0, 0, "Attack", 0.005, 1.5, 0.005, 0.01)
        self.decay = add_dial(0, 1, "Decay", 0.01, 2.0, 0.01, 0.2)
        self.sustain = add_dial(0, 2, "Sustain", 0.0, 1.0, 0.01, 0.7)
        self.release = add_dial(0, 3, "Release", 0.01, 2.5, 0.01, 0.4)

        self.mix = add_dial(1, 0, "Osc Mix", 0.0, 1.0, 0.01, 0.5)
        self.cutoff = add_dial(1, 1, "Cutoff", 200.0, 8_000.0, 10.0, 1_200.0)
        self.resonance = add_dial(1, 2, "Resonance", 0.05, 0.9, 0.01, 0.2)
        self.master = add_dial(1, 3, "Master", 0.0, 1.0, 0.01, 0.6)

        self.delay_time = add_dial(2, 0, "Delay Time", 0.05, 1.0, 0.01, 0.35)
        self.delay_feedback = add_dial(2, 1, "Delay FB", 0.0, 0.95, 0.01, 0.35)
        self.delay_mix = add_dial(2, 2, "Delay Mix", 0.0, 1.0, 0.01, 0.25)
        self.reverb_mix = add_dial(2, 3, "Reverb Mix", 0.0, 1.0, 0.01, 0.3)

        self.reverb_decay = add_dial(3, 0, "Reverb Decay", 0.1, 0.9, 0.01, 0.45)
        self.chorus_depth = add_dial(3, 1, "Chorus Depth", 0.0, 1.0, 0.01, 0.35)
        self.chorus_rate = add_dial(3, 2, "Chorus Rate", 0.1, 5.0, 0.01, 0.8)
        self.chorus_mix = add_dial(3, 3, "Chorus Mix", 0.0, 1.0, 0.01, 0.25)

        self.scope = ScopeWidget(self.engine)
        root_layout.addWidget(self.scope)

        status = QtWidgets.QLabel(
            "Z-M — клавиши, Shift добавляет кислоту. Крутите ручки для саунда. Esc — выход."
        )
        status.setObjectName("status")
        status.setAlignment(QtCore.Qt.AlignCenter)
        root_layout.addWidget(status)

        self.setStyleSheet(self._styles())
        self._connect_controls()

    def _connect_controls(self) -> None:
        self.attack.valueChanged.connect(lambda: self.engine.set_adsr(attack=self.attack.value_float()))
        self.decay.valueChanged.connect(lambda: self.engine.set_adsr(decay=self.decay.value_float()))
        self.sustain.valueChanged.connect(lambda: self.engine.set_adsr(sustain=self.sustain.value_float()))
        self.release.valueChanged.connect(lambda: self.engine.set_adsr(release=self.release.value_float()))
        self.mix.valueChanged.connect(lambda: self.engine.set_mix(self.mix.value_float()))
        self.cutoff.valueChanged.connect(
            lambda: self.engine.set_filter(self.cutoff.value_float(), self.resonance.value_float())
        )
        self.resonance.valueChanged.connect(
            lambda: self.engine.set_filter(self.cutoff.value_float(), self.resonance.value_float())
        )
        self.master.valueChanged.connect(lambda: self.engine.set_master(self.master.value_float()))
        self.delay_time.valueChanged.connect(lambda: self.engine.set_delay(time=self.delay_time.value_float()))
        self.delay_feedback.valueChanged.connect(
            lambda: self.engine.set_delay(feedback=self.delay_feedback.value_float())
        )
        self.delay_mix.valueChanged.connect(lambda: self.engine.set_delay(mix=self.delay_mix.value_float()))
        self.reverb_mix.valueChanged.connect(lambda: self.engine.set_reverb(mix=self.reverb_mix.value_float()))
        self.reverb_decay.valueChanged.connect(lambda: self.engine.set_reverb(decay=self.reverb_decay.value_float()))
        self.chorus_depth.valueChanged.connect(lambda: self.engine.set_chorus(depth=self.chorus_depth.value_float()))
        self.chorus_rate.valueChanged.connect(lambda: self.engine.set_chorus(rate=self.chorus_rate.value_float()))
        self.chorus_mix.valueChanged.connect(lambda: self.engine.set_chorus(mix=self.chorus_mix.value_float()))

    def _styles(self) -> str:
        return """
            QMainWindow, QWidget#centralWidget {
                background-color: #050b05;
                background-image: radial-gradient(circle at top left, rgba(60, 255, 120, 0.08), transparent 40%),
                                  radial-gradient(circle at bottom right, rgba(0, 0, 0, 0.6), transparent 55%);
            }
            QLabel#title {
                font: 600 38px "Montserrat";
                letter-spacing: 8px;
                color: #9CFF3C;
            }
            QLabel#status {
                font: 14px "Inter";
                color: #DAFFD0;
                padding: 14px;
                border-radius: 16px;
                background: qlineargradient(
                    x1: 0, y1: 0, x2: 1, y2: 0,
                    stop: 0 rgba(60, 255, 120, 0.28),
                    stop: 1 rgba(0, 180, 60, 0.30)
                );
                border: 1px solid rgba(156, 255, 60, 0.25);
            }
            QWidget#dialContainer {
                background: rgba(12, 28, 12, 0.92);
                border-radius: 22px;
                border: 1px solid rgba(156, 255, 60, 0.35);
            }
            QWidget#dialContainer:hover {
                border: 1px solid rgba(156, 255, 60, 0.65);
            }
            QWidget#scope {
                background: transparent;
            }
            QDial#dial {
                background: transparent;
            }
            QDial#dial::groove {
                background: rgba(60, 255, 120, 0.08);
                border: 1px solid rgba(60, 255, 120, 0.25);
                border-radius: 90px;
            }
            QDial#dial::chunk {
                background: rgba(57, 255, 20, 0.55);
                border-radius: 6px;
            }
            QDial::handle {
                image: none;
                width: 18px;
                height: 18px;
                margin: -9px;
                border-radius: 9px;
                background: radial-gradient(circle at center, #FFFFFF, #39FF14);
                border: 1px solid rgba(57, 255, 20, 0.65);
            }
            QLabel {
                color: #D8FFD3;
                font: 13px "Inter";
                text-transform: uppercase;
                letter-spacing: 1px;
            }
        """

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.isAutoRepeat():
            return
        if event.key() == QtCore.Qt.Key_Escape:
            self.close()
            return
        midi = MIDI_KEYS.get(event.key())
        if midi is not None:
            velocity = 1.2 if event.modifiers() & QtCore.Qt.ShiftModifier else 1.0
            self.engine.note_on(midi, velocity)

    def keyReleaseEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.isAutoRepeat():
            return
        midi = MIDI_KEYS.get(event.key())
        if midi is not None:
            self.engine.note_off(midi)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.releaseKeyboard()
        self.engine.stop()
        super().closeEvent(event)

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        QtCore.QTimer.singleShot(0, self._ensure_keyboard_focus)

    def _ensure_keyboard_focus(self) -> None:
        if not self.isActiveWindow():
            self.activateWindow()
        self.setFocus(QtCore.Qt.ActiveWindowFocusReason)
        self.grabKeyboard()


def main() -> None:
    app = QtWidgets.QApplication(sys.argv)
    window = SynthWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
