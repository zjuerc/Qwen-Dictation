"""Windows desktop recorder and offline transcription interface."""
import audioop
from collections import deque
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import wave

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QTimer, Slot
from PySide6.QtMultimedia import QAudioFormat, QAudioSource, QMediaDevices, QtAudio
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog,
    QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QProgressBar, QPushButton,
    QVBoxLayout, QWidget,
)
from glossary import add_corrected_spellings, can_save_correction, read_glossary, save_glossary
from glossary_dialog import GlossaryDialog
from learning import Transcript, replacements

ROOT = Path(__file__).resolve().parent
MAX_SECONDS = 30 * 60
MODEL_NAMES = {"asr": "Qwen3-ASR", "clean": "Qwen3.5 Cleanup"}
MODELS_INITIALIZING = "Initializing AI models…"
MODEL_CHECK_FAILED = "Model checks failed. See the details above."


class DictationWindow(QMainWindow):
    def __init__(self, *, glossary_path=ROOT / "glossary.json"):
        super().__init__()
        self.setWindowTitle("Qwen Dictation")
        self.resize(1000, 580)
        self.session = TemporaryDirectory(prefix="qwen-dictation-")
        self.audio_path = Path(self.session.name) / "recording.wav"
        self.clean_input = Path(self.session.name) / "transcript.txt"
        self.takes = []
        self.pending_takes = deque()
        self.pending_cleanup = None
        self.glossary_path = glossary_path
        self.worker_hints = None
        self.capture = self.stream = self.wav = None
        self.recording_state = "ready"
        self.frames = 0
        self.frame_size = 0
        self.sample_rate = 1
        self.device_id = None
        self.process = None
        self.model_workers = {}
        self.keep_models_on_gpu = True
        self.gpu_memory_note = ""
        self.offloading_workers = set()
        self.residency_retry = None
        self.cpu_models = set()
        self.model_errors = {}
        self.model_fallbacks = {}
        self.job = ""
        self.worker_result = self.worker_error = None
        self.worker_log = ""
        self.worker_source = None
        self.worker_gpu_attempt = self.worker_retry_cpu = self.closing = False
        self.switching_capture = False

        self.microphone = QComboBox()
        self.record_button = QPushButton("Record", clicked=self.toggle_recording)
        self.stop_button = QPushButton("Stop", clicked=self.stop_recording)
        self.text_button = QPushButton("Save Text", clicked=self.save_text)
        self.audio_button = QPushButton("Save Audio", clicked=self.save_audio)
        self.retry_button = QPushButton("Retry Transcription", clicked=self.transcribe)
        self.retry_models_button = QPushButton("Retry Model Checks", clicked=self.preload_models)
        self.clear_button = QPushButton("Clear Session", clicked=self.clear_session)
        self.glossary_button = QPushButton("Glossary…", clicked=self.edit_glossary)
        self.transcript = Transcript(placeholderText="The cleaned transcript appears here after you stop recording.")
        self.learning_timer = QTimer(self, singleShot=True, interval=1500)
        self.learning_timer.timeout.connect(self.flush_edits)
        self.baselines = {}
        self.learned = set()
        self.selection_history = {}
        self.reset_tracking()
        for editor in self.baselines:
            editor.selectionChanged.connect(editor.remember_selection)
            editor.textChanged.connect(self.learning_timer.start)
            editor.textChanged.connect(self.update_controls)
        self.elapsed = QLabel()
        self.status = QLabel(MODELS_INITIALIZING)
        self.status.setWordWrap(True)
        self.model_status = QLabel()
        self.model_status.setTextFormat(Qt.TextFormat.PlainText)
        self.model_status.setWordWrap(True)
        self.progress = QProgressBar()
        self.progress.hide()
        self.build_layout()

        self.media = QMediaDevices(self)
        self.media.audioInputsChanged.connect(self.refresh_devices)
        self.refresh_devices()
        self.update_controls()

    def build_layout(self):
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        microphone_row = QHBoxLayout()
        label = QLabel("&Microphone")
        label.setBuddy(self.microphone)
        microphone_row.addWidget(label)
        microphone_row.addWidget(self.microphone, 1)
        microphone_row.addWidget(self.glossary_button)
        layout.addLayout(microphone_row)
        transport = QHBoxLayout()
        for widget in (self.record_button, self.stop_button, self.elapsed):
            transport.addWidget(widget)
        transport.addStretch()
        layout.addLayout(transport)

        transcript_label = QLabel("&Transcript")
        transcript_label.setBuddy(self.transcript)
        self.transcript.setAccessibleName("Transcript")
        layout.addWidget(transcript_label)
        layout.addWidget(self.transcript, 1)
        actions = QHBoxLayout()
        for button in (self.text_button, self.audio_button, self.retry_button, self.retry_models_button):
            actions.addWidget(button)
        actions.addStretch()
        actions.addWidget(self.clear_button)
        layout.addLayout(actions)
        layout.addWidget(self.model_status)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        self.setCentralWidget(central)

    def refresh_devices(self):
        selected = self.microphone.currentData()
        devices = QMediaDevices.audioInputs()
        if self.capture and all(bytes(device.id()) != self.device_id for device in devices):
            self.stop_recording(reason="Microphone disconnected. ")
        self.microphone.clear()
        if devices:
            self.microphone.addItem("System default", None)
        for device in devices:
            self.microphone.addItem(device.description(), bytes(device.id()))
        index = self.microphone.findData(selected)
        self.microphone.setCurrentIndex(max(index, 0))
        self.update_controls()

    def update_controls(self):
        active = self.recording_state in ("recording", "paused")
        busy = self.process is not None
        ready = not active and not busy
        self.record_button.setText({"recording": "Pause", "paused": "Resume"}.get(self.recording_state, "Record"))
        self.record_button.setEnabled(not busy and (active or (self.models_ready() and self.microphone.count() > 0)))
        self.stop_button.setEnabled(active)
        self.microphone.setEnabled(ready)
        self.text_button.setEnabled(ready and bool(self.transcript.toPlainText().strip()))
        self.audio_button.setEnabled(ready and bool(self.takes))
        self.retry_button.setText("Retry Cleanup" if self.pending_cleanup is not None else "Retry Transcription")
        self.retry_button.setVisible(ready and bool(self.pending_takes or self.pending_cleanup is not None))
        self.retry_models_button.setVisible(ready and bool(self.model_errors))
        self.clear_button.setEnabled(ready and bool(self.takes or self.transcript.toPlainText()))
        self.glossary_button.setEnabled(ready)
        self.transcript.setReadOnly(not ready)
        seconds = self.frames // self.sample_rate
        self.elapsed.setText(f"{seconds // 60:02}:{seconds % 60:02} / 30:00")
        self.update_model_status()

    def toggle_recording(self):
        if self.recording_state == "recording":
            self.read_audio()
            if self.recording_state != "recording":
                return
            self.recording_state = "paused"
            self.capture.suspend()
            self.status.setText("Paused")
        elif self.recording_state == "paused":
            if self.stream:
                self.stream.readAll()
            self.recording_state = "recording"
            self.capture.resume()
            self.status.setText("Recording")
        else:
            self.start_recording()
        self.update_controls()

    def start_recording(self):
        if not self.models_ready():
            self.status.setText("Wait for both model checks to pass before recording.")
            return
        if not self.flush_edits():
            return
        selected = self.microphone.currentData()
        device = QMediaDevices.defaultAudioInput()
        if selected is not None:
            device = next((item for item in QMediaDevices.audioInputs() if bytes(item.id()) == selected), None)
        if device is None or device.isNull():
            self.status.setText("No microphone is available. Connect one or check Windows microphone access.")
            return
        audio_format = QAudioFormat(device.preferredFormat())
        audio_format.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        if not device.isFormatSupported(audio_format):
            audio_format.setChannelCount(1)
        if not device.isFormatSupported(audio_format):
            self.status.setText("This microphone does not support PCM recording. Select another input.")
            return

        self.sample_rate = audio_format.sampleRate()
        self.frame_size = audio_format.bytesPerFrame()
        self.frames = 0
        self.audio_path = Path(self.session.name) / f"recording-{len(self.takes) + 1}.wav"
        try:
            self.wav = wave.open(str(self.audio_path), "wb")
            self.wav.setparams((audio_format.channelCount(), 2, self.sample_rate, 0, "NONE", "not compressed"))
        except OSError as error:
            self.release_capture()
            self.status.setText(f"Could not create the temporary recording. {error}")
            return
        self.capture = QAudioSource(device, audio_format, self)
        self.device_id = bytes(device.id())
        self.capture.stateChanged.connect(self.capture_state)
        self.recording_state = "recording"
        self.switching_capture = True
        self.stream = self.capture.start()
        self.switching_capture = False
        if self.stream is None or self.capture.error() != QtAudio.Error.NoError:
            error = self.capture.error().name
            self.release_capture()
            self.status.setText(
                f"Could not start {device.description()} ({error}). "
                "Check Windows microphone access and the selected input."
            )
            return
        self.stream.readyRead.connect(self.read_audio)
        self.pending_pcm = bytearray()
        self.status.setText("Recording")

    @Slot()
    def capture_state(self):
        if self.capture and not self.switching_capture and self.capture.state() == QtAudio.State.StoppedState:
            if self.capture.error() != QtAudio.Error.NoError:
                QTimer.singleShot(0, lambda: self.stop_recording(reason="Microphone capture was interrupted. "))

    def read_audio(self):
        if self.recording_state != "recording" or not self.stream:
            return
        self.pending_pcm.extend(bytes(self.stream.readAll()))
        remaining = MAX_SECONDS * self.sample_rate - self.frames
        frames = min(len(self.pending_pcm) // self.frame_size, remaining)
        try:
            size = frames * self.frame_size
            self.wav.writeframesraw(self.pending_pcm[:size])
            del self.pending_pcm[:size]
            self.frames += frames
        except OSError as error:
            self.release_capture()
            self.status.setText(f"Could not write the recording. {error}")
            self.update_controls()
            return
        self.update_controls()
        if self.frames == MAX_SECONDS * self.sample_rate:
            QTimer.singleShot(0, lambda: self.stop_recording(reason="30-minute limit reached. "))

    def release_capture(self):
        self.recording_state = "ready"
        if self.capture:
            self.switching_capture = True
            self.capture.stop()
            self.capture.deleteLater()
            self.switching_capture = False
            self.capture = self.stream = None
        if self.wav:
            try:
                self.wav.close()
            finally:
                self.wav = None

    def stop_recording(self, checked=False, *, reason=""):
        if not self.capture:
            return
        try:
            self.read_audio()
            self.release_capture()
        except OSError as error:
            self.status.setText(f"Could not finish recording. {error}")
            self.update_controls()
            return
        if self.frames:
            self.takes.append(self.audio_path)
            self.pending_takes.append(self.audio_path)
            self.transcribe(reason=reason)
        else:
            self.status.setText(reason + "No audio captured.")
        self.update_controls()

    def transcribe(self, checked=False, *, reason=""):
        if self.closing or self.process or not self.flush_edits():
            return
        if self.pending_cleanup is not None:
            self.start_cleanup()
        elif self.pending_takes:
            self.run_worker("asr", self.pending_takes[0], reason + "Starting transcription…")

    def start_cleanup(self):
        try:
            self.clean_input.write_text(self.pending_cleanup, encoding="utf-8")
        except OSError as error:
            self.status.setText(f"Could not stage transcript. {error}")
            self.update_controls()
            return
        self.run_worker("clean", self.clean_input, "Starting cleanup…")

    def reset_tracking(self):
        self.learning_timer.stop()
        self.learned.clear()
        self.selection_history.clear()
        self.baselines[self.transcript] = self.transcript.toPlainText()
        self.transcript.selected_pair = None

    def flush_edits(self):
        self.learning_timer.stop()
        if any(editor.composing for editor in self.baselines):
            self.learning_timer.start()
            return False
        active = set()
        for editor, before in self.baselines.items():
            after = editor.toPlainText()
            known = self.selection_history.setdefault(editor, set())
            found = replacements(before, after, editor.selected_pair)
            known.update(found)
            for old, new in known:
                if before.count(old) > after.count(old) and after.count(new) > before.count(new):
                    if any(old in a and new in b and (a, b) != (old, new) for a, b in known):
                        continue
                    found = {(a, b) for a, b in found if not (a in old and b in new)}
                    found.add((old, new))
            active.update(found)
        try:
            terms, pairs = read_glossary(self.glossary_path)
            existing = {(key, value) for key, values in pairs.items() for value in values}
            additions = {pair for pair in active - existing if can_save_correction(*pair)}
            removals = (self.learned - active) & existing
            for key, value in removals:
                pairs[key].remove(value)
                if not pairs[key]:
                    del pairs[key]
            for key, value in sorted(additions):
                pairs.setdefault(key, []).append(value)
            if additions or removals:
                vocabulary = add_corrected_spellings(terms, sorted(additions))
                save_glossary(self.glossary_path, vocabulary, pairs)
                self.status.setText("Corrections saved locally.")
            self.learned = (self.learned & active) | additions
            return True
        except (ValueError, OSError) as error:
            self.status.setText(f"Corrections could not be saved. {error}")
            return False

    def edit_glossary(self):
        if not self.flush_edits():
            return
        dialog = GlossaryDialog(self, self.glossary_path, read_glossary(self.glossary_path))
        dialog.exec()
        self.reset_tracking()
        dialog.deleteLater()

    def model_worker(self, task, force_cpu):
        key = (task, force_cpu)
        if key in self.model_workers:
            return self.model_workers[key]
        executable = ROOT / f".venv-{task}" / "Scripts" / "python.exe"
        if not executable.is_file():
            raise FileNotFoundError(f"Missing {task} environment. Run setup.ps1.")
        model = "Qwen3-ASR-0.6B" if task == "asr" else "Qwen3.5-0.8B"
        if not (ROOT / "models" / model / "revision.txt").is_file():
            raise FileNotFoundError(f"Missing model download for {model}. Run setup.ps1.")
        process = QProcess(self)
        process.model_key = key
        process.buffer = bytearray()
        process.pending_request = b""
        process.request = None
        process.resident = False
        process.loaded = False
        process.checking = False
        process.ready = False
        process.device = None
        process.startup_error = None
        process.fallback = None
        process.retry_cpu = False
        process.stderr_tail = ""
        process.check_timer = QTimer(process, singleShot=True, interval=240000)
        process.check_timer.timeout.connect(lambda: self.model_check_timed_out(process))
        self.model_workers[key] = process
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUTF8", "1")
        env.insert("HF_HOME", str(ROOT / ".cache" / "huggingface"))
        process.setProcessEnvironment(env)
        process.setWorkingDirectory(str(ROOT))
        process.started.connect(lambda: self.send_model_request(process))
        process.readyReadStandardOutput.connect(lambda: self.read_worker(process))
        process.readyReadStandardError.connect(lambda: self.read_worker_log(process))
        process.finished.connect(lambda code, status: self.model_worker_exited(process, code, status))
        process.errorOccurred.connect(lambda error: self.worker_start_error(process, error))
        arguments = ["-u", str(ROOT / "inference.py"), task, "--serve"]
        if force_cpu:
            arguments.append("--cpu")
        process.start(str(executable), arguments)
        process.check_timer.start()
        return process

    def model_check_timed_out(self, process):
        process.startup_error = "Model startup check timed out."
        process.kill()

    def preload_models(self):
        if self.closing:
            return
        self.status.setText(MODELS_INITIALIZING)
        for task in self.model_errors:
            self.cpu_models.discard(task)
            self.model_fallbacks.pop(task, None)
        self.model_errors.clear()
        for task in MODEL_NAMES:
            try:
                self.model_worker(task, task in self.cpu_models)
            except FileNotFoundError as error:
                self.model_errors[task] = str(error)
        self.update_controls()

    def models_ready(self):
        return self.residency_retry is None and not self.model_errors and all(
            (worker := self.model_workers.get((task, task in self.cpu_models))) is not None and worker.ready
            for task in MODEL_NAMES
        )

    def update_model_status(self):
        all_ready = self.models_ready()
        lines = []
        for task, label in MODEL_NAMES.items():
            process = self.model_workers.get((task, task in self.cpu_models))
            if task in self.model_errors:
                description = self.model_errors[task]
            elif process is not None and process.ready:
                device = "GPU" if process.device == "cuda:0" else "CPU"
                description = f"Ready on {device}" if all_ready else f"Check passed on {device}"
                if process.resident:
                    description += " (kept in VRAM)"
            elif process is not None and process.checking:
                description = "Running startup check…"
            else:
                description = "Loading…"
            if task in self.model_fallbacks and task not in self.model_errors:
                description += f" ({self.model_fallbacks[task][:400]})"
            lines.append(f"{label} — {description}")
        if self.gpu_memory_note:
            lines.append(self.gpu_memory_note)
        text = "\n".join(lines)
        if self.model_status.text() != text:
            self.model_status.setText(text)
        if self.status.text() in (MODELS_INITIALIZING, MODEL_CHECK_FAILED, "Ready"):
            if self.model_errors:
                self.status.setText(MODEL_CHECK_FAILED)
            elif all_ready:
                self.status.setText("Ready")
            else:
                self.status.setText(MODELS_INITIALIZING)

    def check_next_loaded_model(self):
        if (self.closing or self.process or self.residency_retry
                or any(worker.checking for worker in self.model_workers.values())):
            return
        for process in self.model_workers.values():
            if process.loaded and not process.ready:
                process.checking = True
                self.queue_model_request(process, {"check": True, "resident": self.keep_models_on_gpu})
                self.update_controls()
                return

    def send_model_request(self, process):
        if process.pending_request:
            process.write(process.pending_request)
            process.pending_request = b""

    def queue_model_request(self, process, request):
        process.request = request
        process.pending_request = (json.dumps(request) + "\n").encode("utf-8")
        if process.state() == QProcess.ProcessState.Running:
            self.send_model_request(process)

    def recover_gpu_memory(self, process, reason):
        self.keep_models_on_gpu = False
        self.gpu_memory_note = "GPU memory limit reached. Using one GPU model at a time."
        request = {**process.request, "resident": False}
        self.residency_retry = (process, request)
        self.status.setText(f"Releasing GPU memory before retrying. {reason[:280]}")
        self.offloading_workers = {worker for worker in self.model_workers.values() if worker.resident}
        for worker in self.offloading_workers:
            worker.check_timer.start()
            self.queue_model_request(worker, {"offload": True})
        self.resume_after_offload()

    def resume_after_offload(self):
        if self.closing or self.offloading_workers or self.residency_retry is None:
            return
        process, request = self.residency_retry
        self.residency_retry = None
        if self.model_workers.get(process.model_key) is process:
            self.status.setText(MODELS_INITIALIZING if request.get("check") else "Retrying with one GPU model at a time…")
            self.queue_model_request(process, request)
        self.update_controls()

    def run_worker(self, task, source, message, *, force_cpu=False):
        if self.process:
            return
        try:
            process = self.model_worker(task, force_cpu or task in self.cpu_models)
        except FileNotFoundError as error:
            self.status.setText(str(error))
            self.update_controls()
            return
        if not force_cpu:
            self.worker_hints = None
            try:
                terms, corrections = read_glossary(self.glossary_path)
                self.worker_hints = terms if task == "asr" else corrections
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "Glossary unavailable", f"Processing will continue without glossary hints. {error}")
        self.job = task
        self.worker_source = source
        self.worker_gpu_attempt = not process.model_key[1]
        self.worker_retry_cpu = False
        self.worker_result = self.worker_error = None
        self.worker_log = ""
        self.process = process
        if process.fallback:
            self.show_cpu_fallback(process.fallback)
        self.status.setText(message)
        self.progress.setRange(0, 0)
        self.progress.show()
        self.update_controls()
        self.queue_model_request(process, {
            "source": str(source), "terms": self.worker_hints or [], "resident": self.keep_models_on_gpu,
        })

    def read_worker(self, process):
        process.buffer.extend(bytes(process.readAllStandardOutput()))
        while b"\n" in process.buffer:
            line, _, rest = process.buffer.partition(b"\n")
            process.buffer = bytearray(rest)
            if not line.startswith(b"QWEN_EVENT "):
                continue
            event = json.loads(line.removeprefix(b"QWEN_EVENT "))
            task = process.model_key[0]
            if "resident" in event:
                process.resident = event["resident"]
            if event.get("offloaded"):
                process.check_timer.stop()
                self.offloading_workers.discard(process)
                self.resume_after_offload()
            if "resident_oom" in event and not self.closing:
                self.recover_gpu_memory(process, event["resident_oom"])
            if event.get("loaded"):
                process.loaded = True
                process.device = event["device"]
                QTimer.singleShot(0, self.check_next_loaded_model)
            if event.get("ready"):
                process.ready = True
                process.checking = False
                process.check_timer.stop()
                QTimer.singleShot(0, self.check_next_loaded_model)
                if not self.closing:
                    self.update_controls()
            if "fallback" in event:
                process.fallback = event["fallback"]
                self.model_fallbacks[task] = process.fallback
                if not self.closing:
                    self.update_model_status()
            if event.get("retry_cpu"):
                process.retry_cpu = True
            if "error" in event:
                process.startup_error = event["error"]
            if self.process is not process or self.closing:
                continue
            if "result" in event:
                self.worker_result = event["result"]
                process.ready = True
                process.check_timer.stop()
            if "error" in event:
                self.worker_error = event["error"]
            if "fallback" in event:
                self.show_cpu_fallback(event["fallback"])
            if event.get("gpu_attempt"):
                self.worker_gpu_attempt = True
            if event.get("retry_cpu"):
                self.worker_retry_cpu = True
            if "status" in event:
                self.status.setText(event["status"])
            if "progress" in event:
                self.progress.setRange(0, 100)
                self.progress.setValue(event["progress"])
            if "result" in event or event.get("request_finished"):
                self.complete_worker(failed="result" not in event)

    def show_cpu_fallback(self, reason):
        notice = QMessageBox(self)
        notice.setWindowTitle("GPU acceleration unavailable")
        notice.setIcon(QMessageBox.Icon.Warning)
        notice.setTextFormat(Qt.TextFormat.PlainText)
        notice.setText("Processing will continue on the CPU.")
        notice.setInformativeText(reason[:380])
        notice.setStandardButtons(QMessageBox.StandardButton.Ok)
        notice.setWindowModality(Qt.WindowModality.NonModal)
        notice.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        notice.show()

    def read_worker_log(self, process):
        output = bytes(process.readAllStandardError()).decode("utf-8", "replace")
        process.stderr_tail = (process.stderr_tail + output)[-6000:]
        if self.process is process:
            self.worker_log = (self.worker_log + output)[-6000:]

    def worker_start_error(self, process, error):
        if error == QProcess.ProcessError.FailedToStart:
            process.startup_error = process.errorString()
            self.model_worker_exited(process, -1, QProcess.ExitStatus.CrashExit)

    def model_worker_exited(self, process, exit_code, _exit_status):
        process.check_timer.stop()
        self.model_workers.pop(process.model_key, None)
        self.read_worker(process)
        self.read_worker_log(process)
        process.deleteLater()
        if self.closing:
            return
        self.offloading_workers.discard(process)
        if self.residency_retry and self.residency_retry[0] is process:
            self.residency_retry = None
        if self.process is process:
            self.worker_error = self.worker_error or process.startup_error
            if not (self.worker_retry_cpu or self.worker_gpu_attempt):
                detail = self.worker_error or process.stderr_tail.strip().split("\n")[-1] or f"Exit code {exit_code}"
                self.model_errors[process.model_key[0]] = f"Model worker stopped. {detail[:450]}"
            self.complete_worker(failed=True, exit_code=exit_code, allow_retry=True)
        else:
            task, on_cpu = process.model_key
            detail = process.startup_error or process.stderr_tail.strip().split("\n")[-1] or f"Exit code {exit_code}"
            if not on_cpu and (process.retry_cpu or (process.checking and process.device == "cuda:0")):
                self.cpu_models.add(task)
                self.model_fallbacks.setdefault(task, f"GPU check failed. {detail}")
                try:
                    self.model_worker(task, True)
                except FileNotFoundError as error:
                    self.model_errors[task] = str(error)
            else:
                self.model_errors[task] = f"Model check failed. {detail[:450]}"
            self.update_controls()
            QTimer.singleShot(0, self.check_next_loaded_model)
        self.resume_after_offload()

    def complete_worker(self, *, failed, exit_code=None, allow_retry=False):
        self.process = None
        self.progress.hide()
        if allow_retry and (self.worker_retry_cpu or (self.worker_gpu_attempt and failed)):
            if not self.worker_retry_cpu:
                detail = self.worker_error or f"Worker exit code {exit_code}"
                reason = f"NVIDIA GPU processing stopped unexpectedly. {detail}"
                self.model_fallbacks[self.job] = reason
                self.show_cpu_fallback(reason)
            self.cpu_models.add(self.job)
            self.run_worker(self.job, self.worker_source, "Continuing on CPU…", force_cpu=True)
            return
        if failed:
            detail = self.worker_error or self.worker_log.strip().split("\n")[-1] or f"Exit code {exit_code}"
            operation = "Transcription" if self.job == "asr" else "Cleanup"
            self.status.setText(f"{operation} failed. {detail[:300]}")
        elif self.job == "asr" and self.worker_result.strip():
            self.pending_cleanup = self.worker_result
            self.start_cleanup()
            return
        else:
            if self.job == "clean" and self.worker_result.strip():
                self.transcript.appendPlainText(self.worker_result.strip())
                self.reset_tracking()
                self.status.setText("Transcript updated.")
            elif self.job == "clean":
                self.status.setText("No text remained after cleanup.")
            else:
                self.status.setText("No speech was recognized in this recording.")
            self.pending_cleanup = None
            if self.pending_takes:
                self.pending_takes.popleft()
            if self.pending_takes and not self.closing:
                self.transcribe()
                return
        self.update_controls()

    def save_text(self):
        if not self.flush_edits():
            return
        chosen, _ = QFileDialog.getSaveFileName(self, "Save transcript", "transcript.txt", "Text files (*.txt)")
        if not chosen:
            return
        target = Path(chosen)
        if not target.suffix:
            target = target.with_suffix(".txt")
        if target != Path(chosen) and target.exists() and QMessageBox.question(
            self, "Replace existing file?", f"Replace {target.name}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            target.write_text(self.transcript.toPlainText(), encoding="utf-8")
        except OSError as error:
            self.status.setText(f"Text export failed. {error}")
            return
        self.status.setText(f"Saved {target.name}")

    def save_audio(self):
        if not self.flush_edits():
            return
        chosen, _ = QFileDialog.getSaveFileName(self, "Save session audio", "recording.wav", "WAV audio (*.wav)")
        if not chosen:
            return
        target = Path(chosen)
        if target.suffix.lower() != ".wav":
            target = target.with_suffix(".wav")
        try:
            export_session_audio(self.takes, target)
            self.status.setText(f"Saved {target.name}")
        except (OSError, wave.Error, audioop.error) as error:
            self.status.setText(f"Audio export failed. {error}")

    def clear_session(self):
        if not self.flush_edits():
            return
        if self.process or self.capture:
            return
        answer = QMessageBox.question(
            self, "Clear session?", "Clear all recordings and the transcript from this session?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            next_session = TemporaryDirectory(prefix="qwen-dictation-")
            self.session.cleanup()
        except OSError as error:
            self.status.setText(f"Could not clear the session. {error}")
            return
        self.session = next_session
        self.clean_input = Path(self.session.name) / "transcript.txt"
        self.takes.clear()
        self.pending_takes.clear()
        self.frames = 0
        self.pending_cleanup = None
        self.transcript.clear()
        self.reset_tracking()
        self.status.setText("Session cleared.")
        self.update_controls()

    def closeEvent(self, event):
        if self.process or self.capture:
            result = QMessageBox.question(
                self, "Close Qwen Dictation?", "Close and discard the current session?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if result != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        if not self.flush_edits():
            event.ignore()
            return
        self.closing = True
        workers = list(self.model_workers.values())
        for process in workers:
            process.kill()
        for process in workers:
            process.waitForFinished(3000)
        self.release_capture()
        self.session.cleanup()
        event.accept()


def export_session_audio(takes, target):
    if len(takes) == 1:
        shutil.copyfile(takes[0], target)
        return
    formats = []
    for take in takes:
        with wave.open(str(take), "rb") as audio:
            formats.append((audio.getnchannels(), audio.getsampwidth(), audio.getframerate()))
    convert = len(set(formats)) > 1
    channels, sample_width, rate = formats[0]
    output_format = (1, sample_width, rate) if convert else formats[0]
    with wave.open(str(target), "wb") as combined:
        combined.setparams((*output_format, 0, "NONE", "not compressed"))
        for take, (channels, sample_width, sample_rate) in zip(takes, formats):
            conversion_state = None
            with wave.open(str(take), "rb") as audio:
                while block := audio.readframes(16384):
                    if convert:
                        if channels == 2:
                            block = audioop.tomono(block, sample_width, 0.5, 0.5)
                        elif channels > 2:
                            stride = channels * sample_width
                            lanes = [block[index::stride] for index in range(sample_width)]
                            block = bytes(value for sample in zip(*lanes) for value in sample)
                        if sample_rate != rate:
                            block, conversion_state = audioop.ratecv(
                                block, sample_width, 1, sample_rate, rate, conversion_state,
                            )
                    combined.writeframesraw(block)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DictationWindow()
    window.show()
    QTimer.singleShot(0, window.preload_models)
    sys.exit(app.exec())
