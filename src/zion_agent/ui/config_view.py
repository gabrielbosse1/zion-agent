"""Configuration view: operating mode, AI providers, SAM 3.1, SmolVLA, cameras, hardware, voice, execution, memory."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import Any

from PyQt6.QtGui import QDoubleValidator
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..config import AppConfig, save_config, setting_level
from . import theme
from .widgets import TaskRunner, muted, section_title


def _get_path(cfg: Any, path: str) -> Any:
    obj = cfg
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def _set_path(cfg: Any, path: str, value: Any) -> None:
    parts = path.split(".")
    obj = cfg
    for part in parts[:-1]:
        obj = getattr(obj, part)
    setattr(obj, parts[-1], value)


class ConfigView(QWidget):
    """Form-based editor for the complete :class:`AppConfig` plus live capability controls."""

    def __init__(self, app: Any, runner: TaskRunner, parent: QWidget | None = None):
        super().__init__(parent)
        self.app = app
        self.runner = runner
        self._fields: dict[str, tuple[QWidget, str]] = {}
        self._camera_ids: list[str] = []
        self._build()
        self.load_from_config()
        self.refresh_status()

    # ------------------------------------------------------------------ #
    # Field helpers
    # ------------------------------------------------------------------ #

    def _reg(self, path: str, widget: QWidget, kind: str) -> QWidget:
        self._fields[path] = (widget, kind)
        return widget

    def _line(self, path: str, placeholder: str = "") -> QLineEdit:
        w = QLineEdit()
        w.setPlaceholderText(placeholder)
        return self._reg(path, w, "line")

    def _int(self, path: str, lo: int, hi: int, step: int = 1, suffix: str = "") -> QSpinBox:
        w = QSpinBox()
        w.setRange(lo, hi)
        w.setSingleStep(step)
        if suffix:
            w.setSuffix(suffix)
        return self._reg(path, w, "int")

    def _float(
        self, path: str, lo: float, hi: float, step: float = 0.1, decimals: int = 2, suffix: str = ""
    ) -> QDoubleSpinBox:
        w = QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setSingleStep(step)
        w.setDecimals(decimals)
        if suffix:
            w.setSuffix(suffix)
        return self._reg(path, w, "float")

    def _bool(self, path: str, text: str = "") -> QCheckBox:
        w = QCheckBox(text)
        return self._reg(path, w, "bool")

    def _combo(self, path: str, items: list[str]) -> QComboBox:
        w = QComboBox()
        w.addItems(items)
        return self._reg(path, w, "combo")

    def _list(self, path: str) -> QLineEdit:
        w = QLineEdit()
        w.setPlaceholderText("comma-separated")
        return self._reg(path, w, "list")

    def _number(self, path: str) -> QLineEdit:
        """Free-form number; spin boxes cannot show learning rates such as 2e-05."""
        w = QLineEdit()
        w.setValidator(QDoubleValidator(w))
        return self._reg(path, w, "number")

    def _add_settings(self, forms: dict[str, QFormLayout], section: Any, path: str) -> None:
        """Add one row per setting, in the form of its level; internal settings get none."""
        for f in fields(section):
            value, where, level = getattr(section, f.name), f"{path}.{f.name}", setting_level(section, f.name)
            if level == "internal":
                continue
            if is_dataclass(value):
                self._add_settings(forms, value, where)
            elif isinstance(value, bool):
                self._row(forms[level], where.removeprefix("training."), self._bool(where))
            elif isinstance(value, int):
                self._row(forms[level], where.removeprefix("training."), self._int(where, 0, 2**31 - 1))
            elif isinstance(value, float):
                self._row(forms[level], where.removeprefix("training."), self._number(where))
            elif isinstance(value, str):
                self._row(forms[level], where.removeprefix("training."), self._line(where))
            elif isinstance(value, list) and all(isinstance(v, str) for v in value):
                self._row(forms[level], where.removeprefix("training."), self._list(where))
            # Mappings (reward weights, environments) are edited in the YAML file.

    def _row(self, form: QFormLayout, label: str, widget: QWidget, tip: str = "") -> None:
        if tip:
            widget.setToolTip(tip)
        form.addRow(label, widget)

    def _labeled(self, form: QFormLayout, label: str, widget: QWidget, tip: str = "") -> None:
        self._row(form, label, widget, tip)

    # ------------------------------------------------------------------ #
    # Layout
    # ------------------------------------------------------------------ #

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 8)
        outer.setSpacing(8)
        top = QHBoxLayout()
        top.addWidget(section_title("Configuration"))
        top.addStretch(1)
        self.b_save = QPushButton("Save & apply")
        self.b_save.setObjectName("primary")
        self.b_save.clicked.connect(self.save_and_apply)
        top.addWidget(self.b_save)
        self.b_reload = QPushButton("Discard edits / reload")
        self.b_reload.clicked.connect(self.load_from_config)
        top.addWidget(self.b_reload)
        outer.addLayout(top)
        self.save_label = muted(
            "Changes apply to new requests. Robot/simulation selection and camera provisioning live in Source setup."
        )
        outer.addWidget(self.save_label)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll, 1)
        content = QWidget()
        scroll.setWidget(content)
        lay = QVBoxLayout(content)
        lay.setContentsMargins(0, 0, 6, 0)
        lay.setSpacing(10)

        # --- Operating mode ---------------------------------------------- #
        box = QGroupBox("Operating mode")
        f = QFormLayout(box)
        f.addRow("Mode", self._combo("mode", ["lightweight", "normal", "remote"]))
        f.addRow(
            "",
            muted(
                "lightweight: CPU-only, low camera resolution/FPS, bounded queues, no model loaded automatically (default, 8 GB safe). "
                "normal: higher resolution/FPS and depth recording, local models only after resource checks. "
                "remote: local UI/simulation/robot control, AI inference on remote servers. Tool and robot interfaces are identical in all modes."
            ),
        )
        lay.addWidget(box)

        # --- LLM ---------------------------------------------------------- #
        box = QGroupBox("Reasoning LLM provider (optional — not required in Stage 1)")
        f = QFormLayout(box)
        self._row(f, "Provider", self._combo("llm.provider", ["none", "openai_compatible", "anthropic", "mock"]))
        self._row(f, "Model", self._line("llm.model", "e.g. qwen2.5-coder:7b, gpt-4o-mini, claude-..."))
        self._row(
            f,
            "Base URL",
            self._line("llm.base_url", "https://api.openai.com/v1 or http://localhost:11434/v1"),
            "OpenAI-compatible endpoint (OpenAI, Ollama, vLLM, LM Studio, OpenRouter...).",
        )
        self._row(
            f,
            "API key env var",
            self._line("llm.api_key_env"),
            "Name of the environment variable holding the API key (never stored in the config file).",
        )
        self._row(
            f,
            "Context window (tokens)",
            self._int("llm.context_window", 0, 2_000_000, 1024),
            "0 = unknown; used only to display context utilisation.",
        )
        self._row(f, "Temperature", self._float("llm.temperature", 0.0, 2.0, 0.05))
        self._row(f, "Max tokens", self._int("llm.max_tokens", 16, 200_000, 128))
        self._row(f, "Request timeout (s)", self._float("llm.timeout_s", 1.0, 600.0, 5.0, 1))
        self.llm_info = muted("")
        f.addRow("", self.llm_info)
        lay.addWidget(box)

        # --- SAM 3.1 ------------------------------------------------------ #
        box = QGroupBox("SAM 3.1 visual perception")
        f = QFormLayout(box)
        self._row(
            f,
            "Provider",
            self._combo(
                "perception.provider", ["auto", "remote", "local_subprocess", "local_transformers", "fallback", "none"]
            ),
            "auto = remote if healthy, else local subprocess/local in-process when the checkpoint and RAM check pass; never silently substitutes another model. "
            "fallback = explicit classical colour segmenter (NOT SAM 3.1).",
        )
        f.addRow(
            "",
            muted(
                "SAM 3.1 is primary. 'remote' and 'local_subprocess' run the same scripts/sam_server.py (transformers Sam3Model, SAM 3.1 checkpoint). "
                "Local CPU inference was NOT usable on the 8 GB / i5 target (first 1008×1008 forward pass exceeded 14 minutes) — use remote or local_subprocess. "
                "The 'fallback' provider is a colour-region segmenter with no semantic recognition and is never presented as SAM 3.1."
            ),
        )
        self._row(f, "Remote URL", self._line("perception.remote_url", "http://127.0.0.1:8765"))
        self._row(f, "Request timeout (s)", self._float("perception.remote_timeout_s", 1.0, 3600.0, 10.0, 1))
        self._row(
            f,
            "Local model dir",
            self._line("perception.local_model_dir", "models/sam3.1"),
            "transformers-format SAM 3.1 checkpoint (model.safetensors, config.json, processor_config.json, tokenizer files).",
        )
        self._row(f, "Local dtype", self._combo("perception.local_dtype", ["auto", "float16", "bfloat16", "float32"]))
        self._row(
            f,
            "Local device",
            self._combo("perception.local_device", ["auto", "cuda", "cpu"]),
            "auto = ROCm/CUDA GPU when available (RX 6600M gfx1032 uses HSA_OVERRIDE_GFX_VERSION=10.3.0).",
        )
        self._row(
            f,
            "Required free RAM (MiB)",
            self._int("perception.required_free_ram_mb", 500, 64000, 250),
            "Admission check before loading a local model.",
        )
        self._row(
            f,
            "Allow low-memory load",
            self._bool("perception.allow_low_memory"),
            "Override the RAM check (may swap heavily or be OOM-killed).",
        )
        self._row(f, "Box threshold", self._float("perception.box_threshold", 0.0, 1.0, 0.05))
        self._row(f, "Mask threshold", self._float("perception.mask_threshold", 0.0, 1.0, 0.05))
        self._row(f, "Max masks", self._int("perception.max_masks", 1, 32))
        row = QHBoxLayout()
        for text, slot in (
            ("Refresh status", self.refresh_status),
            ("Load model", self.load_perception),
            ("Unload model", self.unload_perception),
        ):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        f.addRow("", self._wrap(row))
        self.perception_status = muted("")
        f.addRow("Status", self.perception_status)
        lay.addWidget(box)

        # --- SmolVLA ------------------------------------------------------ #
        box = QGroupBox("VLA delegation (disabled by default)")
        f = QFormLayout(box)
        self._row(
            f,
            "Backend",
            self._combo("vla.backend", ["none", "demonstration", "remote", "local"]),
            "none = disabled (default); the harness never starts a VLA backend unless you opt in here. "
            "demonstration = scripted pick-and-place controller (perception + IK), NOT SmolVLA, for exercising the delegation workflow. "
            "remote/local = SmolVLA via scripts/vla_server.py or in-process LeRobot.",
        )
        f.addRow(
            "",
            muted(
                "SmolVLA execution finishing is never treated as success: the harness marks executions as needing verification "
                "and the operator/agent must inspect fresh observations. Local SmolVLA through LeRobot has not been validated on the 8 GB CPU target."
            ),
        )
        self._row(f, "Remote URL", self._line("vla.remote_url", "http://127.0.0.1:8766"))
        self._row(f, "Checkpoint", self._line("vla.checkpoint", "lerobot/smolvla_base"))
        self._row(f, "Device", self._combo("vla.device", ["auto", "cuda", "cpu"]))
        self._row(f, "Max duration (s)", self._float("vla.max_duration_s", 1.0, 1800.0, 10.0, 0))
        self._row(f, "Max steps", self._int("vla.max_steps", 1, 10000, 5))
        self._row(f, "Control FPS", self._float("vla.control_fps", 1.0, 60.0, 1.0, 1))
        self._row(f, "Required free RAM (MiB)", self._int("vla.required_free_ram_mb", 500, 64000, 250))
        self._row(f, "Allow low-memory load", self._bool("vla.allow_low_memory"))
        row = QHBoxLayout()
        for text, slot in (
            ("Refresh status", self.refresh_status),
            ("Load model", self.load_vla),
            ("Unload model", self.unload_vla),
        ):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        f.addRow("", self._wrap(row))
        self.wam_status = muted("")
        f.addRow("Status", self.wam_status)
        lay.addWidget(box)

        # --- Cameras ------------------------------------------------------ #
        box = QGroupBox("Cameras")
        cl = QVBoxLayout(box)
        cl.addWidget(
            muted(
                "Simulation cameras are attached automatically for the selected scene. Use 'Discover RealSense' to scan for Intel RealSense devices "
                "(USB 2.0 devices only advertise reduced depth/colour modes; prefer USB 3.0). Rename cameras and associate them with a robot here."
            )
        )
        f = QFormLayout()
        self._row(f, "RealSense support", self._bool("cameras.realsense_enabled"))
        cl.addLayout(f)
        body = QHBoxLayout()
        self.camera_list = QListWidget()
        self.camera_list.setMaximumHeight(110)
        self.camera_list.currentRowChanged.connect(self._on_camera_selected)
        body.addWidget(self.camera_list, 1)
        cform = QFormLayout()
        self.cam_alias = QLineEdit()
        self.cam_robot = QComboBox()
        self.cam_enabled = QCheckBox()
        self.cam_depth = QCheckBox()
        self.cam_width = QSpinBox()
        self.cam_width.setRange(0, 4096)
        self.cam_width.setSpecialValueText("mode preset")
        self.cam_height = QSpinBox()
        self.cam_height.setRange(0, 4096)
        self.cam_height.setSpecialValueText("mode preset")
        self.cam_fps = QDoubleSpinBox()
        self.cam_fps.setRange(0.0, 120.0)
        self.cam_fps.setSpecialValueText("mode preset")
        cform.addRow("Name / alias", self.cam_alias)
        cform.addRow("Associated robot", self.cam_robot)
        cform.addRow("Enabled", self.cam_enabled)
        cform.addRow("Depth", self.cam_depth)
        cform.addRow("Width (px)", self.cam_width)
        cform.addRow("Height (px)", self.cam_height)
        cform.addRow("FPS", self.cam_fps)
        body.addLayout(cform, 1)
        cl.addLayout(body)
        row = QHBoxLayout()
        for text, slot in (
            ("Apply camera settings", self.apply_camera),
            ("Refresh list", self.refresh_cameras_form),
            ("Discover RealSense", self.discover_realsense),
        ):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        cl.addLayout(row)
        self.camera_msg = muted("")
        cl.addWidget(self.camera_msg)
        lay.addWidget(box)

        # --- Hardware ----------------------------------------------------- #
        box = QGroupBox("ReBot Arm B601-RS hardware adapter (SocketCAN)")
        f = QFormLayout(box)
        f.addRow(
            "",
            muted(
                "Physical arm: RobStride RS06 ×3 + RS00 ×4 on CAN 1 Mbps, MIT mode via motorbridge. Select 'ReBot Arm B601-RS — Physical (CAN)' in the top selector. Changing the port takes effect the next time the robot is selected."
            ),
        )
        self._row(f, "CAN interface", self._line("hardware.rebot_port", "can0"))
        self._row(f, "Command rate (Hz)", self._float("hardware.rebot_command_rate_hz", 10.0, 500.0, 10.0, 0))
        self._row(f, "Max joint velocity (deg/s)", self._float("hardware.rebot_max_velocity_deg_s", 1.0, 360.0, 5.0, 0))
        self._row(
            f,
            "Max gripper velocity (deg/s)",
            self._float("hardware.rebot_max_gripper_velocity_deg_s", 5.0, 1000.0, 10.0, 0),
        )
        self._row(f, "Fault temperature (°C)", self._float("hardware.rebot_fault_temperature_c", 40.0, 145.0, 5.0, 0))
        self._row(f, "Disable torque on disconnect", self._bool("hardware.rebot_disable_torque_on_disconnect"))
        f.addRow(
            "",
            muted(
                "⚠ The reBot B601-RS falls when motors are disabled or power is lost; emergency stop removes torque. Keep the workspace clear."
            ),
        )
        lay.addWidget(box)

        # --- Voice -------------------------------------------------------- #
        box = QGroupBox("Voice input (optional — text input always works)")
        f = QFormLayout(box)
        self._row(f, "Enable voice", self._bool("voice.enabled"))
        self._row(f, "Wake word", self._line("voice.wake_word", "Dum-E"))
        self._row(
            f,
            "Recognised variants",
            self._list("voice.wake_aliases"),
            "Comma-separated STT variants of the wake word (e.g. dummy, dum e, dumme).",
        )
        self._row(
            f,
            "Match sensitivity",
            self._float("voice.sensitivity", 0.0, 1.0, 0.05),
            "Fuzzy-match threshold: lower = more tolerant of unusual pronunciations.",
        )
        self._row(f, "Wake-word engine", self._combo("voice.backend", ["auto", "openwakeword", "porcupine", "none"]))
        self._row(
            f,
            "Custom wake model (.onnx)",
            self._line("voice.openwakeword_model_path"),
            "openWakeWord model file for a custom wake word such as 'Dum-E'.",
        )
        self._row(f, "Speech-to-text engine", self._combo("voice.stt_backend", ["auto", "faster_whisper", "none"]))
        self._row(
            f,
            "STT model",
            self._line("voice.stt_model", "base"),
            "faster-whisper model name (tiny/base/small...); runs on CPU in int8.",
        )
        self._row(f, "Language", self._combo("voice.language", ["en", "pt"]))
        self._row(f, "Input device", self._line("voice.input_device", "(default)"))
        self.voice_status = muted("")
        f.addRow("Status", self.voice_status)
        lay.addWidget(box)

        # --- Execution / memory / recording / context -------------------- #
        box = QGroupBox("Execution, memory budgets, recording & context")
        f = QFormLayout(box)
        self._row(f, "Python timeout (s)", self._float("execution.python_timeout_s", 0.5, 300.0, 1.0, 1))
        self._row(f, "Python memory limit (MiB)", self._int("execution.python_memory_mb", 64, 4096, 64))
        self._row(f, "Python max stdout (chars)", self._int("execution.python_max_output_chars", 500, 200000, 500))
        self._row(f, "Robot motion timeout (s)", self._float("execution.robot_motion_timeout_s", 1.0, 120.0, 1.0, 1))
        self._row(f, "System memory reserve (MiB)", self._int("memory.system_reserve_mb", 0, 8192, 100))
        self._row(f, "Simulation budget (MiB)", self._int("memory.sim_budget_mb", 64, 16384, 100))
        self._row(f, "Camera pipeline budget (MiB)", self._int("memory.cameras_budget_mb", 16, 8192, 50))
        self._row(f, "Perception budget (MiB)", self._int("memory.perception_budget_mb", 64, 32768, 250))
        self._row(f, "VLA budget (MiB)", self._int("memory.vla_budget_mb", 64, 32768, 250))
        self._row(f, "Record RGB frames", self._bool("recording.record_frames"))
        self._row(f, "Record depth maps", self._bool("recording.record_depth"))
        self._row(f, "JPEG quality", self._int("recording.jpeg_quality", 30, 95))
        self._row(f, "Max events kept in RAM", self._int("recording.max_events_in_memory", 100, 100000, 100))
        self._row(f, "Compact after N events", self._int("context.max_events_before_compaction", 10, 100000, 10))
        self._row(f, "Recent events kept after compaction", self._int("context.keep_recent_events", 0, 500, 5))
        self._row(f, "Context token budget (estimate)", self._int("context.token_budget", 500, 1000000, 500))
        self._row(
            f,
            "Simulation solver iterations",
            self._int("sim.solver_iterations", 10, 300, 10),
            "Takes effect the next time a simulation robot/scene is selected.",
        )
        self._row(
            f,
            "Gravity compensation",
            self._bool("sim.gravity_compensation"),
            "Takes effect the next time a simulation robot/scene is selected.",
        )
        lay.addWidget(box)

        # --- Training: generated from the settings dataclasses ------------ #
        box = QGroupBox("Training (used by the notebook and by the next training run)")
        forms = {"user": QFormLayout(box)}
        lay.addWidget(box)
        self.developer_box = QGroupBox("Training: developer settings (tick to edit)")
        self.developer_box.setCheckable(True)
        self.developer_box.setChecked(False)
        forms["developer"] = QFormLayout(self.developer_box)
        lay.addWidget(self.developer_box)
        self._add_settings(forms, self.app.config.training, "training")
        lay.addStretch(1)

    @staticmethod
    def _wrap(layout: QHBoxLayout) -> QWidget:
        w = QWidget()
        w.setLayout(layout)
        layout.setContentsMargins(0, 0, 0, 0)
        return w

    # ------------------------------------------------------------------ #
    # Load / save config
    # ------------------------------------------------------------------ #

    def load_from_config(self) -> None:
        cfg = self.app.config
        for path, (widget, kind) in self._fields.items():
            try:
                value = _get_path(cfg, path)
            except AttributeError:
                continue
            if kind in ("line", "number"):
                widget.setText(str(value))
            elif kind == "int":
                widget.setValue(int(value))
            elif kind == "float":
                widget.setValue(float(value))
            elif kind == "bool":
                widget.setChecked(bool(value))
            elif kind == "combo":
                idx = widget.findText(str(value))
                if idx < 0 and str(value):
                    # Keep values that are valid in the config but not offered in the UI (e.g. test providers).
                    widget.addItem(str(value))
                    idx = widget.findText(str(value))
                if idx >= 0:
                    widget.setCurrentIndex(idx)
            elif kind == "list":
                widget.setText(", ".join(str(v) for v in value))
        self.refresh_cameras_form()
        self.refresh_status()
        self.save_label.setText(
            "Loaded current configuration. Changes apply to new requests; robot/simulation selection and camera provisioning live in Source setup."
        )

    def build_config(self) -> Any:
        """Return a copy of the current config with all form values applied."""
        new_cfg = self.app.config.copy()
        for path, (widget, kind) in self._fields.items():
            if kind == "line":
                value: Any = widget.text().strip()
            elif kind == "int":
                value = int(widget.value())
            elif kind == "float":
                value = float(widget.value())
            elif kind == "number":
                value = float(widget.text())
            elif kind == "bool":
                value = bool(widget.isChecked())
            elif kind == "combo":
                value = widget.currentText()
            elif kind == "list":
                value = [p.strip() for p in widget.text().split(",") if p.strip()]
            else:  # pragma: no cover
                continue
            _set_path(new_cfg, path, value)
        # Rebuilding runs the same validation as loading the file.
        return AppConfig.from_dict(new_cfg.to_dict())

    def save_and_apply(self) -> None:
        try:
            new_cfg = self.build_config()
        except Exception as exc:
            self.save_label.setText(f"Invalid configuration: {exc}")
            return
        self.b_save.setEnabled(False)
        self.save_label.setText("Applying configuration …")

        def done(result: dict[str, Any]) -> None:
            self.b_save.setEnabled(True)
            if result.get("ok"):
                self.save_label.setText(
                    f"Configuration saved to {result.get('saved_to')} and applied. Camera count: {len(self.app.cameras.list_cameras())}."
                )
            else:
                self.save_label.setText(f"Applied with problems: {result.get('errors')}")
            self.refresh_status()
            self.refresh_cameras_form()

        def failed(msg: str) -> None:
            self.b_save.setEnabled(True)
            self.save_label.setText(f"Could not apply configuration: {msg}")

        self.runner.submit(lambda: self.app.replace_config(new_cfg, save=True), done, failed)

    # ------------------------------------------------------------------ #
    # Status refresh
    # ------------------------------------------------------------------ #

    def refresh_status(self) -> None:
        app = self.app
        try:
            pst = app.perception.status()
            self.perception_status.setText(
                f"{'AVAILABLE' if pst.get('available') else 'UNAVAILABLE'} · loaded: {pst.get('loaded')} · backend: {pst.get('backend_kind')} · "
                f"{'SAM 3.1' if pst.get('is_sam31') else 'NOT SAM 3.1'} · {str(pst.get('reason', ''))[:400]}"
            )
            self.perception_status.setStyleSheet(
                f"color: {theme.OK if pst.get('available') and pst.get('is_sam31') else theme.WARN if pst.get('available') else theme.DANGER};"
            )
        except Exception as exc:  # pragma: no cover
            self.perception_status.setText(f"status error: {exc}")
        try:
            vst = app.vla.status()
            self.wam_status.setText(
                f"{'AVAILABLE' if vst.get('available') else 'UNAVAILABLE'} · loaded: {vst.get('loaded')} · backend: {vst.get('backend')} · "
                f"{'SmolVLA' if vst.get('is_smolvla') else 'NOT SmolVLA'} · {str(vst.get('reason', ''))[:400]}"
            )
            self.wam_status.setStyleSheet(
                f"color: {theme.OK if vst.get('available') and vst.get('is_smolvla') else theme.WARN if vst.get('available') else theme.DANGER};"
            )
        except Exception as exc:  # pragma: no cover
            self.wam_status.setText(f"status error: {exc}")
        try:
            vc = app.voice.status()
            self.voice_status.setText(
                f"{'AVAILABLE' if vc.get('available') else 'UNAVAILABLE'} · {vc.get('reason', '')}"
            )
        except Exception as exc:  # pragma: no cover
            self.voice_status.setText(f"status error: {exc}")
        try:
            info = app.llm.status().get("provider", {})
            self.llm_info.setText(
                f"{'configured' if info.get('configured') else 'not configured'} · {info.get('reason', '')} · "
                "the harness runs fully without an LLM (Stage 1). Provider-independent layer: tool calling + structured output normalisation."
            )
        except Exception as exc:  # pragma: no cover
            self.llm_info.setText(f"status error: {exc}")

    def _run_model_action(self, label: str, fn: Any, status_label: QLabel) -> None:
        status_label.setText(f"{label} … (this may take a while)")
        status_label.setStyleSheet(f"color: {theme.WARN};")

        def done(res: Any) -> None:
            self.refresh_status()

        def failed(msg: str) -> None:
            status_label.setText(f"{label} failed: {msg}")
            status_label.setStyleSheet(f"color: {theme.DANGER};")

        self.runner.submit(fn, done, failed)

    def load_perception(self) -> None:
        self._run_model_action(
            "Loading perception model (first load can take minutes)",
            lambda: self.app.perception.load(),
            self.perception_status,
        )

    def unload_perception(self) -> None:
        self._run_model_action(
            "Unloading perception model", lambda: self.app.perception.unload(), self.perception_status
        )

    def load_vla(self) -> None:
        self._run_model_action("Loading VLA model", lambda: self.app.vla.load(), self.wam_status)

    def unload_vla(self) -> None:
        self._run_model_action("Unloading VLA model", lambda: self.app.vla.unload(), self.wam_status)

    # ------------------------------------------------------------------ #
    # Cameras
    # ------------------------------------------------------------------ #

    def refresh_cameras_form(self) -> None:
        cams = self.app.cameras.list_cameras()
        self._cameras = cams
        self.camera_list.blockSignals(True)
        self.camera_list.clear()
        for c in cams:
            self.camera_list.addItem(
                f"{c['camera_id']}  ({c.get('kind')}, {'connected' if c.get('connected') else 'not connected'})"
            )
        self.camera_list.blockSignals(False)
        self._camera_ids = [c["camera_id"] for c in cams]
        if cams:
            self.camera_list.setCurrentRow(0)
            self._on_camera_selected(0)
        self.cam_robot.clear()
        self.cam_robot.addItem("(not associated)", "")
        seen_robot_ids: set[str] = set()
        for a in self.app.list_arms() if hasattr(self.app, "list_arms") else []:
            rid = str(a.get("robot_id") or "")
            if not rid or rid in seen_robot_ids:
                continue
            seen_robot_ids.add(rid)
            self.cam_robot.addItem(f"arm {a.get('arm_id', 'main')} · {rid}", rid)
        for r in self.app.list_robots():
            if r["robot_id"] in seen_robot_ids:
                continue
            self.cam_robot.addItem(r["label"], r["robot_id"])
            seen_robot_ids.add(r["robot_id"])

    def _on_camera_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._cameras):
            return
        c = self._cameras[row]
        conf = c.get("configured", {})
        self.cam_alias.setText(str(c.get("alias", "")))
        idx = self.cam_robot.findData(str(c.get("robot_id", "")))
        self.cam_robot.setCurrentIndex(idx if idx >= 0 else 0)
        self.cam_enabled.setChecked(bool(conf.get("enabled", True)))
        self.cam_depth.setChecked(bool(conf.get("depth", True)))
        self.cam_width.setValue(int(conf.get("width", 0)))
        self.cam_height.setValue(int(conf.get("height", 0)))
        self.cam_fps.setValue(float(conf.get("fps", 0.0)))

    def apply_camera(self) -> None:
        row = self.camera_list.currentRow()
        if row < 0 or row >= len(self._camera_ids):
            self.camera_msg.setText("Select a camera first.")
            return
        cid = self._camera_ids[row]
        fields = {
            "alias": self.cam_alias.text().strip(),
            "robot_id": self.cam_robot.currentData() or "",
            "enabled": self.cam_enabled.isChecked(),
            "depth": self.cam_depth.isChecked(),
            "width": int(self.cam_width.value()),
            "height": int(self.cam_height.value()),
            "fps": float(self.cam_fps.value()),
        }
        try:
            self.app.cameras.set_override(cid, **fields)
            path = save_config(self.app.config)
            self.camera_msg.setText(f"Saved camera {cid}: {fields} (config written to {path}).")
            self.refresh_cameras_form()
        except Exception as exc:
            self.camera_msg.setText(f"Could not update camera: {exc}")

    def discover_realsense(self) -> None:
        self.camera_msg.setText("Scanning for Intel RealSense devices …")

        def done(res: dict[str, Any]) -> None:
            devs = res.get("devices", [])
            if res.get("error"):
                self.camera_msg.setText(f"RealSense: {res['error']} (added: {res.get('added')})")
            else:
                desc = "; ".join(f"{d.get('name')} sn {d.get('serial')} USB {d.get('usb_type')}" for d in devs)
                self.camera_msg.setText(f"Found {len(devs)} RealSense device(s): {desc} · added: {res.get('added')}")
            self.refresh_cameras_form()

        self.runner.submit(
            lambda: self.app.cameras.discover_realsense(add=True),
            done,
            lambda msg: self.camera_msg.setText(f"Discovery failed: {msg}"),
        )
