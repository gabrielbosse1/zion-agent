"""Usage view: live memory/CPU monitoring, subsystem budgets, token/context accounting and model status."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..resources import MODEL_FOOTPRINTS
from . import theme
from .widgets import card, fmt_duration, label_row, muted, pill, section_title, set_pill


class UsageView(QWidget):
    """Displays resource usage, memory budgets, token usage/context window and model status."""

    def __init__(self, app: Any, parent: QWidget | None = None):
        super().__init__(parent)
        self.app = app
        self._build()
        self.refresh()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self._timer.start(1000)

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        outer.addWidget(scroll)
        content = QWidget()
        scroll.setWidget(content)
        root = QHBoxLayout(content)
        root.setContentsMargins(0, 0, 4, 0)
        root.setSpacing(10)

        # ---------------- Left: resources --------------------------------- #
        left_card, ll = card()
        ll.addWidget(section_title("Process & system resources (live)"))
        self.rss_row, self.rss_val, _ = label_row("Process RSS")
        self.peak_row, self.peak_val, _ = label_row("Peak process RSS")
        self.baseline_row, self.baseline_val, _ = label_row("Baseline RSS at startup")
        self.avail_row, self.avail_val, _ = label_row("System RAM available / total")
        self.sys_row, self.sys_val, _ = label_row("System memory used")
        self.cpu_row, self.cpu_val, _ = label_row("CPU (process / system)")
        self.threads_row, self.threads_val, _ = label_row("Threads / open files")
        self.events_row, self.events_val, _ = label_row("Events (published / stored)")
        for r in (
            self.rss_row,
            self.peak_row,
            self.baseline_row,
            self.avail_row,
            self.sys_row,
            self.cpu_row,
            self.threads_row,
            self.events_row,
        ):
            ll.addWidget(r)
        self.rss_bar = QProgressBar()
        self.rss_bar.setRange(0, 100)
        self.rss_bar.setFormat("process RSS %p%")
        ll.addWidget(self.rss_bar)
        self.sys_bar = QProgressBar()
        self.sys_bar.setRange(0, 100)
        self.sys_bar.setFormat("system RAM used %p%")
        ll.addWidget(self.sys_bar)
        self.phase_label = muted("")
        ll.addWidget(self.phase_label)

        ll.addWidget(section_title("Memory budgets (MiB) and model estimates"))
        grid = QGridLayout()
        self._budget_labels: dict[str, QLabel] = {}
        headers = ["Subsystem", "Budget", "Expected / live", "Status"]
        for c, h in enumerate(headers):
            lbl = QLabel(h)
            lbl.setObjectName("muted")
            grid.addWidget(lbl, 0, c)
        for i, (key, name) in enumerate(
            (
                ("sim", "Simulation (MuJoCo)"),
                ("cameras", "Camera pipeline"),
                ("perception", "SAM 3.1 / perception"),
                ("vla", "SmolVLA / VLA"),
                ("ui", "Desktop UI"),
            ),
            start=1,
        ):
            grid.addWidget(QLabel(name), i, 0)
            b = QLabel("-")
            b.setObjectName("mono")
            e = QLabel("-")
            e.setObjectName("mono")
            s = QLabel("-")
            grid.addWidget(b, i, 1)
            grid.addWidget(e, i, 2)
            grid.addWidget(s, i, 3)
            self._budget_labels[key] = s
            setattr(self, f"_budget_budget_{key}", b)
            setattr(self, f"_budget_est_{key}", e)
        ll.addLayout(grid)
        ll.addWidget(
            muted(
                "Budgets come from the memory section of the configuration file. Model estimates are documented figures (docs/models.md), not "
                "measurements; the benchmark script measures real usage. Nothing is loaded automatically."
            )
        )
        ll.addStretch(1)
        root.addWidget(left_card, 1)

        # ---------------- Right: LLM, context, models --------------------- #
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(10)

        llm_card, lc = card()
        lc.addWidget(section_title("Reasoning LLM: tokens & context"))
        self.llm_pill = pill("No LLM connected", "pill")
        lc.addWidget(self.llm_pill)
        for title in ("Provider", "Model", "Status"):
            w, val, _ = label_row(title)
            setattr(self, f"llm_{title.lower()}_row", w)
            setattr(self, f"llm_{title.lower()}_val", val)
            lc.addWidget(w)
        for attr, title in (
            ("llm_input", "Input tokens"),
            ("llm_output", "Output tokens"),
            ("llm_total", "Total tokens"),
            ("llm_window", "Context window capacity"),
            ("llm_util", "Context utilization"),
            ("llm_estimated", "Estimated context tokens (heuristic)"),
            ("llm_calls", "LLM calls / failures"),
            ("llm_session", "Session duration"),
        ):
            w, val, _ = label_row(title)
            setattr(self, f"{attr}_row", w)
            setattr(self, f"{attr}_val", val)
            lc.addWidget(w)
        self.llm_util_bar = QProgressBar()
        self.llm_util_bar.setRange(0, 100)
        self.llm_util_bar.setFormat("context utilization %p%")
        lc.addWidget(self.llm_util_bar)
        self.llm_note = muted("")
        lc.addWidget(self.llm_note)
        rl.addWidget(llm_card)

        models_card, mc = card()
        mc.addWidget(section_title("AI model status"))
        self.perception_status = muted("", wrap=True)
        self.perception_status.setTextFormat(Qt.TextFormat.RichText)
        self.perception_status.setMinimumHeight(52)
        self.wam_status = muted("", wrap=True)
        self.wam_status.setTextFormat(Qt.TextFormat.RichText)
        self.wam_status.setMinimumHeight(52)
        self.voice_status = muted("", wrap=True)
        self.voice_status.setTextFormat(Qt.TextFormat.RichText)
        self.voice_status.setMinimumHeight(72)
        mc.addWidget(self.perception_status)
        mc.addWidget(self.wam_status)
        mc.addWidget(self.voice_status)
        refresh = QPushButton("Refresh now")
        refresh.clicked.connect(self.refresh)
        mc.addWidget(refresh, 0)
        rl.addWidget(models_card)
        rl.addStretch(1)
        root.addWidget(right, 1)

    def refresh(self) -> None:
        app = self.app
        try:
            snap = app.monitor.snapshot()
        except Exception:  # pragma: no cover
            return
        total = snap.system_total_mb or 1.0
        self.rss_val.setText(f"{snap.process_rss_mb:.1f} MiB")
        self.peak_val.setText(f"{app.monitor.peak_rss_mb:.1f} MiB")
        self.baseline_val.setText(f"{app.monitor.baseline_rss_mb:.1f} MiB")
        self.avail_val.setText(
            f"{snap.system_available_mb:.0f} MiB / {snap.system_total_mb:.0f} MiB ({snap.system_total_mb / 1024:.1f} GiB)"
        )
        self.sys_val.setText(f"{snap.system_used_percent:.1f} %")
        self.cpu_val.setText(f"{snap.process_cpu_percent:.1f} % / {snap.system_cpu_percent:.1f} %")
        self.threads_val.setText(f"{snap.thread_count} / {snap.open_files}")
        try:
            stored = app.event_store.count()
        except Exception:
            stored = 0
        self.events_val.setText(f"{app.events.published_count} / {stored}")
        self.rss_bar.setValue(int(min(100, snap.process_rss_mb / total * 100)))
        self.sys_bar.setValue(int(round(snap.system_used_percent)))
        self.phase_label.setText(
            f"Mode: {app.config.mode} · robot: {getattr(app.robot, 'name', 'none')} · "
            f"session {app.session_id} · history samples kept: {len(app.monitor.history())}/{app.monitor._history.maxlen}"
        )

        # Budgets
        mem = app.config.memory
        budgets = {
            "sim": mem.sim_budget_mb,
            "cameras": mem.cameras_budget_mb,
            "perception": mem.perception_budget_mb,
            "vla": mem.vla_budget_mb,
            "ui": mem.ui_budget_mb,
        }
        pst = app.perception.status()
        vst = app.vla.status()
        sam_mb = MODEL_FOOTPRINTS["sam3.1"].weight_mb_by_dtype.get("bfloat16", 1603.0) + 1400.0
        vla_mb = MODEL_FOOTPRINTS["smolvla"].weight_mb_by_dtype.get("float32", 1800.0) + 1200.0
        sim_mb = 350.0 if app.engine is not None else 5.0
        cam_mb = 40.0
        estimates = {
            "sim": (f"~{sim_mb:.0f} MiB live", "loaded" if app.engine is not None else "not loaded"),
            "cameras": (f"~{cam_mb:.0f} MiB streaming", "bounded"),
            "perception": (f"SAM 3.1 local ~{sam_mb:.0f} MiB", ("loaded" if pst.get("loaded") else "not loaded")),
            "vla": (f"SmolVLA ~{vla_mb:.0f} MiB", ("loaded" if vst.get("loaded") else "not loaded")),
            "ui": ("PyQt6 process", "running"),
        }
        for key, budget in budgets.items():
            getattr(self, f"_budget_budget_{key}").setText(f"{budget}")
            est, status = estimates[key]
            getattr(self, f"_budget_est_{key}").setText(est)
            lbl = self._budget_labels[key]
            over = (key == "perception" and pst.get("loaded") and sam_mb > budget) or (
                key == "vla" and vst.get("loaded") and vla_mb > budget
            )
            lbl.setText(("⚠ over budget · " if over else "") + status)
            lbl.setStyleSheet(f"color: {theme.WARN if over else theme.MUTED};")

        # LLM / tokens
        lst = app.llm.status()
        prov = lst.get("provider", {})
        if lst.get("connected"):
            set_pill(self.llm_pill, f"LLM connected: {prov.get('name')} · {prov.get('model')}", "okPill")
        else:
            set_pill(self.llm_pill, "No LLM connected (Stage 1 does not require one)", "pill")
        self.llm_provider_val.setText(str(prov.get("name", "none")))
        self.llm_model_val.setText(str(prov.get("model") or "-"))
        self.llm_status_val.setText(str(prov.get("reason") or ("connected" if lst.get("connected") else "idle")))
        tok = lst.get("tokens", {})
        if tok.get("available"):
            self.llm_input_val.setText(f"{tok.get('input')}")
            self.llm_output_val.setText(f"{tok.get('output')}")
            self.llm_total_val.setText(f"{tok.get('total')}")
        else:
            for val in (self.llm_input_val, self.llm_output_val, self.llm_total_val):
                val.setText("Unavailable")
        window = int(lst.get("context_window") or 0)
        self.llm_window_val.setText(f"{window} tokens" if window > 0 else "Unavailable (provider does not declare it)")
        util = lst.get("context_utilization")
        if util is None:
            self.llm_util_val.setText("Unavailable")
            self.llm_util_bar.setValue(0)
        else:
            basis = "reported" if lst.get("context_used_reported") is not None else "estimated"
            self.llm_util_val.setText(f"{util * 100:.1f} % ({basis})")
            self.llm_util_bar.setValue(int(round(util * 100)))
        est_tokens = app.context_manager.estimated_tokens()
        self.llm_estimated_val.setText(f"{est_tokens} tokens (heuristic chars/4)")
        self.llm_calls_val.setText(f"{lst.get('calls', 0)} / {lst.get('failures', 0)}")
        self.llm_session_val.setText(fmt_duration(lst.get("session_duration_s", 0.0)))
        self.llm_note.setText(
            str(tok.get("note") or "Token counts are shown only when the provider reports them; nothing is fabricated.")
        )

        # Models
        def _clip(text: Any, n: int) -> str:
            raw = str(text or "")
            return raw if len(raw) <= n else raw[: n - 1].rstrip() + "…"

        self.perception_status.setText(
            f"<b>Segmentation</b> — provider <code>{pst.get('provider')}</code>, model {pst.get('model_id')}, backend "
            f"<code>{pst.get('backend_kind')}</code>, {'SAM 3.1' if pst.get('is_sam31') else 'NOT SAM 3.1'}, "
            f"{'available' if pst.get('available') else 'unavailable'}, {'loaded' if pst.get('loaded') else 'not loaded'}."
            + (f" Last latency {pst.get('last_latency_ms')} ms." if pst.get("last_latency_ms") else "")
            + f"<br><span style='color:{theme.MUTED}'>{_clip(pst.get('reason', ''), 200)}</span>"
        )
        self.wam_status.setText(
            f"<b>VLA</b> — backend <code>{vst.get('backend')}</code> ({'SmolVLA' if vst.get('is_smolvla') else 'NOT SmolVLA'}), "
            f"{'available' if vst.get('available') else 'unavailable'}, {'loaded' if vst.get('loaded') else 'not loaded'}."
            + f"<br><span style='color:{theme.MUTED}'>{_clip(vst.get('reason', ''), 200)}</span>"
        )
        vc = app.voice.status()
        self.voice_status.setText(
            f"<b>Voice</b> — wake word <code>{vc.get('wake_word')}</code>, engine {vc.get('wake_backend', {}).get('name')}, "
            f"STT {vc.get('stt_backend', {}).get('name')}, {'available' if vc.get('available') else 'unavailable'}."
            + f"<br><span style='color:{theme.MUTED}'>{_clip(vc.get('reason', ''), 220)}</span>"
        )
