"""Desktop entry point: PyQt6 application bootstrap for Zion Agent."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Launch the Zion Agent desktop UI.

    Args:
        argv: Optional CLI arguments (defaults to ``sys.argv[1:]``).

    Options:
        ``--config PATH``   YAML config file (default ``data/config.yaml`` if present).
        ``--data-dir DIR``  Override the data directory (SQLite DBs, episodes, observations).
        ``--no-connect``    Start without connecting the configured robot/simulation.
        ``--log-level``     DEBUG/INFO/WARNING (default INFO).
    """
    parser = argparse.ArgumentParser(
        prog="zion_agent", description="Zion Agent agentic robotics harness (Stage 1 desktop UI)"
    )
    parser.add_argument("--config", default=None, help="Path to config YAML (default: data/config.yaml when present)")
    parser.add_argument("--data-dir", default=None, help="Override data directory")
    parser.add_argument("--no-connect", action="store_true", help="Do not connect the configured robot at startup")
    parser.add_argument(
        "--smoke-seconds", type=float, default=0.0, help="Quit automatically after N seconds (startup smoke test)"
    )
    parser.add_argument(
        "--page", default="", help="Initial UI page (Agent, Live Sim, Environment, Usage, Configuration, Data, Testing)"
    )
    parser.add_argument(
        "--skip-setup",
        action="store_true",
        help="Start with the embedded Source setup panel collapsed (workspace is always visible)",
    )
    parser.add_argument(
        "--testing-api-port",
        type=int,
        default=0,
        help="Also start the localhost testing/POV HTTP API on this port (0 = off)",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("PIL").setLevel(logging.WARNING)

    try:
        from PyQt6.QtWidgets import QApplication
    except Exception as exc:  # pragma: no cover
        sys.stderr.write(f"PyQt6 is required for the desktop UI ({exc}). Install with: pip install PyQt6\n")
        return 2

    from ..app import HarnessApp
    from ..config import ConfigError, load_config
    from .main_window import MainWindow
    from .theme import STYLESHEET

    config_path = args.config
    if config_path is None and Path("data/config.yaml").exists():
        config_path = "data/config.yaml"
    try:
        cfg = load_config(config_path) if config_path else load_config(Path("data/config.yaml"))
    except ConfigError as exc:
        sys.stderr.write(f"Configuration error: {exc}\n")
        return 2
    if args.data_dir:
        cfg.storage.data_dir = args.data_dir

    qt_app = QApplication(sys.argv[:1])
    qt_app.setApplicationName("Zion Agent")
    qt_app.setStyleSheet(STYLESHEET)
    harness = HarnessApp(cfg, connect=not args.no_connect)
    harness.start()
    if args.testing_api_port:
        status = harness.testing.start_api(host="127.0.0.1", port=int(args.testing_api_port))
        logging.getLogger(__name__).info("Testing/POV API listening: %s", status)
    # No blocking setup gate: MainWindow always shows the live workspace and
    # embeds Source Setup in a non-blocking collapsible panel.
    window = MainWindow(harness)
    if args.skip_setup:
        window.collapse_setup()
    if args.page:
        window.select_page(args.page)
    window.show()
    if args.smoke_seconds > 0:
        from PyQt6.QtCore import QTimer

        QTimer.singleShot(int(args.smoke_seconds * 1000), qt_app.quit)
    try:
        return int(qt_app.exec())
    finally:
        harness.shutdown()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
