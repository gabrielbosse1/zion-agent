"""A Colab job must give the runtime back whether it ends, fails or hangs."""

import http.server
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts/colab_job.py"


@pytest.mark.parametrize(
    ("command", "options", "said"),
    [
        (["true"], [], "ended with exit code 0"),
        (["false"], [], "ended with exit code 1"),
        (["sleep", "60"], ["--silent-minutes", "0.05"], "wrote nothing"),
        (["sh", "-c", "while :; do echo x; sleep 1; done"], ["--max-hours", "0.001"], "ran longer"),
    ],
)
def test_the_runtime_is_released(tmp_path, command, options, said):
    released = threading.Event()

    class Manager(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path == "/unassign":
                released.set()
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Manager)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log = tmp_path / "log.txt"
    call = [sys.executable, str(SCRIPT), "--name", "t", "--max-hours", "1", "--log", str(log), *options]
    env = {**os.environ, "TBE_RUNTIME_ADDR": f"127.0.0.1:{server.server_port}"}
    job = subprocess.Popen([*call, "--", *command], env=env, start_new_session=True)
    try:
        assert released.wait(40), log.read_text()
        assert said in log.read_text()
    finally:
        os.killpg(job.pid, 9)
        # The process that guards the time limit has left the group on purpose.
        subprocess.run(["pkill", "-9", "-f", str(log)], check=False)
        job.wait()
        server.shutdown()
