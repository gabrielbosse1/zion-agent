"""Loader entry point for the dual_audio_headphone collider plugin.

The task compositor keys plugins by the library task id
(``dual_hold_audio_interface_insert_headphone``); the implementation lives in
the task-id-named file ``dual_audio_headphone.py`` in this directory.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_IMPL = Path(__file__).with_name("dual_audio_headphone.py")
_spec = importlib.util.spec_from_file_location("_dual_audio_headphone_aff_impl", _IMPL)
if _spec is not None and _spec.loader is not None:
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    apply = _mod.apply
else:  # pragma: no cover

    def apply(body, prefix, asset_id):  # type: ignore[no-redef]
        return None
