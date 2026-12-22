"""Loader for the upgrade_net_patch collider tweak on the source task scene."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "_upgrade_net_patch_affordance",
    Path(__file__).with_name("upgrade_net_patch.py"),
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
apply = _mod.apply
