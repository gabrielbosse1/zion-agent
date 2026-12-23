"""Loader-key bridge for outlet_plug's asset collider/visual cleanup.

``task_scenes.build_task_scene`` passes the library task id
(``power_insert_us_plug_wall_outlet``) to the affordance plugin loader while
the v2 benchmark task id is ``outlet_plug``.  This module forwards to the
task-local implementation in ``outlet_plug.py`` so both ids behave identically.
"""

from __future__ import annotations

import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path


def apply(body: ET.Element, prefix: str, asset_id: str) -> None:
    path = Path(__file__).with_name("outlet_plug.py")
    spec = importlib.util.spec_from_file_location("_outlet_plug_affordance_impl", path)
    if spec is None or spec.loader is None:
        return
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "apply", None)
    if callable(fn):
        fn(body, prefix, asset_id)
