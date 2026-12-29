"""MuJoCo Menagerie robot catalog and sparse (non-cloning) asset retrieval.

The upstream repository ``google-deepmind/mujoco_menagerie`` is used as a
*model source* only.  We never ``git clone`` the repository: the fetcher reads
the Git tree listing through the GitHub API, selects the files belonging to
one robot directory and downloads those blobs from ``raw.githubusercontent.com``
(verifying each blob's Git SHA-1).  Only the requested robot directory is
stored locally, so the full repository is never downloaded.

Asset lookup order
------------------
1. Vendored offline copy under ``sim/assets/menagerie/<repo_dir>`` (shipped
   with the package for the robots covered by the offline compatibility tests).
2. Local cache under ``ZION_AGENT_MENAGERIE_CACHE`` (default
   ``~/.cache/zion_agent/menagerie``) keyed by the pinned repository ref.
3. Optional on-demand fetch from GitHub (disabled with ``allow_fetch=False``
   or when the environment variable ``ZION_AGENT_MENAGERIE_OFFLINE=1`` is set).

All metadata records the upstream directory, pinned ref, blob hashes and
license file so provenance is auditable.  No model weights are downloaded and
nothing is imported from the repository.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import requests

try:  # Linux/macOS; Windows falls back to the in-process lock below.
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

MENAGERIE_OWNER = "google-deepmind"
MENAGERIE_REPO = "google-deepmind/mujoco_menagerie"
# Pinned upstream commit used for reproducible downloads/tests.  Callers may
# pass another ref (branch/tag/SHA) explicitly.
DEFAULT_REF = "a1fdbbd299fac0ac63c22b273f7eda270aed728b"
GITHUB_API = "https://api.github.com"
RAW_BASE = "https://raw.githubusercontent.com"

MANIFEST_NAME = ".zion_agent_menagerie.json"
VENDORED_ROOT = Path(__file__).resolve().parent / "assets" / "menagerie"


class MenagerieError(Exception):
    """Structured error raised by the Menagerie catalog/fetcher."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


@dataclass(frozen=True)
class MenagerieRobotInfo:
    """Catalog entry for one compatible MuJoCo Menagerie robot arm.

    Attributes:
        model_id: Registry model id (also used in ``sim://<model_id>/<scene>``).
        repo_dir: Directory inside the Menagerie repository.
        entry_xml: Entry MJCF file relative to ``repo_dir``.
        label: Human-readable display name.
        manufacturer: Upstream manufacturer / project.
        description: Short description shown in discovery/capabilities.
        tags: Capability tags (``parallel_jaw``, ``6dof``, ``camera`` ...).
        license: SPDX-style license label of the upstream model directory.
        estimated_size_mb: Approximate download size of the robot directory.
        notes: Caveats shown to the user/model.
    """

    model_id: str
    repo_dir: str
    entry_xml: str
    label: str
    manufacturer: str
    description: str
    tags: tuple[str, ...] = ()
    license: str = "See upstream LICENSE"
    estimated_size_mb: float = 0.0
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _entry(
    model_id: str,
    repo_dir: str,
    entry_xml: str,
    label: str,
    manufacturer: str,
    description: str,
    *,
    tags: Iterable[str] = (),
    size_mb: float = 0.0,
    notes: Iterable[str] = (),
) -> MenagerieRobotInfo:
    return MenagerieRobotInfo(
        model_id=model_id,
        repo_dir=repo_dir,
        entry_xml=entry_xml,
        label=label,
        manufacturer=manufacturer,
        description=description,
        tags=tuple(tags),
        estimated_size_mb=float(size_mb),
        notes=tuple(notes),
    )


# Curated catalog of fixed-base manipulator arms in MuJoCo Menagerie.  The
# introspector derives joints, actuators, grippers, TCP frames and cameras
# automatically from each MJCF; this table only adds discovery metadata and
# selects the canonical entry MJCF (several directories ship MJX/scene variants).
MENAGERIE_ROBOTS: dict[str, MenagerieRobotInfo] = {
    "franka_emika_panda": _entry(
        "franka_emika_panda",
        "franka_emika_panda",
        "panda.xml",
        "Franka Emika Panda",
        "Franka Emika",
        "7-DOF research arm with a tendon-coupled parallel-jaw gripper.",
        tags=("7dof", "parallel_jaw", "tendon_gripper", "position_servo"),
        size_mb=36.6,
    ),
    "universal_robots_ur5e": _entry(
        "universal_robots_ur5e",
        "universal_robots_ur5e",
        "ur5e.xml",
        "Universal Robots UR5e",
        "Universal Robots",
        "6-DOF collaborative arm (no end effector attached).",
        tags=("6dof", "no_gripper", "position_servo"),
        size_mb=33.0,
    ),
    "universal_robots_ur10e": _entry(
        "universal_robots_ur10e",
        "universal_robots_ur10e",
        "ur10e.xml",
        "Universal Robots UR10e",
        "Universal Robots",
        "Long-reach 6-DOF collaborative arm (no end effector attached).",
        tags=("6dof", "no_gripper", "position_servo"),
        size_mb=35.3,
    ),
    "kuka_iiwa_14": _entry(
        "kuka_iiwa_14",
        "kuka_iiwa_14",
        "iiwa14.xml",
        "KUKA LBR iiwa 14",
        "KUKA",
        "7-DOF torque-dense collaborative arm (no gripper attached).",
        tags=("7dof", "no_gripper", "position_servo"),
        size_mb=7.2,
    ),
    "kinova_gen3": _entry(
        "kinova_gen3",
        "kinova_gen3",
        "gen3.xml",
        "Kinova Gen3",
        "Kinova",
        "7-DOF arm with wrist camera and pinch site.",
        tags=("7dof", "no_gripper", "position_servo", "wrist_camera"),
        size_mb=7.4,
    ),
    "ufactory_xarm7": _entry(
        "ufactory_xarm7",
        "ufactory_xarm7",
        "xarm7.xml",
        "UFactory xArm 7",
        "UFactory",
        "7-DOF arm with a tendon-coupled gripper.",
        tags=("7dof", "parallel_jaw", "tendon_gripper", "position_servo"),
        size_mb=6.3,
    ),
    "ufactory_lite6": _entry(
        "ufactory_lite6",
        "ufactory_lite6",
        "lite6.xml",
        "UFactory Lite 6",
        "UFactory",
        "Compact 6-DOF arm (no gripper in the base entry model).",
        tags=("6dof", "no_gripper", "position_servo"),
        size_mb=6.9,
    ),
    "robotstudio_so101": _entry(
        "robotstudio_so101",
        "robotstudio_so101",
        "so101.xml",
        "SO-101 Robot Arm",
        "The Robot Studio",
        "Low-cost 5-DOF arm with a 1-DOF gripper, wrist camera and TCP frame.",
        tags=("5dof", "parallel_jaw", "position_servo", "wrist_camera"),
        size_mb=19.2,
    ),
    "trs_so_arm100": _entry(
        "trs_so_arm100",
        "trs_so_arm100",
        "so_arm100.xml",
        "SO-ARM100",
        "TheRobotStudio",
        "Low-cost 5-DOF arm with a 1-DOF gripper.",
        tags=("5dof", "parallel_jaw", "position_servo"),
        size_mb=3.9,
    ),
    "low_cost_robot_arm": _entry(
        "low_cost_robot_arm",
        "low_cost_robot_arm",
        "low_cost_robot_arm.xml",
        "Low-Cost Robot Arm",
        "Alexander Koch",
        "5-DOF 3D-printed arm with a 1-DOF gripper.",
        tags=("5dof", "parallel_jaw", "position_servo"),
        size_mb=7.3,
    ),
    "agilex_piper": _entry(
        "agilex_piper",
        "agilex_piper",
        "piper.xml",
        "AgileX Piper",
        "AgileX Robotics",
        "6-DOF lightweight arm with a parallel gripper.",
        tags=("6dof", "parallel_jaw", "position_servo"),
        size_mb=34.6,
    ),
    "arx_l5": _entry(
        "arx_l5",
        "arx_l5",
        "arx_l5.xml",
        "ARX L5",
        "ARX",
        "6-DOF arm with a parallel gripper.",
        tags=("6dof", "parallel_jaw", "position_servo"),
        size_mb=12.7,
    ),
    "trossen_wx250s": _entry(
        "trossen_wx250s",
        "trossen_wx250s",
        "wx250s.xml",
        "Trossen WidowX 250S",
        "Trossen Robotics",
        "6-DOF WidowX arm with a coupled parallel-jaw gripper.",
        tags=("6dof", "parallel_jaw", "position_servo"),
        size_mb=1.8,
    ),
    "trossen_vx300s": _entry(
        "trossen_vx300s",
        "trossen_vx300s",
        "vx300s.xml",
        "Trossen ViperX 300S",
        "Trossen Robotics",
        "6-DOF ViperX arm with a coupled parallel-jaw gripper.",
        tags=("6dof", "parallel_jaw", "position_servo"),
        size_mb=2.8,
    ),
    "unitree_z1": _entry(
        "unitree_z1",
        "unitree_z1",
        "z1.xml",
        "Unitree Z1",
        "Unitree Robotics",
        "6-DOF lightweight arm (no gripper in the base entry model).",
        tags=("6dof", "no_gripper", "position_servo"),
        size_mb=13.5,
    ),
    "fanuc_crx5ia": _entry(
        "fanuc_crx5ia",
        "fanuc_crx5ia",
        "crx5ia.xml",
        "FANUC CRX-5iA",
        "FANUC",
        "6-DOF collaborative robot arm (no gripper attached).",
        tags=("6dof", "no_gripper", "position_servo"),
        size_mb=7.6,
    ),
    "flexiv_rizon4": _entry(
        "flexiv_rizon4",
        "flexiv_rizon4",
        "flexiv_rizon4.xml",
        "Flexiv Rizon 4",
        "Flexiv",
        "7-DOF adaptive collaborative arm (no gripper attached).",
        tags=("7dof", "no_gripper", "position_servo"),
        size_mb=5.8,
    ),
    "flexiv_rizon4s": _entry(
        "flexiv_rizon4s",
        "flexiv_rizon4s",
        "flexiv_rizon4s.xml",
        "Flexiv Rizon 4s",
        "Flexiv",
        "7-DOF adaptive collaborative arm (no gripper attached).",
        tags=("7dof", "no_gripper", "position_servo"),
        size_mb=5.3,
    ),
    "robotis_omy_3m": _entry(
        "robotis_omy_3m",
        "robotis_omy_3m",
        "omy_3m.xml",
        "ROBOTIS OMY 3M",
        "ROBOTIS",
        "6-DOF open manipulator arm with an attachment site.",
        tags=("6dof", "no_gripper", "position_servo"),
        size_mb=18.6,
    ),
    "i2rt_yam": _entry(
        "i2rt_yam",
        "i2rt_yam",
        "yam.xml",
        "i2rt YAM",
        "i2rt",
        "6-DOF arm with a parallel gripper and TCP/grasp sites.",
        tags=("6dof", "parallel_jaw", "position_servo"),
        size_mb=9.0,
    ),
    "dynamixel_2r": _entry(
        "dynamixel_2r",
        "dynamixel_2r",
        "dynamixel_2r.xml",
        "Dynamixel 2R",
        "ROBOTIS",
        "Minimal 2-DOF planar arm used to test non-anthropomorphic kinematic chains.",
        tags=("2dof", "no_gripper", "position_servo"),
        size_mb=5.7,
    ),
    "google_robot": _entry(
        "google_robot",
        "google_robot",
        "robot.xml",
        "Google Everyday Robot",
        "Google DeepMind",
        "Mobile manipulator arm with a two-finger gripper (fixed-base adaptation).",
        tags=("6dof", "parallel_jaw", "position_servo", "mobile_platform"),
        size_mb=7.3,
        notes=("Upstream model includes a mobile base; the simulation mounts the arm as a fixed base.",),
    ),
    "seeed_rebot_devarm": _entry(
        "seeed_rebot_devarm",
        "seeed_rebot_devarm",
        "seeed_rebot_devarm.xml",
        "Seeed reBot DevArm",
        "Seeed Studio",
        "6-DOF developer arm with a parallel-jaw gripper from the Menagerie collection.",
        tags=("6dof", "parallel_jaw", "position_servo"),
        size_mb=15.1,
    ),
    "rethink_robotics_sawyer": _entry(
        "rethink_robotics_sawyer",
        "rethink_robotics_sawyer",
        "sawyer.xml",
        "Rethink Robotics Sawyer",
        "Rethink Robotics",
        "7-DOF collaborative arm (no gripper attached).",
        tags=("7dof", "no_gripper", "position_servo"),
        size_mb=32.0,
    ),
}

# Robots vendored under ``sim/assets/menagerie`` for offline use/tests.
VENDORED_MODELS: tuple[str, ...] = (
    "franka_emika_panda",
    "universal_robots_ur5e",
    "kuka_iiwa_14",
    "kinova_gen3",
    "robotstudio_so101",
    "trs_so_arm100",
    "trossen_wx250s",
    "dynamixel_2r",
    "ufactory_lite6",
)


def list_catalog() -> list[MenagerieRobotInfo]:
    """Return catalog entries in deterministic model-id order."""
    return [MENAGERIE_ROBOTS[k] for k in sorted(MENAGERIE_ROBOTS)]


def get_catalog_info(model_id: str) -> MenagerieRobotInfo:
    """Return catalog info for ``model_id`` or raise ``KeyError``."""
    key = str(model_id).strip()
    if key not in MENAGERIE_ROBOTS:
        raise KeyError(f"Unknown MuJoCo Menagerie model {model_id!r}. Available: {sorted(MENAGERIE_ROBOTS)}")
    return MENAGERIE_ROBOTS[key]


def cache_root() -> Path:
    """Local cache directory for fetched Menagerie robot directories."""
    env = os.environ.get("ZION_AGENT_MENAGERIE_CACHE", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "zion_agent" / "menagerie"


def vendored_root() -> Path:
    """Directory containing offline vendored Menagerie robot directories."""
    env = os.environ.get("ZION_AGENT_MENAGERIE_VENDORED", "").strip()
    return Path(env).expanduser() if env else VENDORED_ROOT


_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


@contextmanager
def _cache_lock(path: Path) -> Iterator[None]:
    """Serialize cache validation/replacement across threads and worker processes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    key = str(path.resolve())
    with _LOCKS_GUARD:
        local = _LOCKS.setdefault(key, threading.Lock())
    with local:
        handle = path.open("a+b")
        try:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            yield
        finally:
            if fcntl is not None:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except OSError:  # pragma: no cover - closing drops it anyway
                    pass
            handle.close()


def _xml_assets_exist(directory: Path, entry_xml: str) -> bool:
    """Check files referenced by the MJCF, including included XML and meshdir paths.

    A manifest can be stale or written before an upstream file was added; checking the
    XML references catches a half-materialized cache before MuJoCo tries to compile it.
    Unparseable fixtures are left to the manifest file check.
    """
    import xml.etree.ElementTree as ET

    xml_path = directory / entry_xml
    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return True

    def exists(base: Path, raw: str | None) -> bool:
        value = str(raw or "").strip()
        if not value or value.startswith(("http://", "https://", "package://")):
            return True
        path = Path(value)
        return path.is_file() if path.is_absolute() else (base / path).is_file()

    compiler = root.find("compiler")
    meshdir = compiler.get("meshdir", "") if compiler is not None else ""
    texturedir = compiler.get("texturedir", "") if compiler is not None else ""
    assetdir = compiler.get("assetdir", "") if compiler is not None else ""
    mesh_base = xml_path.parent / (meshdir or assetdir) if (meshdir or assetdir) else xml_path.parent
    texture_base = (
        xml_path.parent / (texturedir or assetdir or meshdir)
        if (texturedir or assetdir or meshdir)
        else xml_path.parent
    )

    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1]
        raw = element.get("file")
        if tag == "include" and raw:
            included = xml_path.parent / raw if not Path(raw).is_absolute() else Path(raw)
            if not included.is_file():
                return False
        elif tag in ("mesh", "skin", "hfield") and raw:
            if not exists(mesh_base, raw):
                return False
        elif tag == "texture" and raw:
            if not exists(texture_base, raw):
                return False
    return True


def _cached_entry_xml(directory: Path, entry_xml: str) -> str:
    """Entry MJCF for a cached directory, including uncataloged model directories."""
    if entry_xml:
        return entry_xml
    try:
        data = json.loads((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
    except Exception:
        return ""
    return str(data.get("entry_xml") or "")


def _manifest_valid(directory: Path, entry_xml: str) -> bool:
    manifest = directory / MANIFEST_NAME
    if not (directory / entry_xml).is_file() or not manifest.is_file():
        return False
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except Exception:
        return False
    files = data.get("files")
    if not isinstance(files, dict) or not files:
        return False
    if not all((directory / rel).is_file() for rel in files):
        return False
    return _xml_assets_exist(directory, entry_xml)


def local_model_dir(model_id: str, *, ref: str | None = None) -> Path | None:
    """Return an existing vendored/cached robot directory, or ``None``.

    Never performs network I/O.
    """
    info = get_catalog_info(model_id)
    vend = vendored_root() / info.repo_dir
    if _manifest_valid(vend, info.entry_xml):
        return vend
    r = ref or DEFAULT_REF
    cached = cache_root() / r / info.repo_dir
    if _manifest_valid(cached, info.entry_xml):
        return cached
    return None


def is_model_available(model_id: str, *, ref: str | None = None, allow_fetch: bool = True) -> tuple[bool, str]:
    """Whether assets for ``model_id`` are locally available (or fetchable)."""
    try:
        get_catalog_info(model_id)
    except KeyError as exc:
        return False, str(exc)
    path = local_model_dir(model_id, ref=ref)
    if path is not None:
        return True, f"local assets: {path}"
    offline = os.environ.get("ZION_AGENT_MENAGERIE_OFFLINE", "").strip() in ("1", "true", "True", "yes")
    if not allow_fetch or offline:
        return False, (
            "MuJoCo Menagerie assets are not cached locally and network fetching is disabled "
            "(run fetch_menagerie_model() or unset ZION_AGENT_MENAGERIE_OFFLINE)"
        )
    return True, "assets will be fetched on demand from MuJoCo Menagerie (GitHub)"


def _git_blob_sha(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "zion_agent-menagerie-fetcher/1.0"})
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        s.headers["Authorization"] = f"Bearer {token}"
    return s


def _tree_cache_path(ref: str) -> Path:
    return cache_root() / ref / ".tree.json"


def fetch_tree(ref: str | None = None, *, timeout_s: float = 30.0) -> list[dict[str, Any]]:
    """Fetch (or read cached) recursive Git tree listing for ``ref``.

    Only metadata is retrieved (one API call); no repository clone occurs.
    """
    r = ref or DEFAULT_REF
    cache_path = _tree_cache_path(r)
    if cache_path.is_file():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(data.get("tree"), list):
                return data["tree"]
        except Exception:
            pass
    url = f"{GITHUB_API}/repos/{MENAGERIE_REPO}/git/trees/{r}?recursive=1"
    sess = _session()
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            resp = sess.get(url, timeout=timeout_s)
            if resp.status_code == 429 or (resp.status_code == 403 and "rate limit" in resp.text.lower()):
                raise MenagerieError(
                    "rate_limited",
                    "GitHub API rate limit reached while listing MuJoCo Menagerie. "
                    "Set GITHUB_TOKEN or use already cached/vendored assets.",
                    {"url": url},
                )
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data.get("tree"), list):
                raise MenagerieError("invalid_tree", f"Unexpected Git tree response for {MENAGERIE_REPO}@{r}")
            if data.get("truncated"):
                raise MenagerieError("truncated_tree", "GitHub tree listing was truncated; cannot fetch selectively.")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps({"ref": r, "tree": data["tree"]}), encoding="utf-8")
            tmp.replace(cache_path)
            return data["tree"]
        except MenagerieError:
            raise
        except Exception as exc:  # network errors
            last_exc = exc
            time.sleep(0.5 * (attempt + 1))
    raise MenagerieError("network_error", f"Could not list MuJoCo Menagerie tree: {last_exc}", {"url": url})


def list_remote_models(ref: str | None = None) -> list[str]:
    """List top-level robot directories that contain an MJCF file.

    Requires the tree listing (cached locally after first call).  Does not
    download any robot assets.
    """
    tree = fetch_tree(ref)
    dirs: set[str] = set()
    for entry in tree:
        if entry.get("type") != "blob":
            continue
        path = str(entry.get("path", ""))
        parts = path.split("/")
        if len(parts) == 2 and parts[1].endswith(".xml"):
            dirs.add(parts[0])
    return sorted(dirs)


def _download_blob(path: str, ref: str, expected_sha: str | None, *, timeout_s: float = 60.0) -> bytes:
    url = f"{RAW_BASE}/{MENAGERIE_REPO}/{ref}/{path}"
    sess = _session()
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            resp = sess.get(url, timeout=timeout_s)
            resp.raise_for_status()
            data = resp.content
            if expected_sha and _git_blob_sha(data) != expected_sha:
                raise MenagerieError(
                    "checksum_mismatch",
                    f"Downloaded blob {path!r} failed Git SHA-1 verification.",
                    {"path": path, "expected": expected_sha, "actual": _git_blob_sha(data)},
                )
            return data
        except MenagerieError:
            raise
        except Exception as exc:
            last_exc = exc
            time.sleep(0.4 * (attempt + 1))
    raise MenagerieError("network_error", f"Could not download {path!r}: {last_exc}", {"path": path, "url": url})


def fetch_menagerie_model(
    model_id: str,
    *,
    ref: str | None = None,
    cache_dir: str | Path | None = None,
    allow_network: bool = True,
    max_workers: int = 6,
) -> Path:
    """Ensure one Menagerie robot directory is available locally.

    Args:
        model_id: Catalog model id (e.g. ``"franka_emika_panda"``) or an
            upstream robot directory name present in the repository tree.
        ref: Git ref/SHA to fetch (defaults to :data:`DEFAULT_REF`).
        cache_dir: Override cache root (useful for Colab / tests).
        allow_network: When False only vendored/cached copies are accepted.
        max_workers: Parallel raw-file downloads for this single robot.

    Returns:
        Path to the local robot directory containing the entry MJCF and assets.

    Raises:
        MenagerieError: ``not_found``, ``offline``, ``network_error``,
            ``checksum_mismatch`` or ``rate_limited``.
    """
    r = ref or DEFAULT_REF
    info = MENAGERIE_ROBOTS.get(str(model_id).strip())
    if info is not None:
        repo_dir, entry_xml = info.repo_dir, info.entry_xml
    else:
        repo_dir, entry_xml = str(model_id).strip(), ""
    # Existing vendored/cached copy (respect custom cache_dir).
    if info is not None:
        vend = vendored_root() / info.repo_dir
        if _manifest_valid(vend, info.entry_xml):
            return vend
    root = Path(cache_dir).expanduser() if cache_dir is not None else cache_root()
    cached = root / r / repo_dir
    cached_entry = _cached_entry_xml(cached, entry_xml)
    if cached_entry and _manifest_valid(cached, cached_entry):
        return cached
    offline = os.environ.get("ZION_AGENT_MENAGERIE_OFFLINE", "").strip() in ("1", "true", "True", "yes")
    if not allow_network or offline:
        raise MenagerieError(
            "offline",
            f"Model {model_id!r} is not available locally and network fetching is disabled.",
            {"model_id": model_id, "cache": str(cached)},
        )
    # Two RL workers can request the same model simultaneously. Without this lock both
    # download into private temp directories and each removes/replaces the shared cache,
    # so one worker can compile while the other deletes its assets.
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / f".{repo_dir}.lock"
    with _cache_lock(lock_path):
        # Another process may have finished while this one waited for the lock.
        cached_entry = _cached_entry_xml(cached, entry_xml)
        if cached_entry and _manifest_valid(cached, cached_entry):
            return cached
        offline = os.environ.get("ZION_AGENT_MENAGERIE_OFFLINE", "").strip() in ("1", "true", "True", "yes")
        if not allow_network or offline:
            raise MenagerieError(
                "offline",
                f"Model {model_id!r} is not available locally and network fetching is disabled.",
                {"model_id": model_id, "cache": str(cached)},
            )
        tree = fetch_tree(r)
        prefix = f"{repo_dir}/"
        blobs = [e for e in tree if e.get("type") == "blob" and str(e.get("path", "")).startswith(prefix)]
        if not blobs:
            raise MenagerieError(
                "not_found",
                f"Robot directory {repo_dir!r} not found in {MENAGERIE_REPO}@{r}.",
                {"repo_dir": repo_dir, "ref": r},
            )
        # Validate entry XML if not cataloged.
        paths = [str(e["path"]) for e in blobs]
        if not entry_xml:
            candidates = sorted(p for p in paths if p.count("/") == 1 and p.endswith(".xml"))
            if not candidates:
                raise MenagerieError("no_entry_xml", f"No entry MJCF found in {repo_dir!r}.", {"files": paths})
            entry_xml = Path(candidates[0]).name

        tmp_dir = Path(tempfile.mkdtemp(prefix=f".{repo_dir}-", dir=str(root)))
        backup = root / f".{repo_dir}.old-{os.getpid()}-{threading.get_ident()}"
        try:

            def _one(entry: dict[str, Any]) -> tuple[str, str]:
                path = str(entry["path"])
                rel = path[len(prefix) :]
                dest = tmp_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                data = _download_blob(path, r, entry.get("sha"))
                dest.write_bytes(data)
                return rel, str(entry.get("sha", ""))

            files_meta: dict[str, str] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
                futs = [pool.submit(_one, e) for e in blobs]
                for fut in concurrent.futures.as_completed(futs):
                    rel, sha = fut.result()
                    files_meta[rel] = sha
            manifest = {
                "schema": "zion_agent.menagerie_model.v1",
                "repo": MENAGERIE_REPO,
                "ref": r,
                "repo_dir": repo_dir,
                "entry_xml": entry_xml,
                "files": dict(sorted(files_meta.items())),
                "source_url": f"https://github.com/{MENAGERIE_REPO}/tree/{r}/{repo_dir}",
                "retrieved_via": "github_tree_api+raw.githubusercontent.com (no git clone)",
                "catalog_id": info.model_id if info is not None else None,
            }
            (tmp_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            final = root / r / repo_dir
            final.parent.mkdir(parents=True, exist_ok=True)
            if final.exists():
                shutil.rmtree(backup, ignore_errors=True)
                final.rename(backup)
            try:
                tmp_dir.replace(final)
            except Exception:
                if backup.exists() and not final.exists():
                    backup.rename(final)
                raise
            shutil.rmtree(backup, ignore_errors=True)
            return final
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise


def model_manifest(model_dir: str | Path) -> dict[str, Any]:
    """Read the provenance manifest of a local Menagerie robot directory."""
    p = Path(model_dir) / MANIFEST_NAME
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def ensure_model_assets(
    model_id: str, *, allow_fetch: bool = True, ref: str | None = None, cache_dir: str | Path | None = None
) -> Path:
    """Return the local directory for ``model_id``, fetching only that robot if needed."""
    get_catalog_info(model_id)
    local = local_model_dir(model_id, ref=ref)
    if local is not None:
        return local
    if not allow_fetch:
        raise MenagerieError("offline", f"Menagerie model {model_id!r} is not available locally.")
    return fetch_menagerie_model(model_id, ref=ref, cache_dir=cache_dir, allow_network=True)
