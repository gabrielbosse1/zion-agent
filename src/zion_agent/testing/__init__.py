"""Interactive LLM-POV testing, inspection, evaluation and training dataset subsystem.

Public surface:
    * :class:`TestingManager` – owned by ``HarnessApp.testing``
    * :class:`POVSession` – shared manual/autonomous model-facing interaction
    * :class:`ObservationInspector` – multimodal observation inspection
    * :class:`AutonomousTester`, :class:`IterativeEvaluationLoop` – self-testing
    * :class:`TrainingDataset` – reviewed confirmed-success dataset/exports
    * :class:`OpenCodeAPIServer` – local HTTP API for OpenCode
"""

from .evaluation import (
    AutonomousTester,
    EvalContext,
    FailureDiagnoser,
    IterativeEvaluationLoop,
    classify_outcome,
)
from .interaction import POVError, POVSession, load_session_record, replay_transcript
from .manager import TestingManager
from .observations import ObservationError, ObservationInspector
from .opencode_api import OpenCodeAPIServer
from .scenarios import (
    SCENARIO_REGISTRY,
    ScenarioDefinition,
    get_scenario,
    list_scenarios,
    register_scenario,
    unregister_scenario,
)
from .training_data import (
    VALID_CONFIRMATION,
    TrainingDataset,
    TrainingDatasetError,
)
from .versioning import tool_schemas, version_bundle

__all__ = [
    "TestingManager",
    "POVSession",
    "POVError",
    "load_session_record",
    "replay_transcript",
    "ObservationInspector",
    "ObservationError",
    "AutonomousTester",
    "EvalContext",
    "FailureDiagnoser",
    "IterativeEvaluationLoop",
    "classify_outcome",
    "ScenarioDefinition",
    "register_scenario",
    "unregister_scenario",
    "list_scenarios",
    "get_scenario",
    "SCENARIO_REGISTRY",
    "TrainingDataset",
    "TrainingDatasetError",
    "VALID_CONFIRMATION",
    "OpenCodeAPIServer",
    "version_bundle",
    "tool_schemas",
]
