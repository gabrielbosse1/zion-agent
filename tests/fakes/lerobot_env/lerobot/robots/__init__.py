from dataclasses import dataclass
from pathlib import Path


@dataclass(kw_only=True)
class RobotConfig:
    id: str | None = None
    calibration_dir: Path | None = None

    _choices = {}

    @classmethod
    def get_known_choices(cls):
        return RobotConfig._choices

    @classmethod
    def register_subclass(cls, name):
        def add(sub):
            RobotConfig._choices[name] = sub
            sub.type = name
            return sub

        return add
