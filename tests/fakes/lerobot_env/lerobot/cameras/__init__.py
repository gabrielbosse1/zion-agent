from dataclasses import dataclass


@dataclass(kw_only=True)
class CameraConfig:
    fps: int | None = None
    width: int | None = None
    height: int | None = None

    _choices = {}

    @classmethod
    def get_known_choices(cls):
        return CameraConfig._choices
