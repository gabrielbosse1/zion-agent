"""The one draccus function the worker uses."""


def decode(cls, data):
    data = dict(data)
    return cls.get_known_choices()[data.pop("type")](**data)
