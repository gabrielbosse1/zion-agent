"""Messages between the application and the LeRobot worker: JSON plus raw arrays.

Both sides import this file, the worker from LeRobot's environment, so it uses only the standard
library and NumPy. Nothing is pickled: neither side can make the other run code.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

MAX_HEADER_BYTES = 16_000_000
MAX_ARRAY_BYTES = 256_000_000
MAX_ARRAYS = 256
_KINDS = "biuf"


def send(conn: Any, message: Any) -> None:
    """Send one message. Arrays inside it travel as raw bytes."""
    arrays: list[np.ndarray] = []

    def encode(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            if array.dtype.kind not in _KINDS:
                raise TypeError(f"Cannot send an array of {array.dtype}")
            arrays.append(array)
            return {"__array__": len(arrays) - 1, "dtype": array.dtype.str, "shape": list(value.shape)}
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {str(k): encode(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [encode(v) for v in value]
        return value

    body = encode(message)
    header = json.dumps({"arrays": len(arrays), "body": body}).encode()
    conn.send_bytes(header)
    for array in arrays:
        conn.send_bytes(array.tobytes())


def receive(conn: Any) -> Any:
    """Receive one message sent with :func:`send`."""
    header = json.loads(conn.recv_bytes(MAX_HEADER_BYTES))
    count = int(header["arrays"])
    if not 0 <= count <= MAX_ARRAYS:
        raise ValueError(f"Message with {count} arrays refused")
    blobs = [conn.recv_bytes(MAX_ARRAY_BYTES) for _ in range(count)]

    def decode(value: Any) -> Any:
        if isinstance(value, dict):
            if "__array__" in value:
                dtype = np.dtype(value["dtype"])
                if dtype.kind not in _KINDS:
                    raise ValueError(f"Array of {dtype} refused")
                return np.frombuffer(blobs[value["__array__"]], dtype=dtype).reshape(value["shape"]).copy()
            return {k: decode(v) for k, v in value.items()}
        if isinstance(value, list):
            return [decode(v) for v in value]
        return value

    return decode(header["body"])
