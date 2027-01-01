#!/usr/bin/env python3
"""Turn a pytest JUnit report into GitHub Actions annotations.

CI logs are the only place pytest's failure details normally appear, which makes
a red job painful to triage from the API alone. This prints one ``::error::``
annotation per failed/errored test (capped), so the check-run annotations API
shows file, line and message without downloading the log.

Usage: python scripts/annotate_junit.py [junit.xml]
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

MAX_ANNOTATIONS = 50
MAX_MESSAGE_CHARS = 500


def _one_line(text: str) -> str:
    return " ".join(text.split())[:MAX_MESSAGE_CHARS]


def main(argv: list[str] | None = None) -> int:
    args = sys.argv if argv is None else argv
    path = Path(args[1] if len(args) > 1 else "junit.xml")
    if not path.is_file():
        print(f"::warning::no JUnit report at {path}; nothing to annotate")
        return 0
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        print(f"::warning::could not parse {path}: {exc}")
        return 0
    emitted = 0
    for case in root.iter("testcase"):
        for failure in (*case.findall("failure"), *case.findall("error")):
            if emitted >= MAX_ANNOTATIONS:
                print("::warning::more failures than the annotation cap; see the job log")
                return 0
            name = case.get("name") or "?"
            classname = case.get("classname") or ""
            title = f"{classname}::{name}" if classname else name
            message = _one_line(failure.get("message") or failure.text or "failed")
            file_attr = case.get("file") or ""
            line_attr = case.get("line") or ""
            props = []
            if file_attr:
                props.append(f"file={file_attr}")
            if line_attr:
                props.append(f"line={line_attr}")
            props.append(f"title={title}")
            print(f"::error {','.join(props)}::{message}")
            emitted += 1
    if emitted:
        print(f"Annotated {emitted} failure(s); full tracebacks are in the job log.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
