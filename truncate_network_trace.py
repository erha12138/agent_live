#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile


def truncate_file_keep_first_lines(path: Path, keep_lines: int) -> None:
    if keep_lines < 0:
        raise ValueError("keep_lines must be >= 0")
    if not path.exists():
        raise FileNotFoundError(str(path))
    if not path.is_file():
        raise ValueError(f"not a file: {path}")

    src = path.resolve()
    src_dir = src.parent

    # Write to a temp file in same directory for atomic replace.
    fd, tmp_name = tempfile.mkstemp(prefix=src.name + ".tmp.", dir=str(src_dir))
    tmp_path = Path(tmp_name)
    try:
        kept = 0
        with os.fdopen(fd, "wb") as out, src.open("rb") as inp:
            for line in inp:
                if keep_lines == 0:
                    break
                out.write(line)
                kept += 1
                if kept >= keep_lines:
                    break
        tmp_path.replace(src)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        description="Keep first N lines of a jsonl file (truncate the rest).",
    )
    p.add_argument(
        "--path",
        required=True,
        help="Path to network_trace.jsonl",
    )
    p.add_argument(
        "--keep",
        type=int,
        default=3000,
        help="How many lines to keep (default: 3000)",
    )
    args = p.parse_args(argv)

    path = Path(args.path)
    truncate_file_keep_first_lines(path, args.keep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

