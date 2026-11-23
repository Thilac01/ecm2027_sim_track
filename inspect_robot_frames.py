
from pathlib import Path
import ast
import re


import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(
        encoding="utf-8",
        errors="replace"
    )
ROOT = Path(__file__).resolve().parent

SEARCH_DIRS = [
    ROOT / "robofinals" / "modules",
    ROOT / "robofinals" / "distributed",
]

SEARCH_NAMES = {
    "ee_frame_pos",
    "ee_frame_quat",
    "preprocess_device_action",
    "get_default_action",
}

KEYWORDS = (
    "DifferentialInverseKinematicsActionCfg",
    "DifferentialIKControllerCfg",
    "use_relative_mode",
    "command_type",
    "body_offset",
    "target_quat",
    "quat_xyzw",
    "quat_wxyz",
    "base_velocity_action",
    "ee_frame_pos",
    "ee_frame_quat",
)

MAX_SOURCE_LINES = 80


def show_numbered(lines, start, end):
    start = max(1, start)
    end = min(len(lines), end)

    for n in range(start, end + 1):
        print(f"{n:4d} | {lines[n - 1]}")


def scan_functions(path):
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
    except (OSError, UnicodeError, SyntaxError):
        return

    lines = source.splitlines()

    for node in ast.walk(tree):
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ) and node.name in SEARCH_NAMES:

            print("\n" + "=" * 70)
            print("FUNCTION:", node.name)
            print("FILE:", path.relative_to(ROOT))
            print("=" * 70)

            start = node.lineno
            end = min(
                node.end_lineno or node.lineno,
                start + MAX_SOURCE_LINES - 1
            )

            show_numbered(lines, start, end)


def scan_action_config():
    path = (
        ROOT / "robofinals" / "modules"
        / "robots" / "galbot" / "galbot.py"
    )

    if not path.exists():
        print("Galbot configuration not found")
        return

    lines = path.read_text(
        encoding="utf-8"
    ).splitlines()

    print("\n" + "=" * 70)
    print("GALBOT ACTION CONFIGURATION")
    print("=" * 70)

    matches = set()

    for i, line in enumerate(lines, start=1):
        if any(word.lower() in line.lower()
               for word in KEYWORDS):
            for n in range(
                max(1, i - 2),
                min(len(lines), i + 5) + 1
            ):
                matches.add(n)

    previous = 0

    for n in sorted(matches):
        if n > previous + 1:
            print("...")

        print(f"{n:4d} | {lines[n - 1]}")
        previous = n


def scan_schema():
    path = (
        ROOT / "robofinals" / "distributed"
        / "chamber_schema.py"
    )

    if path.exists():
        print("\n" + "=" * 70)
        print("CHAMBER OBSERVATION AND ACTION SCHEMA")
        print("=" * 70)

        lines = path.read_text(
            encoding="utf-8"
        ).splitlines()

        show_numbered(
            lines,
            1,
            min(len(lines), 120)
        )


def main():
    print("===== ECM 2027 FRAME CONVENTION AUDIT =====")

    print("Repository:", ROOT)

    print("\nSearching for pose observation functions...")

    scanned = 0

    for directory in SEARCH_DIRS:
        if not directory.exists():
            continue

        for path in directory.rglob("*.py"):
            scan_functions(path)
            scanned += 1

    print("\nPython files inspected:", scanned)

    scan_action_config()
    scan_schema()

    print("\n===== INSPECTION COMPLETE =====")
    print("No simulator was launched.")
    print("No policy actions were executed.")


if __name__ == "__main__":
    main()
