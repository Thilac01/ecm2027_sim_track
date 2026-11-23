
from pathlib import Path
import ast
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(
        encoding="utf-8",
        errors="replace"
    )

ROOT = Path(__file__).resolve().parent

TARGET_CLASSES = {
    "DifferentialInverseKinematicsAction",
    "DifferentialIKController",
}

TARGET_METHODS = {
    "process_actions",
    "apply_actions",
    "set_command",
    "compute",
}

KEYWORDS = (
    "root_pos_w",
    "root_quat_w",
    "subtract_frame_transforms",
    "combine_frame_transforms",
    "quat_apply_inverse",
    "quat_inv",
    "body_offset",
    "ee_pose_b",
    "ee_pos_b",
    "ee_quat_b",
)

MAX_LINES = 100


def inspect_source(path):
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
    except (OSError, UnicodeError, SyntaxError):
        return 0

    lines = source.splitlines()
    count = 0

    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue

        if node.name not in TARGET_CLASSES:
            continue

        print("\n" + "=" * 70)
        print("CLASS:", node.name)
        print("FILE:", path)
        print("=" * 70)

        count += 1

        for method in node.body:
            if not isinstance(
                method,
                (ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                continue

            if method.name not in TARGET_METHODS:
                continue

            start = method.lineno
            end = min(
                method.end_lineno or start,
                start + MAX_LINES - 1
            )

            print(f"\nMETHOD: {method.name}")

            for i in range(start, end + 1):
                print(f"{i:4d} | {lines[i - 1]}")

    return count


def find_isaaclab():
    candidates = []

    for path in sys.path:
        if not path:
            continue

        base = Path(path)

        candidates.extend([
            base / "isaaclab",
            base / "source" / "isaaclab" / "isaaclab",
        ])

    # Check installed Python paths, without importing
    # Isaac Lab or initializing its simulation runtime.
    return [
        path for path in candidates
        if path.exists() and path.is_dir()
    ]


def main():
    print("===== ECM 2027 IK INTERFACE AUDIT =====")
    print("Repository:", ROOT)

    roots = find_isaaclab()

    if not roots:
        print("\nIsaac Lab source is not available")
        print("in this Python environment.")
        print("This is expected on a Windows laptop")
        print("without the Isaac Sim installation.")
        print("\nInspect the controller on the GPU host")
        print("before executing live arm commands.")
    else:
        found = 0

        for root in roots:
            print("\nSearching:", root)

            for path in root.rglob("*.py"):
                found += inspect_source(path)

        print("\nController classes found:", found)

    print("\n===== LOCAL GALBOT CONFIG =====")

    galbot = (
        ROOT / "robofinals" / "modules"
        / "robots" / "galbot" / "galbot.py"
    )

    if galbot.exists():
        lines = galbot.read_text(
            encoding="utf-8"
        ).splitlines()

        for i, line in enumerate(lines, start=1):
            if any(word in line for word in (
                "command_type=",
                "use_relative_mode=",
                "ik_method=",
                "body_offset=",
                "_GALBOT_TCP_OFFSET",
            )):
                print(f"{i}: {line.strip()}")

    print("\n===== RESULT =====")
    print("Inspection completed")
    print("No simulator was launched")
    print("No robot actions were executed")


if __name__ == "__main__":
    main()
