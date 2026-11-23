
from pathlib import Path
import ast
import re

ROOT = Path(__file__).resolve().parent

FILES = [
    ROOT / "policy" / "base.py",
    ROOT / "robofinals" / "modules" / "robots"
    / "galbot" / "galbot.py",
]

PATTERNS = [
    r"first_person",
    r"camera",
    r"rgb",
    r"embodiment_general_obs",
    r"ObsTerm",
    r"observation",
    r"reset",
    r"success",
]

print("===== ECM 2027 SIMULATOR INTERFACE INSPECTION =====")
print("Project:", ROOT)
print()

for path in FILES:
    print("=" * 65)
    print("FILE:", path.relative_to(ROOT))

    if not path.exists():
        print("NOT FOUND")
        continue

    lines = path.read_text(
        encoding="utf-8"
    ).splitlines()

    for number, line in enumerate(lines, start=1):
        if any(
            re.search(pattern, line, re.IGNORECASE)
            for pattern in PATTERNS
        ):
            print(f"{number:4d}: {line.strip()[:180]}")

print("\n===== POLICY AND EVALUATION FILES =====")

for folder in ["policy", "scripts", "examples"]:
    directory = ROOT / folder

    if not directory.exists():
        continue

    for path in sorted(directory.rglob("*.py")):
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
        except (OSError, UnicodeError, SyntaxError):
            continue

        matches = []

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                if node.name in (
                    "eval",
                    "eval_policy",
                    "reset",
                    "reset_model",
                    "get_action",
                    "step_environment",
                ):
                    matches.append(
                        f"{node.name}() at line {node.lineno}"
                    )

        if matches:
            print(
                path.relative_to(ROOT),
                "->",
                ", ".join(matches)
            )

print("\n===== CAMERA-RELATED CONFIGURATION =====")

keywords = [
    "first_person_camera",
    "front_camera",
    "camera_rgb",
    "rgb_camera",
]

found = 0

robot_folder = ROOT / "robofinals"

if robot_folder.exists():
    for path in robot_folder.rglob("*.py"):
        try:
            lines = path.read_text(
                encoding="utf-8"
            ).splitlines()
        except (OSError, UnicodeError):
            continue

        for number, line in enumerate(lines, start=1):
            if any(
                key in line.lower()
                for key in keywords
            ):
                print(
                    f"{path.relative_to(ROOT)}:"
                    f"{number}: {line.strip()[:180]}"
                )
                found += 1

                if found >= 80:
                    break

        if found >= 80:
            break

print("\nInspection complete.")
print("No simulator was launched.")
print("No robot actions were executed.")
