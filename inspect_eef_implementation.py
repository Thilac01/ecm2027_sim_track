
from pathlib import Path
import ast
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(
        encoding="utf-8",
        errors="replace"
    )

ROOT = Path(__file__).resolve().parent

SEARCH_ROOTS = [
    ROOT / "robofinals" / "core",
    ROOT / "robofinals" / "modules",
    ROOT / "robofinals" / "utils",
]

TARGET_FUNCTIONS = {
    "ee_frame_pos",
    "ee_frame_quat",
    "sim_quat_raw_to_xyzw_torch",
}

TARGET_CLASSES = {
    "GalbotBaseVelocityAction",
    "GalbotBaseVelocityActionCfg",
}

TARGET_KEYWORDS = (
    "root_pos_w",
    "root_quat_w",
    "target_pos",
    "target_quat",
    "body_pos_w",
    "body_quat_w",
    "subtract_frame_transforms",
    "combine_frame_transforms",
    "quat_apply_inverse",
    "quat_inv",
    "quat_mul",
)


def print_section(path, lines, start, end):
    print("\n" + "=" * 72)
    print("FILE:", path.relative_to(ROOT))
    print("LINES:", start, "-", end)
    print("=" * 72)

    for index in range(start, end + 1):
        print(f"{index:4d} | {lines[index - 1]}")


def inspect_file(path):
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
    except (OSError, UnicodeError, SyntaxError):
        return 0

    lines = source.splitlines()
    found = 0

    for node in ast.walk(tree):
        is_function = isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef)
        )

        is_class = isinstance(node, ast.ClassDef)

        if is_function and node.name in TARGET_FUNCTIONS:
            start = node.lineno
            end = node.end_lineno or start

        elif is_class and node.name in TARGET_CLASSES:
            start = node.lineno
            end = min(
                node.end_lineno or start,
                start + 120
            )

        else:
            continue

        print("\nFOUND:", node.name)
        print_section(path, lines, start, end)
        found += 1

    return found


def search_transform_usage():
    print("\n===== COORDINATE TRANSFORM REFERENCES =====")

    matches = []

    for directory in SEARCH_ROOTS:
        if not directory.exists():
            continue

        for path in directory.rglob("*.py"):
            try:
                lines = path.read_text(
                    encoding="utf-8"
                ).splitlines()
            except (OSError, UnicodeError):
                continue

            for line_number, line in enumerate(
                lines, start=1
            ):
                if any(
                    keyword in line
                    for keyword in TARGET_KEYWORDS
                ):
                    matches.append(
                        (
                            str(path.relative_to(ROOT)),
                            line_number,
                            line.strip()
                        )
                    )

    for filename, number, text in matches[:100]:
        print(f"{filename}:{number}: {text[:180]}")

    print("\nTransform references found:", len(matches))


def main():
    print("===== ECM 2027 EEF IMPLEMENTATION AUDIT =====")
    print("Repository:", ROOT)

    total = 0

    for directory in SEARCH_ROOTS:
        if not directory.exists():
            print("Missing directory:", directory)
            continue

        for path in directory.rglob("*.py"):
            total += inspect_file(path)

    print("\nTarget definitions found:", total)

    search_transform_usage()

    print("\n===== AUDIT COMPLETE =====")
    print("No simulator was launched.")
    print("No robot actions were executed.")


if __name__ == "__main__":
    main()
