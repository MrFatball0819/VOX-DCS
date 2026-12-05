import os
import sys
import tempfile
from pathlib import Path


def get_application_directory() -> Path:
    executable_path = Path(sys.argv[0])
    if executable_path.suffix.lower() == ".exe":
        return executable_path.resolve().parent

    compiled = globals().get("__compiled__")
    compiled_directory = getattr(compiled, "containing_dir", None)
    if compiled_directory:
        return Path(compiled_directory)

    return Path(__file__).resolve().parent


def get_application_resource_root() -> Path:
    candidates = []
    onefile_parent = os.environ.get("NUITKA_ONEFILE_PARENT")
    if onefile_parent and onefile_parent.isdecimal():
        candidates.extend(
            Path(tempfile.gettempdir()).glob(f"onefile_{onefile_parent}_*")
        )
    candidates.append(Path(__file__).resolve().parent.parent)

    for root in candidates:
        if (
            (root / "Wheel_Menu").is_dir()
            and (root / "core" / "vocabulary.json").is_file()
        ):
            return root

    raise FileNotFoundError(
        "Could not locate the bundled Wheel_Menu and vocabulary resources."
    )
