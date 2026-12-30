import os.path as path
import sys

HERE_PATH = path.normpath(path.dirname(__file__))

SUBMODULES = {
    "pi3": path.join("pi3", "pi3", "models"),
    "doppelgangers-plusplus": path.join("doppelgangers-plusplus", "mast3r"),
    path.join("doppelgangers-plusplus", "dust3r"): path.join(
        "doppelgangers-plusplus", "dust3r", "dust3r"
    ),
    path.join("doppelgangers-plusplus", "dust3r", "croco"): path.join(
        "doppelgangers-plusplus", "dust3r", "croco", "models"
    ),
    "vggt": path.join("vggt", "vggt", "models"),
    "mapanything": path.join("mapanything", "mapanything", "models"),
}

# vggsfm lives directly under thirdparty/ (not a git submodule) and uses
# relative imports, so we add HERE_PATH itself so it is importable as a package.
PACKAGES = {
    "vggsfm": path.join("vggsfm", "track_modules"),
}

for name, check_path in SUBMODULES.items():
    repo_path = path.normpath(path.join(HERE_PATH, name))
    full_check = path.join(HERE_PATH, check_path)
    if path.exists(full_check):
        sys.path.insert(0, repo_path)
    else:
        raise ImportError(
            f"{name} is not initialized, could not find: {full_check}.\n "
            "Did you forget to run 'git submodule update --init --recursive' ?"
        )

# FlexGlue is a pip-style repo (package ``flexglue`` at its root). Its root
# also holds an ``onnx/`` script folder without ``__init__.py``, which would
# shadow a missing ``onnx`` install as a namespace package, so the repo is
# appended (lowest priority) rather than prepended.
APPENDED_SUBMODULES = {
    "flexglue": path.join("flexglue", "flexglue", "flexglue.py"),
}

for name, check_path in APPENDED_SUBMODULES.items():
    repo_path = path.normpath(path.join(HERE_PATH, name))
    full_check = path.join(HERE_PATH, check_path)
    if path.exists(full_check):
        if repo_path not in sys.path:
            sys.path.append(repo_path)
    else:
        raise ImportError(
            f"{name} is not initialized, could not find: {full_check}.\n "
            "Did you forget to run 'git submodule update --init --recursive' ?"
        )

for name, check_path in PACKAGES.items():
    full_check = path.join(HERE_PATH, check_path)
    if path.exists(full_check):
        if HERE_PATH not in sys.path:
            sys.path.insert(0, HERE_PATH)
    else:
        raise ImportError(
            f"{name} is not initialized, could not find: {full_check}."
        )
