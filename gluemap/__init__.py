import logging
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("gluemap")
except PackageNotFoundError:  # running from source without installing
    __version__ = "unknown"

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s:%(name)s: %(message)s",
)
