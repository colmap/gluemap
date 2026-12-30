from importlib.metadata import PackageNotFoundError, version

import pytest

import gluemap


def test_version_matches_installed_package():
    try:
        installed = version("gluemap")
    except PackageNotFoundError:
        pytest.skip("gluemap is not installed")
    assert gluemap.__version__ == installed
