"""Tests for the choice of the rotation averaging solver."""

import argparse
from functools import partial

import pytest

from gluemap.controllers import global_merger
from gluemap.utils.cli import get_args_parser


class SolverCalled(Exception):
    """Raised by the stand-in solvers with the name of the chosen one."""


def raise_called(name, *args, **kwargs):
    raise SolverCalled(name)


@pytest.mark.parametrize(
    "args, solver",
    [
        (argparse.Namespace(), "rotation_averaging"),
        (get_args_parser().parse_args([]), "rotation_averaging"),
        (
            get_args_parser().parse_args(["--no-use_ceres_rotation_averaging"]),
            "rotation_averaging_pycolmap",
        ),
    ],
)
def test_ceres_is_the_default_solver(monkeypatch, args, solver):
    for name in ("rotation_averaging", "rotation_averaging_pycolmap"):
        monkeypatch.setattr(global_merger, name, partial(raise_called, name))
    gluer = global_merger.GlobalGluer(args)
    with pytest.raises(SolverCalled) as error:
        gluer._global_structure_estimation({})
    assert str(error.value) == solver
