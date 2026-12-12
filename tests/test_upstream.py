"""Loading selected functions from an upstream file without importing its package."""

import textwrap

import pytest

from gpu_kernel_fuzz.upstream import Flags, load_functions, returns

SOURCE = textwrap.dedent(
    """
    import math
    import torch
    from bigpkg.platforms import current_platform
    from bigpkg.utils import is_hip, unrelated_helper

    _is_hip = is_hip()
    if _is_hip:
        from bigpkg.rocm import BLOCK
    else:
        BLOCK = 64

    def helper(x):
        return x * BLOCK

    def wanted(x):
        return helper(x) + math.sqrt(4) + (1 if _is_hip else 0)

    def heavy():
        return unrelated_helper()
    """
)


@pytest.fixture
def src(tmp_path):
    path = tmp_path / "kernels.py"
    path.write_text(SOURCE)
    return path


def test_loads_only_what_the_names_need(src):
    mod = load_functions(src, ["wanted"], provide={"is_hip": returns(False)})
    assert mod.wanted(1) == 66
    assert not hasattr(mod, "heavy")
    assert mod.__file__ == str(src)
    # The code keeps the upstream file name, for tracebacks and coverage.
    assert mod.wanted.__code__.co_filename == str(src)


def test_names_from_the_upstream_package_must_be_provided(src):
    with pytest.raises(ImportError, match="is_hip"):
        load_functions(src, ["wanted"])
    with pytest.raises(ImportError, match="unrelated_helper"):
        load_functions(src, ["heavy"], provide={"is_hip": returns(False)})


def test_unknown_name(src):
    with pytest.raises(AttributeError):
        load_functions(src, ["missing"])


def test_flags():
    envs = Flags(SOME_FLAG=3)
    assert envs.SOME_FLAG.get() == 3
    assert not envs.OTHER
    assert envs.OTHER.get() is False
