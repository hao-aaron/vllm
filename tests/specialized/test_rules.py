# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of the specialized-directory rules: nothing runs at import and no
directory imports another (Rule 1); MODEL_INFO declarations are import-light and
well-formed; tests mirror sources, are selected by imports and check the fast
path end to end (Rule 4)."""

import ast
import dataclasses
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from tools.pre_commit import specialized_lint as _lint
from vllm.models.model_info import ModelInfo

DIRS = _lint.directories()
REPO = _lint.VLLM_ROOT.parent
TESTS = Path(__file__).resolve().parents[1]


def _id(d: Path) -> str:
    return str(d.relative_to(_lint.VLLM_ROOT / "models"))


@pytest.mark.parametrize("directory", DIRS, ids=_id)
def test_rule1_no_effect_until_chosen(directory):
    found = _lint.lint(directory)
    assert not found.cross, found.cross
    assert not found.import_effects, found.import_effects
    # CI selection must be able to read every import.
    assert not found.dynamic, f"non-literal import_module: {found.dynamic}"


def test_import_effects_lint():
    code = """
import os
import torch
from vllm.model_executor.layers import linear
from .ops import kernel

os.environ["X"] = "1"
os.environ.setdefault("Y", "1")
os.putenv("Z", "1")
linear.LinearBase.forward = kernel
setattr(torch.nn.Module, "forward", kernel)
if True:
    torch.backends.cuda.matmul.allow_tf32 = True
LOCAL = {}
LOCAL["a"] = 1
torch.library.define("x::y", "(Tensor a) -> Tensor")
NAMES = frozenset({"a"})

def patch():
    os.environ["X"] = "1"
    linear.LinearBase.forward = kernel

class Stage:
    def run(self):
        self.forward = kernel
"""
    errors, _ = _lint.import_effects(ast.parse(code))
    lines = [e.split(":")[0] for e in errors]
    assert sorted(lines, key=int) == ["7", "8", "9", "10", "11", "13", "16"]


def test_hook_overrides_name_their_parameters():
    # Forwarding hides a stale signature from test_registry's signature check.
    assert not _lint.forwarding_hooks()
    code = """
class Steps:
    def prepare_inputs(self, *args, **kwargs):
        return self._steps.prepare_inputs(*args, **kwargs)
    def prepare_attn(self, input_batch, **kwargs): ...
    def _helper(self, *args): ...
"""
    assert _lint.hook_forwarding(ast.parse(code)) == [
        "3: Steps.prepare_inputs",
        "5: Steps.prepare_attn",
    ]


def test_fast_track_scope():
    mono = "muse_spark/amd/specialized/mono"
    own = [f"vllm/models/{mono}/__init__.py", f"tests/models/{mono}/test_mono.py"]
    ci = ".buildkite/test_areas/models_basic.yaml"  # names the directory's tests
    assert _lint.fast_track([*own, ci]) == (f"vllm/models/{mono}", [])
    assert _lint.fast_track([*own, "vllm/models/model.py"])[1] == [
        "vllm/models/model.py"
    ]
    other = "vllm/models/glm5next/nvidia/specialized/low_latency/model.py"
    assert _lint.fast_track([*own, other])[0] == ""


def _declares_model_info(init: Path) -> bool:
    return any(
        isinstance(n, ast.Assign)
        and any(getattr(t, "id", None) == "MODEL_INFO" for t in n.targets)
        for n in ast.parse(init.read_text()).body
    )


# Platform folders whose general model declares a MODEL_INFO.
GENERAL = sorted(p.parent for p in _lint.platform_inits() if _declares_model_info(p))


def _class_exists(directory: Path, ref: str) -> bool:
    module, _, cls = ref.partition(":")
    path = directory / (module.replace(".", "/") + ".py")
    tree = ast.parse(path.read_text())
    return any(isinstance(n, ast.ClassDef) and n.name == cls for n in tree.body)


def _heavy_imports(path: Path, own: str) -> list[str]:
    """Modules a declaration imports at import time beyond the standard library,
    vllm.models.model_info and its own import-light modules."""
    tree = ast.parse(path.read_text())
    package = _lint.module_of(path)
    if path.name != "__init__.py":
        package = package.rsplit(".", 1)[0]
    typing_only = {
        id(n)
        for block in ast.walk(tree)
        if isinstance(block, ast.If) and ast.unparse(block.test) == "TYPE_CHECKING"
        for n in ast.walk(block)
    }
    out = []
    for node in _lint._import_time(tree):
        if id(node) in typing_only:
            continue
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [_lint._resolve(node, package)]
        else:
            continue
        for name in names:
            if name.startswith(own + "."):
                sub = _lint._module_path(name)
                out += _heavy_imports(sub, own) if sub else [name]
            elif name != "vllm.models.model_info" and (
                name.split(".")[0] not in sys.stdlib_module_names
            ):
                out.append(name)
    return out


@pytest.mark.parametrize("folder", GENERAL + DIRS, ids=_id)
def test_model_info(folder):
    module = _lint.module_of(folder / "__init__.py")
    heavy = _heavy_imports(folder / "__init__.py", module)
    assert not heavy, f"declarations import only vllm.models.model_info: {heavy}"

    info = importlib.import_module(module).MODEL_INFO
    assert isinstance(info, ModelInfo)
    default = ModelInfo()
    given = {f.name for f in dataclasses.fields(info)} - {
        f.name
        for f in dataclasses.fields(info)
        if getattr(info, f.name) == getattr(default, f.name)
    }
    if folder in DIRS:
        # Empty replaces: a draft-only directory (the target stays general).
        assert callable(info.supports) and (info.replaces or info.speculators), (
            "supports and replaces or speculators are required"
        )
        assert "specialized" not in given, "specialized is for a general model"
        for ref in [*info.replaces.values(), *info.speculators.values()]:
            assert _class_exists(folder, ref), ref
    else:
        extra = given - {"specialized", "options"}
        assert not extra, f"directory-only fields on a general model: {extra}"
        listed = {folder / Path(*rel.split(".")) for rel in info.specialized}
        assert all((d / "__init__.py").exists() for d in listed), listed
        # A directory on disk that no general model lists never runs.
        on_disk = {p.parent for p in folder.glob("specialized/*/__init__.py")}
        assert on_disk <= listed, on_disk - listed


@pytest.mark.parametrize("directory", DIRS, ids=_id)
def test_rule4_tests_mirror_source(directory):
    rel = directory.relative_to(_lint.VLLM_ROOT)
    tests = TESTS / rel
    assert any(tests.glob("test_*.py")), f"no tests under {tests}"
    # An e2e test checks the fast path engaged on every rank.
    called = {
        n.func.id
        for f in tests.glob("test_*.py")
        for n in ast.walk(ast.parse(f.read_text()))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert called & {"check_against_general", "check_fast_path"}, (
        f"no test under {tests} calls tests/specialized/e2e.py:check_fast_path"
    )
    # Nothing outside a directory (and its tests) imports into it.
    module = _lint.module_of(directory / "__init__.py")
    out = subprocess.run(
        ["git", "grep", "-l", module, "--", "vllm"],
        cwd=REPO,
        capture_output=True,
        text=True,
    ).stdout.split()
    outside = [p for p in out if not p.startswith(str(Path("vllm") / rel))]
    assert not outside, outside
    # CI follows imports: a core module it uses, or the API, selects its tests.
    family = _lint.family_of(module)
    core = next(m for m in sorted(_lint.dependencies(directory)) if family not in m)
    path = _lint._module_path(core)
    assert path is not None
    assert directory in _lint.affected([str(path.relative_to(REPO))])
    assert directory in _lint.affected(["vllm/models/model.py"])
    listing = directory.parents[1] / "__init__.py"  # the general model's MODEL_INFO
    assert directory in _lint.affected([str(listing.relative_to(REPO))])
    assert directory not in _lint.affected(["vllm/entrypoints/cli/main.py"])
