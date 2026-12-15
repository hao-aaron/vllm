# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of the specialized-directory rules (RFC §6, §7): nothing runs at
import and no directory imports another; declarations are import-light and
well-formed; tests mirror sources, are selected by imports and check the fast
path end to end."""

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from tools.pre_commit import specialized_lint as _lint
from vllm.models.model_info import DIRECTORY_FIELDS, ModelInfo

DIRS = _lint.directories()
REPO = _lint.VLLM_ROOT.parent
TESTS = Path(__file__).resolve().parents[1]


def _id(d: Path) -> str:
    return str(d.relative_to(_lint.VLLM_ROOT / "models"))


@pytest.mark.parametrize("directory", DIRS, ids=_id)
def test_no_effect_until_chosen(directory):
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


def test_fast_track_scope():
    low_latency = "glm5next/nvidia/specialized/low_latency"
    own = [
        f"vllm/models/{low_latency}/model.py",
        f"tests/models/{low_latency}/test_e2e.py",
    ]
    ci = ".buildkite/test_areas/models_basic.yaml"  # names the directory's tests
    assert _lint.fast_track([*own, ci]) == (f"vllm/models/{low_latency}", [])
    general = "vllm/models/glm5next/common/model.py"
    assert _lint.fast_track([*own, general])[1] == [general]
    assert _lint.fast_track([general])[0] == ""


# Platform folders that routing imports: they list directories or the general
# model's SUPPORTS.
GENERAL = sorted(
    p.parent
    for p in _lint.platform_inits()
    if _lint.declared(p) or _lint.declares_supports(p)
)


def _class_exists(directory: Path, ref: str) -> bool:
    module, _, cls = ref.partition(":")
    path = directory / (module.replace(".", "/") + ".py")
    tree = ast.parse(path.read_text())
    return any(isinstance(n, ast.ClassDef) and n.name == cls for n in tree.body)


def _has_fast_path(directory: Path, path: Path, name: str) -> bool:
    """Whether class `name` in `path` defines `_fast_path`, or inherits it or
    names a class that does (a wrapper's text model) within the directory."""
    tree = ast.parse(path.read_text())
    cls = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name), None
    )
    if cls is not None:
        if any(
            isinstance(n, ast.FunctionDef) and n.name == "_fast_path" for n in cls.body
        ):
            return True
        refs = [ast.unparse(b) for b in cls.bases]
        refs += [
            n.value.id
            for n in cls.body
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Name)
        ]
        return any(_has_fast_path(directory, path, r) for r in refs if r != name)
    package = _lint.module_of(path).rsplit(".", 1)[0]
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and any(a.name == name for a in node.names):
            found = _lint._module_path(_lint._resolve(node, package))
            if found is not None and found.is_relative_to(directory):
                return _has_fast_path(directory, found, name)
    return False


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
    if folder in GENERAL:  # routing imports the family package too
        family = folder.parent / "__init__.py"
        heavy += _heavy_imports(family, _lint.module_of(family))
    assert not heavy, f"declarations import only vllm.models.model_info: {heavy}"

    declared = importlib.import_module(module)
    if folder in DIRS:
        info = declared.MODEL_INFO
        assert isinstance(info, ModelInfo)
        # Empty replaces: a draft-only directory (the target stays general).
        assert callable(info.supports) and (info.replaces or info.speculators), (
            "supports and replaces or speculators are required"
        )
        for ref in [*info.replaces.values(), *info.speculators.values()]:
            assert _class_exists(folder, ref), ref
            # tests/specialized/e2e.py reads what the fast path covered.
            module, _, cls = ref.partition(":")
            path = folder / (module.replace(".", "/") + ".py")
            assert _has_fast_path(folder, path, cls), f"{ref}: no _fast_path()"
    else:
        assert not hasattr(declared, "MODEL_INFO"), (
            "a platform folder lists SPECIALIZED"
        )
        assert callable(getattr(declared, "SUPPORTS", callable)), "SUPPORTS: a function"
        names = getattr(declared, "SPECIALIZED", [])
        listed = {folder / Path(*rel.split(".")) for rel in names}
        assert all((d / "__init__.py").exists() for d in listed), listed
        # A directory on disk that no platform folder lists never runs.
        on_disk = {p.parent for p in folder.glob("specialized/*/__init__.py")}
        assert on_disk <= listed, on_disk - listed


def test_directory_fields_only_on_directories():
    from vllm.model_executor.models.registry import ModelRegistry

    default = ModelInfo()
    for arch, entry in ModelRegistry.models.items():
        infos = [
            getattr(entry, "info", None),
            *getattr(entry, "platform_info", {}).values(),
        ]
        for info in filter(None, infos):
            set_ = [
                f for f in DIRECTORY_FIELDS if getattr(info, f) != getattr(default, f)
            ]
            assert not set_, f"{arch} declares directory fields {set_}"


@pytest.mark.parametrize("directory", DIRS, ids=_id)
def test_tests_mirror_source(directory):
    rel = directory.relative_to(_lint.VLLM_ROOT)
    tests = TESTS / rel
    assert any(tests.glob("test_*.py")), f"no tests under {tests}"
    # test_e2e.py scores the directory with the general model (checking its
    # fast path ran), with a cell per declared speculation method.
    e2e = tests / "test_e2e.py"
    assert e2e.exists(), f"no {e2e}"
    tree = ast.parse(e2e.read_text())
    called = {
        n.func.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert "check_scored_by_general" in called, (
        f"{e2e} must call tests/specialized/e2e.py:check_scored_by_general"
    )
    methods = {
        v.value
        for d in ast.walk(tree)
        if isinstance(d, ast.Dict)
        for k, v in zip(d.keys, d.values)
        if isinstance(k, ast.Constant) and k.value == "method"
        if isinstance(v, ast.Constant)
    }
    info = importlib.import_module(_lint.module_of(directory / "__init__.py"))
    untested = set(info.MODEL_INFO.speculators) - methods
    assert not untested, f"{e2e} has no cell for speculation {sorted(untested)}"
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
    listing = directory.parents[1] / "__init__.py"  # its SPECIALIZED list
    assert directory in _lint.affected([str(listing.relative_to(REPO))])
    assert directory not in _lint.affected(["vllm/entrypoints/cli/main.py"])
