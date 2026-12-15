# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check that each specialized directory's CI steps run when its code changes.

A directory's steps are the `.buildkite/test_areas/*.yaml` steps whose commands
name its tests. Their `source_file_dependencies` must cover its tests, its family
package, the import closure under `vllm/models/` of the directory and its
family's general model, and the core surface every directory leans on
(`specialized_lint.RUN_ALL`).

Usage: python tools/pre_commit/check_specialized_ci.py
"""

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.pre_commit import specialized_lint as lint  # noqa: E402

REPO = lint.VLLM_ROOT.parent
MODELS = lint.VLLM_ROOT / "models"
STEPS = REPO / ".buildkite" / "test_areas"


def _imported_files(path: Path) -> set[Path]:
    """Files under vllm/models/ that `path` imports, with their packages."""
    import ast

    mod = lint.module_of(path)
    package = mod if path.name == "__init__.py" else mod.rsplit(".", 1)[0]
    names, _ = lint._file_imports(ast.parse(path.read_text()), package)
    out = set()
    for name in names:
        parts = name.split(".")
        # Importing a.b.c runs the __init__ of a.b too.
        for i in range(3, len(parts) + 1):
            found = lint._module_path(".".join(parts[:i]))
            if found is not None and found.is_relative_to(MODELS):
                out.add(found)
    return out


def closure(directory: Path) -> list[str]:
    """Repo-relative files under vllm/models/ that the directory and its family's
    general model import, transitively."""
    family = REPO / Path(
        *lint.family_of(lint.module_of(directory / "__init__.py")).split(".")
    )
    platform = directory.parents[1].name
    # The general model on the directory's platform: no other platform folder.
    other = set(lint.PLATFORM_FOLDERS) - {platform, "specialized"}
    seeds = [
        p
        for p in family.rglob("*.py")
        if not {"specialized", *other} & set(p.relative_to(family).parts)
    ]
    seeds += directory.rglob("*.py")
    seen: set[Path] = set()
    todo = list(seeds)
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        rel = path.relative_to(MODELS)
        # Another directory is not part of this one's dependencies.
        if "specialized" in rel.parts and not path.is_relative_to(directory):
            continue
        todo += _imported_files(path) - seen
    return sorted(
        str(p.relative_to(REPO))
        for p in seen
        if "specialized" not in p.relative_to(MODELS).parts
        or p.is_relative_to(directory)
    )


def steps() -> list[tuple[str, dict]]:
    """Every step in the test areas, as (file:key, step)."""
    out = []
    for f in sorted(STEPS.glob("*.yaml")):
        doc = yaml.safe_load(f.read_text()) or {}
        for step in doc.get("steps", []):
            if isinstance(step, dict):
                out.append((f"{f.name}:{step.get('key', step.get('label'))}", step))
    return out


def _runs(step: dict, tests: str, e2e: bool = False) -> bool:
    """Whether a step runs tests under `tests`; with `e2e`, its `test_e2e.py`
    (the whole directory or that file)."""
    commands = step.get("commands") or [step.get("command") or ""]
    if isinstance(commands, str):
        commands = [commands]
    words = " ".join(str(c) for c in commands).split()
    # Paths after --ignore/--deselect exclude tests; pytest paths may be
    # relative to tests/ (working_dir tests).
    paths = [
        w
        for prev, w in zip(["", *words], words)
        if not w.startswith("-") and prev not in ("--ignore", "--deselect")
    ]
    roots = (tests, tests.removeprefix("tests/"))
    if e2e:
        names = {r + s for r in roots for s in ("", "/", "/test_e2e.py")}
        return any(p.split("::")[0] in names for p in paths)
    return any(p.startswith(t) for p in paths for t in roots)


def missing(directory: Path, all_steps: list[tuple[str, dict]]) -> dict[str, list[str]]:
    """Per step running the directory's tests, the paths its dependencies miss;
    under "", what is missing for its tests to run on every PR that changes it."""
    tests = f"tests/{directory.relative_to(lint.VLLM_ROOT)}"
    own = [(name, s) for name, s in all_steps if _runs(s, tests)]
    if not own:
        return {"": [f"no step runs {tests}/"]}
    # The family's own files are needed as its whole package, as `affected` has it.
    family = lint._general_model(directory)
    deps = [family if p.startswith(family) else p for p in closure(directory)]
    need = list(dict.fromkeys([tests + "/", *deps, *lint.RUN_ALL]))
    out = {}
    # The teacher-forced comparison is required per PR, not nightly.
    if not any(not s.get("optional") and _runs(s, tests, e2e=True) for _, s in own):
        out[""] = [f"no non-optional step runs {tests}/test_e2e.py"]
    for name, step in own:
        deps = step.get("source_file_dependencies") or []
        gaps = [p for p in need if not any(p.startswith(d) for d in deps)]
        if gaps:
            out[name] = gaps
    return out


def main() -> int:
    all_steps = steps()
    failed = False
    for d in lint.directories():
        rel = d.relative_to(REPO)
        for step, gaps in missing(d, all_steps).items():
            failed = True
            if not step:
                print(f"{rel}: {gaps[0]} ({STEPS.relative_to(REPO)})")
                continue
            print(f"{rel}: {step} source_file_dependencies miss:")
            print("\n".join(f"  - {p}" for p in gaps))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
