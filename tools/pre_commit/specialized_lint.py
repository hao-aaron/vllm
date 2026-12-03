# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rule 1 and Rule 4 checks for specialized directories, and hook overrides that
forward *args/**kwargs anywhere in model code, by AST. Attributes set
at run time are invisible to them and stay review items.

`python tools/pre_commit/specialized_lint.py [-v] [--affected FILE ...]` prints
errors and patches to review (exit 1 on errors), or the directories to test;
`--fast-track [--base REF] FILE ...` says whether a PR is fast-track (exit 0).
"""

import ast
import functools
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

VLLM_ROOT = Path(__file__).resolve().parents[2] / "vllm"
# The core surface directories lean on: a change here runs every directory's
# tests (a miss found by the nightly run of every directory adds a line).
RUN_ALL = (
    "vllm/models/model.py",
    "vllm/models/model_info.py",
    "vllm/models/_routing.py",
    "vllm/v1/worker/gpu/model_runner.py",
    "vllm/v1/worker/gpu/model_states/",
    # KV-cache binding and interfaces.
    "vllm/v1/worker/gpu/attn_utils.py",
    "vllm/v1/worker/utils.py",
    "vllm/v1/kv_cache_interface.py",
    "vllm/v1/attention/backend.py",
    "vllm/distributed/parallel_state.py",
    # Native kernels and build files.
    "csrc/",
    "CMakeLists.txt",
    "cmake/",
    "setup.py",
)
_DIRECTORY = re.compile(r"vllm\.models\.(?:[^.]+\.)+?specialized\.[^.]+")
# Platform folders, each holding a general model and its directories.
PLATFORM_FOLDERS = ("nvidia", "amd")
# Attributes that, assigned on an object the directory did not create, patch
# shared code; listed for review (restored after use?).
PATCHED_ATTRS = frozenset({"forward", "quant_method", "process_weights_after_loading"})


@dataclass
class Findings:
    imports: dict[str, list[str]] = field(default_factory=dict)  # module -> files
    patches: dict[str, list[str]] = field(default_factory=dict)  # what -> files
    cross: list[str] = field(default_factory=list)  # imports of other directories
    dynamic: list[str] = field(default_factory=list)  # non-literal import_module
    import_effects: list[str] = field(default_factory=list)  # file:line what
    import_calls: list[str] = field(default_factory=list)  # own code, to review


def _declared(platform_init: Path) -> list[str]:
    """The `specialized` list of a platform folder's `MODEL_INFO`, read by AST."""
    for node in ast.parse(platform_init.read_text()).body:
        if (
            isinstance(node, ast.Assign)
            and any(getattr(t, "id", None) == "MODEL_INFO" for t in node.targets)
            and isinstance(node.value, ast.Call)
        ):
            for kw in node.value.keywords:
                if kw.arg == "specialized":
                    return list(ast.literal_eval(kw.value))
    return []


def directories() -> list[Path]:
    """Every directory a general model lists in its platform folder's
    `MODEL_INFO.specialized`."""
    out = []
    for init in platform_inits():
        for rel in _declared(init):
            out.append(init.parent / Path(*rel.split(".")))
    return sorted(out)


def platform_inits() -> list[Path]:
    """Every platform folder's `__init__.py` (families may nest, e.g. mistral/)."""
    return sorted(
        p
        for p in (VLLM_ROOT / "models").rglob("__init__.py")
        if p.parent.name in PLATFORM_FOLDERS and "specialized" not in p.parts
    )


def family_of(module: str) -> str:
    """The family package of a module under vllm.models: up to its platform folder."""
    parts = module.split(".")
    cut = next((i for i, p in enumerate(parts) if p in PLATFORM_FOLDERS), None)
    return ".".join(parts[:cut])


def module_of(path: Path) -> str:
    rel = path.relative_to(VLLM_ROOT.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _resolve(node: ast.ImportFrom, package: str) -> str:
    if not node.level:
        return node.module or ""
    base = package.split(".")
    base = base[: len(base) - node.level + 1]
    return ".".join(base + ([node.module] if node.module else []))


def _general_tier(module: str, family: str) -> bool:
    """A module of the family outside its specialized directories."""
    in_family = module == family or module.startswith(family + ".")
    return in_family and not _DIRECTORY.match(module)


def _own(module: str, directory: str) -> bool:
    return module == directory or module.startswith(directory + ".")


def _below_own_package(arg: ast.expr | None) -> bool:
    """An f-string starting with `__name__` or `__package__`: a module of the
    file's own package, which its directory's tests already cover."""
    if not isinstance(arg, ast.JoinedStr) or not arg.values:
        return False
    head = arg.values[0]
    return (
        isinstance(head, ast.FormattedValue)
        and isinstance(head.value, ast.Name)
        and head.value.id in ("__name__", "__package__")
    )


def _file_imports(tree: ast.Module, package: str) -> tuple[list[str], list[int]]:
    """The vllm modules a file imports (literal `import_module` calls included),
    and the lines of non-literal `import_module` calls."""
    names: list[str] = []
    dynamic: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = _resolve(node, package)
            # `from pkg import submodule` imports pkg.submodule.
            for a in node.names:
                sub = f"{base}.{a.name}"
                names.append(sub if _is_module(sub) else base)
        elif isinstance(node, ast.Call) and (
            getattr(node.func, "id", None) == "import_module"
            or getattr(node.func, "attr", None) == "import_module"
        ):
            arg = node.args[0] if node.args else None
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                if not arg.value.startswith("."):
                    names.append(arg.value)
            elif not _below_own_package(arg):
                dynamic.append(node.lineno)
    return [n for n in names if n == "vllm" or n.startswith("vllm.")], dynamic


def _imported_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names |= {a.asname or a.name for a in node.names}
    return names


def _root(node: ast.expr) -> ast.expr:
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node


def _import_time(tree: ast.Module):
    """Statements and expressions that run at import: all but function bodies."""
    stack: list[ast.AST] = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            stack += node.decorator_list if not isinstance(node, ast.Lambda) else []
            continue
        yield node
        stack += ast.iter_child_nodes(node)


# Calls to shared code allowed at import: declarations and pure constructors.
# Anything else (registering ops, probing hardware, reading the environment)
# belongs in a function core calls. Calls to the directory's own code are listed
# for review instead.
_IMPORT_CALLS = re.compile(
    r"(dataclasses\.)?(dataclass|field|make_dataclass)|ModelInfo|init_logger"
    r"|(typing\.)?(TypeVar|NamedTuple|TypedDict|NewType|ParamSpec|cast)"
    r"|(collections\.)?namedtuple|frozenset|set|dict|tuple|list|range|len|int"
    r"|float|str|bool|min|max|sum|all|any|sorted|enumerate|zip|getattr|re\.compile"
    r"|(enum\.)?(Enum|IntEnum|auto)|(functools\.)?(cache|lru_cache|partial|wraps)"
    r"|staticmethod|classmethod|property|math\.\w+|(pathlib\.)?Path|os\.path\.\w+"
    r"|threading\.(Lock|RLock)|logging\.getLogger|(triton\.)?(jit|autotune|heuristics"
    r"|Config)|tl\.constexpr|torch\.no_grad|torch\.inference_mode|torch\.(dtype|Size)"
    # Kernel DSL declarations: inline-asm helpers, the null stream.
    r"|asm|fx\.Stream|globals|ImportError|RuntimeError|dict\.fromkeys"
    # Pure lookups: a JIT cache key over the directory's sources, smem per arch.
    r"|source_digest|cutlass\.utils\.get_smem_capacity_in_bytes"
)


def _local_names(tree: ast.Module, own: set[str]) -> set[str]:
    """Names a file defines at module level or imports from its own directory,
    and comprehension variables."""
    names = set(own)
    for node in ast.walk(tree):
        if isinstance(node, ast.comprehension):
            names |= {n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for t in node.targets if isinstance(node, ast.Assign) else [node.target]:
                elts = t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t]
                names |= {e.id for e in elts if isinstance(e, ast.Name)}
    return names


# A comment that lets its line (or the next, on a line of its own) call at
# import; say why next to it.
ALLOW_MARK = "specialized-lint: import-time ok"


def import_effects(
    tree: ast.Module, own: set[str] = frozenset(), lines: list[str] = ()
) -> tuple[list[str], list[str]]:
    """Rule 1 at import, as `line: code`: errors (calls into shared code outside
    a small allow-list, writes to attributes of imported objects) and calls to
    the directory's own code, to review."""
    imported = _imported_names(tree) - own
    local = _local_names(tree, own)
    allowed = set()
    for i, line in enumerate(lines, 1):
        if ALLOW_MARK in line:
            allowed |= {i, i + 1} if line.lstrip().startswith("#") else {i}
    out, review = [], []
    for node in _import_time(tree):
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        elif isinstance(node, ast.Delete):
            targets = node.targets
        for t in targets:
            root = _root(t)
            if (
                isinstance(t, (ast.Attribute, ast.Subscript))
                and isinstance(root, ast.Name)
                and root.id in imported
            ):
                out.append(f"{node.lineno}: {ast.unparse(t)} = ...")
        if not isinstance(node, ast.Call):
            continue
        code = f"{node.lineno}: {ast.unparse(node)[:80]}"
        callee = _root(node.func)
        if _IMPORT_CALLS.fullmatch(ast.unparse(node.func)) or node.lineno in allowed:
            continue
        if isinstance(callee, ast.Call):
            continue  # a method of another call's result, judged by that call
        if isinstance(callee, ast.Name) and callee.id in local:
            review.append(code)
        elif isinstance(callee, ast.Constant):
            continue  # "sep".join(...) and friends
        else:
            out.append(code)
    return out, review


def lint(directory: Path) -> Findings:
    dmod = module_of(directory / "__init__.py")
    out = Findings()
    for f in sorted(directory.rglob("*.py")):
        mod = module_of(f)
        package = mod if f.name == "__init__.py" else mod.rsplit(".", 1)[0]
        tree = ast.parse(f.read_text(), str(f))
        rel = str(f.relative_to(directory))
        names, dynamic = _file_imports(tree, package)
        out.dynamic += [f"{rel}:{line}" for line in dynamic]
        for name in names:
            if _own(name, dmod):
                continue
            out.imports.setdefault(name, []).append(rel)
            if _DIRECTORY.match(name):
                out.cross.append(f"{rel} imports {name}")
        own = {
            a.asname or a.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and (node.level or _own(_resolve(node, package), dmod))
            for a in node.names
        }
        errors, review = import_effects(tree, own, f.read_text().splitlines())
        out.import_effects += [f"{rel}:{e}" for e in errors]
        out.import_calls += [f"{rel}:{e}" for e in review]
        imported_names = _imported_names(tree)
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            for t in targets:
                if not isinstance(t, ast.Attribute):
                    continue
                root = t.value
                while isinstance(root, ast.Attribute):
                    root = root.value
                on_module = isinstance(root, ast.Name) and root.id in imported_names
                if t.attr in PATCHED_ATTRS or on_module:
                    what = f"{ast.unparse(t)} = ..."
                    if t.attr in PATCHED_ATTRS and ast.unparse(t) == f"self.{t.attr}":
                        continue  # its own attribute
                    out.patches.setdefault(what, []).append(rel)
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "setattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value in PATCHED_ATTRS
            ):
                out.patches.setdefault(ast.unparse(node), []).append(rel)
    return out


@functools.cache
def hook_names() -> frozenset[str]:
    """`HOOKS` and `LIFECYCLE` of vllm/models/model.py, read by AST."""
    names: set[str] = set()
    for node in ast.parse((VLLM_ROOT / "models" / "model.py").read_text()).body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) in ("HOOKS", "LIFECYCLE") for t in node.targets
        ):
            names |= set(ast.literal_eval(node.value))
    return frozenset(names)


def hook_forwarding(tree: ast.Module) -> list[str]:
    """Hook-named methods taking *args or **kwargs, as `line: Class.name`: they
    hide a stale signature from the CPU signature test."""
    return [
        f"{f.lineno}: {cls.name}.{f.name}"
        for cls in ast.walk(tree)
        if isinstance(cls, ast.ClassDef)
        for f in cls.body
        if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
        and f.name in hook_names()
        and (f.args.vararg or f.args.kwarg)
    ]


# Where model classes and their hook helpers live.
MODEL_SOURCES = ("models", "model_executor/models")


def forwarding_hooks() -> list[str]:
    """`hook_forwarding` over every model source, as `path:line: Class.name`."""
    return [
        f"{f.relative_to(VLLM_ROOT.parent)}:{x}"
        for root in MODEL_SOURCES
        for f in sorted((VLLM_ROOT / root).rglob("*.py"))
        for x in hook_forwarding(ast.parse(f.read_text(), str(f)))
    ]


def _module_path(module: str) -> Path | None:
    base = VLLM_ROOT.parent / Path(*module.split("."))
    for p in (base.with_suffix(".py"), base / "__init__.py"):
        if p.exists():
            return p
    return None


def _is_module(name: str) -> bool:
    if not name.startswith("vllm."):
        return False
    rel = Path(*name.split("."))
    root = VLLM_ROOT.parent
    return (root / rel).is_dir() or (root / rel).with_suffix(".py").exists()


@functools.cache
def dependencies(directory: Path) -> frozenset[str]:
    """The vllm modules a directory imports directly; with its family's general
    model (see `affected`), the changes that run its tests."""
    return frozenset(m for m in lint(directory).imports if not _DIRECTORY.match(m))


def _general_model(directory: Path) -> str:
    """The family package (its general model's sources), repo-relative."""
    family = family_of(module_of(directory / "__init__.py"))
    return family.replace(".", "/") + "/"


def affected(changed: Iterable[str]) -> list[Path]:
    """Directories whose tests a change to these repo-relative files runs (Rule 4)."""
    changed = list(changed)
    if any(f.startswith(RUN_ALL) for f in changed):
        return directories()
    modules = {
        module_of(VLLM_ROOT.parent / f)
        for f in changed
        if f.startswith("vllm/") and f.endswith(".py")
    }
    out = []
    for d in directories():
        rel = d.relative_to(VLLM_ROOT)
        own = (f"vllm/{rel}/", f"tests/{rel}/")
        # The general model's declaration that lists it.
        listing = f"vllm/{rel.parents[1]}/__init__.py"
        general = _general_model(d)
        in_general = any(
            f.startswith(general) and "/specialized/" not in f for f in changed
        )
        if (
            any(f.startswith(own) or f == listing for f in changed)
            or in_general
            or modules & dependencies(d)
        ):
            out.append(d)
    return out


def _listing_only_adds(path: str, rel: str, base: str) -> bool:
    """Whether a platform `__init__.py` differs from `base` only by `rel`'s
    entry in its `specialized` list."""
    import subprocess

    def parts(text: str) -> tuple[str, list[str]]:
        tree = ast.parse(text)
        listed: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == "specialized":
                listed = list(ast.literal_eval(node.value))
                node.value = ast.Constant(None)
        return ast.dump(tree), [x for x in listed if x != rel]

    old = subprocess.run(
        ["git", "show", f"{base}:{path}"],
        cwd=VLLM_ROOT.parent,
        capture_output=True,
        text=True,
    )
    new = (VLLM_ROOT.parent / path).read_text()
    return old.returncode == 0 and parts(old.stdout) == parts(new)


def _mentions(path: str, *needles: str) -> bool:
    f = VLLM_ROOT.parent / path
    return f.is_file() and any(n in f.read_text() for n in needles)


def fast_track(changed: Iterable[str], base: str = "HEAD") -> tuple[str, list[str]]:
    """The one directory a PR's repo-relative paths stay within, and the paths
    outside its fast-track scope: its sources and tests, its line in the general
    model's `specialized` list, and recipes, CI step files and docs that name it."""
    changed = list(changed)
    by_dir = {}
    for d in directories():
        rel = str(d.relative_to(VLLM_ROOT))
        own = (f"vllm/{rel}/", f"tests/{rel}/")
        by_dir[d] = [f for f in changed if f.startswith(own)]
    owners = [d for d, files in by_dir.items() if files]
    if len(owners) != 1:
        return "", changed
    d = owners[0]
    rel = d.relative_to(VLLM_ROOT)
    listing = f"vllm/{rel.parents[1]}/__init__.py"
    listed = ".".join(rel.parts[rel.parts.index("specialized") :])
    tests = f"models/{rel.relative_to('models')}/"
    outside = []
    for f in changed:
        if f in by_dir[d]:
            continue
        if f == listing and _listing_only_adds(f, listed, base):
            continue
        if f.startswith(".buildkite/") and _mentions(f, tests):
            continue
        if f.startswith("docs/") and _mentions(f, f"vllm/{rel}", f"tests/{rel}"):
            continue
        recipe = f.startswith("recipes/") and _mentions(f, "specialized-model")
        if recipe and _mentions(f, f'"{d.name}"', f" {d.name}"):
            continue
        outside.append(f)
    return str(Path("vllm") / rel), outside


def main() -> int:
    args = sys.argv[1:]
    if "--fast-track" in args:
        base = "HEAD"
        if "--base" in args:
            base = args.pop(args.index("--base") + 1)
            args.remove("--base")
        directory, outside = fast_track(args[args.index("--fast-track") + 1 :], base)
        if not directory:
            print("not fast-track: the changes don't stay in one directory")
        elif outside:
            print(f"not fast-track ({directory}): {', '.join(outside)}")
        else:
            print(f"fast-track: {directory}")
        return int(not directory or bool(outside))
    if "--affected" in args:
        for d in affected(args[args.index("--affected") + 1 :]):
            print(d.relative_to(VLLM_ROOT.parent))
        return 0
    failed = False
    for d in directories():
        f = lint(d)
        print(
            f"# {d.relative_to(VLLM_ROOT.parent)}: {len(f.imports)} vllm modules "
            f"imported, {len(f.patches)} patches and {len(f.import_calls)} "
            "import-time calls of its own code to review"
        )
        if "-v" in args:
            for k in sorted(f.imports):
                print(f"  import {k}  <- {sorted(set(f.imports[k]))[:3]}")
            for k, v in sorted(f.patches.items()):
                print(f"  patch {k}  <- {sorted(set(v))[:3]}")
            for x in f.import_calls:
                print(f"  import-time call {x}")
        errors = f.cross + [f"non-literal import_module at {x}" for x in f.dynamic]
        errors += [f"runs at import: {x}" for x in f.import_effects]
        for line in errors:
            print(f"  ERROR {line}")
        failed |= bool(errors)
    for x in forwarding_hooks():
        print(f"ERROR hook forwards *args/**kwargs (name its parameters): {x}")
        failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
