"""#1568: every two-node launcher reads the worker's claim before it touches a node.

A launcher that starts rank 1 while a claim holds the worker shares its GPU
memory: a refused start, or a tainted run and a smaller earlyoom margin. The
check lives in `scripts/worker_claim.py`; this guard makes a new
`scripts/*_two_node.py` that forgets it fail here, not on the cluster.

For each launcher, the AST of `start` (and of a `prepare` that reads
`args.rank`) must call `worker_claim.refusal` before its first call that
touches a node. A call touches a node when it is:

- `subprocess.<anything>` (`run`, `Popen`, ...): every launcher reaches the
  head with `bash -c` and the worker with `ssh` through it
  (`tensorfold_native_two_node.start`, `vllm_two_node.start`);
- `node_shell`, or any `node_image.<attr>` (`inspect_image`, `probe`): the
  vLLM launcher's probes, image checks and cache directories;
- `os.system`;
- a function in the same module that makes such a call, directly or through
  another one: `on_node` and `node_identity` (inkling2, ling31),
  `check_same_image`, `head_image_id` and `prepare_cache` (vllm).

Order is source position (line, then column) inside the function: the first
`worker_claim.refusal` call must come before the first touching call. A
conditional gate (`if args.rank == 1 and ...`) counts by position too.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
LAUNCHERS = sorted((ROOT / "scripts").glob("*_two_node.py"))

#: Module names whose every attribute call touches a node.
TOUCHING_MODULES = frozenset({"subprocess", "node_image"})
#: Bare names that touch a node (imported with `from node_image import ...`).
TOUCHING_NAMES = frozenset({"node_shell"})


def _call_name(call: ast.Call) -> tuple[str | None, str]:
    """(module or None, name) of a call: `subprocess.run` -> ("subprocess", "run")."""
    func = call.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return func.value.id, func.attr
    if isinstance(func, ast.Name):
        return None, func.id
    return None, ""


def _calls(fn: ast.AST) -> list[ast.Call]:
    found = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
    return sorted(found, key=lambda c: (c.lineno, c.col_offset))


def _primitive(call: ast.Call) -> bool:
    module, name = _call_name(call)
    if module in TOUCHING_MODULES or (module, name) == ("os", "system"):
        return True
    return module is None and name in TOUCHING_NAMES


def touching_functions(tree: ast.Module) -> set[str]:
    """Module-level functions that touch a node, directly or transitively."""
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    touching = {name for name, fn in fns.items() if any(map(_primitive, _calls(fn)))}
    while True:
        more = {
            name
            for name, fn in fns.items()
            if name not in touching
            and any(
                _call_name(c)[0] is None and _call_name(c)[1] in touching
                for c in _calls(fn)
            )
        }
        if not more:
            return touching
        touching |= more


def _reads_rank(fn: ast.FunctionDef) -> bool:
    return any(
        isinstance(n, ast.Attribute)
        and n.attr == "rank"
        and isinstance(n.value, ast.Name)
        and n.value.id == "args"
        for n in ast.walk(fn)
    )


def gate_problems(source: str) -> list[str]:
    """Each way a launcher's entry points miss the gate; empty means gated."""
    tree = ast.parse(source)
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    if "start" not in fns:
        return ["no `start` function"]
    entries = [fns["start"]]
    if "prepare" in fns and _reads_rank(fns["prepare"]):
        entries.append(fns["prepare"])
    touching = touching_functions(tree)
    problems = []
    for fn in entries:
        calls = _calls(fn)
        gate = next(
            (c for c in calls if _call_name(c) == ("worker_claim", "refusal")), None
        )
        first = next(
            (
                c
                for c in calls
                if _primitive(c)
                or (_call_name(c)[0] is None and _call_name(c)[1] in touching)
            ),
            None,
        )
        if gate is None:
            problems.append(f"`{fn.name}` never calls worker_claim.refusal")
        elif first is not None and (first.lineno, first.col_offset) < (
            gate.lineno,
            gate.col_offset,
        ):
            problems.append(
                f"`{fn.name}` touches a node (line {first.lineno}) before it calls "
                f"worker_claim.refusal (line {gate.lineno})"
            )
    return problems


def test_the_launchers_are_found() -> None:
    names = {p.name for p in LAUNCHERS}
    assert {
        "vllm_two_node.py",
        "inkling2_two_node.py",
        "ling31_two_node.py",
        "tensorfold_native_two_node.py",
    } <= names


@pytest.mark.parametrize("path", LAUNCHERS, ids=lambda p: p.name)
def test_each_launcher_reads_the_workers_claim_first(path: pathlib.Path) -> None:
    problems = gate_problems(path.read_text())
    assert not problems, f"{path.name}: " + "; ".join(problems)


def test_the_node_helpers_are_seen_as_touching_a_node() -> None:
    """The list the order check uses, pinned against the real launchers."""
    expect = {
        "vllm_two_node.py": {"check_same_image", "head_image_id", "prepare_cache"},
        "inkling2_two_node.py": {"on_node"},
        "ling31_two_node.py": {"on_node", "node_identity"},
    }
    for name, helpers in expect.items():
        tree = ast.parse((ROOT / "scripts" / name).read_text())
        assert helpers <= touching_functions(tree), name


UNGATED = """
import subprocess

def on_node(rank, command):
    return subprocess.run(["ssh", "w", command])

def start(args):
    on_node(1, "docker run x")
    return 0
"""

LATE = """
import subprocess
import worker_claim

def start(args):
    subprocess.run(["ssh", "w", "docker run x"])
    if worker_claim.refusal("w"):
        return 1
    return 0
"""

GATED = """
import subprocess
import worker_claim

def helper():
    return 1

def start(args):
    helper()
    if worker_claim.refusal("w"):
        return 1
    subprocess.run(["ssh", "w", "docker run x"])
    return 0

def prepare(args):
    if args.rank == 1 and worker_claim.refusal("w"):
        return 1
    subprocess.run(["ssh", "w", "x"])
    return 0
"""

UNGATED_PREPARE = """
import subprocess
import worker_claim

def start(args):
    if worker_claim.refusal("w"):
        return 1
    return 0

def prepare(args):
    subprocess.run(["ssh", "w", str(args.rank)])
    return 0
"""


@pytest.mark.parametrize(
    "source, problem",
    [
        (UNGATED, "never calls"),
        (LATE, "before it calls"),
        (UNGATED_PREPARE, "`prepare` never calls"),
        ("def stop(args):\n    return 0\n", "no `start`"),
    ],
)
def test_the_guard_fails_a_launcher_without_the_gate(source: str, problem: str) -> None:
    assert any(problem in p for p in gate_problems(source))


def test_the_guard_passes_a_gated_launcher() -> None:
    assert gate_problems(GATED) == []
