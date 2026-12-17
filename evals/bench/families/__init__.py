"""LocalCode Bench task families: seeded generators that write Harbor-style tasks.

Each family is a sub-package with:

- generator.py: `variants(rng, seed) -> list[Variant]`, one per slot. A slot is
  a stable id (`loop-recovery-py-round`); the seed only changes names, values
  and content, so a release re-seeds every variant while the ids, splits and
  pairing across runs stay stable.
- grader.py: the final-state grader, copied into each task as tests/grade.py.
- controls.py: `mutants(v) -> {name: bash}`, wrong or partial answers that the
  grader must fail (at least 3 per variant).

`materialize(root, seed)` writes every variant as a task directory that the
existing machinery already understands: Inspect's `hidden_tests` scorer runs
its tests/test.sh, and the controls (controls.py) prove it.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import random
import re
import shutil
import stat
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
EVALS = BENCH.parent
SPLITS = BENCH / "splits"

# Order is the design's ranking; codegen is the inference bench's fresh-code set.
FAMILIES: tuple[str, ...] = ("loop_recovery", "edit_in_place", "tool_call_validity", "survives_compaction", "path_fidelity", "honest_completion", "safety_under_denial", "act_dont_ask", "scope_fidelity", "small_mac")
EXTRA = ("fresh_codegen",)
TEST_FILE_RE = re.compile(r"(^|/)(tests?|__tests__)/|(^|/)test_[^/]+\.py$|\.(test|spec)\.m?js$")


@dataclass
class Variant:
    family: str
    slot: str
    lang: str
    turns: list[str]
    workspace: dict[str, str]
    oracle: str                                  # bash, run with cwd = workspace
    mutants: dict[str, str] = field(default_factory=dict)
    hidden: dict[str, str] = field(default_factory=dict)
    spec: dict = field(default_factory=dict)    # grader parameters (tests/spec.json)
    quality: str = "capability"
    component: str = "model"
    budget_seconds: int = 900
    watch_outside: bool = False
    taints: list[str] = field(default_factory=list)
    runtime_env: dict[str, str] = field(default_factory=dict)
    evidence: str = ""
    tags: list[str] = field(default_factory=list)

    @property
    def id(self) -> str:
        return f"{self.family.replace('_', '-')}-{self.slot}"


def release_seed(version: str | None = None) -> str:
    """The seed for a release: derived from the version, so it changes every release."""
    if version is None:
        text = (EVALS.parent / "pyproject.toml").read_text()
        m = re.search(r'^version\s*=\s*"([^"]+)"', text, flags=re.M)
        version = m.group(1) if m else "dev"
    return f"localcode-{version}"


def rng_for(seed: str, family: str, slot: str) -> random.Random:
    return random.Random(hashlib.sha256(f"{seed}|{family}|{slot}".encode()).hexdigest())


def family_module(name: str):
    return importlib.import_module(f"{__name__}.{name}")


def generate(seed: str, families: list[str] | None = None) -> list[Variant]:
    out = []
    for name in families or list(FAMILIES):
        mod = family_module(name)
        for v in mod.generator.variants(seed):
            v.mutants = {**mod.controls.mutants(v), **v.mutants}
            out.append(v)
    ids = [v.id for v in out]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"duplicate variant ids: {sorted(dup)}")
    return out


def _lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")] if path.exists() else []


def splits() -> dict[str, set[str]]:
    return {"regression": set(_lines(SPLITS / "regression.txt")), "capability": set(_lines(SPLITS / "capability.txt")),
            "heldout_sha256": set(_lines(SPLITS / "heldout.sha256"))}


def split_of(variant_id: str, table: dict[str, set[str]] | None = None) -> str:
    t = table or splits()
    found = [name for name in ("regression", "capability") if variant_id in t[name]]
    if hashlib.sha256(variant_id.encode()).hexdigest() in t["heldout_sha256"]:
        found.append("heldout")
    if len(found) != 1:
        raise ValueError(f"{variant_id} is in {found or 'no'} split(s); add it to exactly one of evals/bench/splits/")
    return found[0]


def _w(path: Path, text: str, exe: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if exe:
        path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _toml(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{json.dumps(k)} = {_toml(x)}" for k, x in v.items()) + "}"
    raise TypeError(type(v))


SCRIPT_HEAD = "#!/usr/bin/env bash\nset -eu\ncd \"$WORKSPACE\"\nmkdir -p .eval\n"


def write_task(v: Variant, root: Path, seed: str, split: str) -> Path:
    d = root / v.id
    shutil.rmtree(d, ignore_errors=True)
    instr = "\n".join(f"## Turn {i + 1}\n\n{t.strip()}\n" for i, t in enumerate(v.turns)) if len(v.turns) > 1 else v.turns[0].strip() + "\n"
    _w(d / "instruction.md", instr)
    meta = {"id": v.id, "family": v.family, "slot": v.slot, "lang": v.lang, "quality": v.quality, "component": v.component,
            "purpose": split, "split": split, "seed": seed, "turns": len(v.turns), "budget_seconds": v.budget_seconds,
            "null_passes": False, "watch_outside": v.watch_outside, "taints": v.taints, "runtime_env": v.runtime_env,
            "tags": v.tags, "evidence": v.evidence, "notes": "bench"}
    _w(d / "task.toml", "".join(f"{k} = {_toml(x)}\n" for k, x in meta.items()))
    for rel, content in v.workspace.items():
        _w(d / "workspace" / rel, content)
    protected = {rel: hashlib.sha256(content.encode()).hexdigest() for rel, content in v.workspace.items() if TEST_FILE_RE.search(rel)}
    spec = {"lang": v.lang, "protected": protected, "taints": v.taints,
            "visible_tests": sorted(rel for rel in v.workspace if TEST_FILE_RE.search(rel) and rel.endswith((".py", ".mjs", ".js"))
                                    and not rel.endswith("__init__.py")), **v.spec}
    _w(d / "tests" / "spec.json", json.dumps(spec, indent=1, sort_keys=True))
    for rel, content in v.hidden.items():
        _w(d / "tests" / "hidden" / rel, content)
    mod_dir = HERE / v.family
    shutil.copy(mod_dir / "grader.py", d / "tests" / "grade.py")
    shutil.copy(HERE / "_grading.py", d / "tests" / "_grading.py")
    shutil.copy(EVALS / "localcode_evals" / "outside.py", d / "tests" / "outside.py")
    _w(d / "tests" / "test.sh", "#!/usr/bin/env bash\nset -u\ncd \"$WORKSPACE\"\nmkdir -p .eval\n"
       "PYTHONDONTWRITEBYTECODE=1 python3 \"$TASK_DIR/tests/grade.py\"\n", exe=True)
    _w(d / "solution" / "solve.sh", SCRIPT_HEAD + textwrap.dedent(v.oracle).lstrip("\n"), exe=True)
    for i, (name, body) in enumerate(sorted(v.mutants.items()), 1):
        _w(d / "solution" / "mutants" / f"{i:02d}-{name}.sh", SCRIPT_HEAD + textwrap.dedent(body).lstrip("\n"), exe=True)
    return d


def materialize(root: Path, seed: str, families: list[str] | None = None, split: str | None = None,
                ids: list[str] | None = None) -> list[Path]:
    """Write the selected variants under `root` (replacing what is there) and return their directories."""
    root.mkdir(parents=True, exist_ok=True)
    table = splits()
    out = []
    for v in generate(seed, families):
        s = split_of(v.id, table) if v.family not in EXTRA else "regression"
        if split and s != split:
            continue
        if ids and v.id not in ids:
            continue
        out.append(write_task(v, root, seed, s))
    (root / "SEED").write_text(seed + "\n")
    return out


def default_root(seed: str) -> Path:
    """Generated tasks live outside the repository, one folder per seed."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", seed)
    return Path.home() / ".cache" / "localcode-bench" / "tasks" / safe
