"""LocalCode Bench as Inspect AI tasks.

    inspect eval localcode_evals/engine_speed  --model localcode/<model> [-T endpoint=http://127.0.0.1:8080]
    inspect eval localcode_evals/fresh_codegen --model localcode/<model> [-T endpoint=...] --epochs 3
    inspect eval localcode_evals/bench         --model localcode/<model> -T split=regression --epochs 5

engine_speed and fresh_codegen are the inference bench: requests straight to an OpenAI-compatible endpoint (a
running `localcode serve` or llama-server given by `-T endpoint=`, or a runtime started for the installed model,
exactly as the agent tasks start one). bench is the model track: the ten task families run through the real UI.

The task files are generated (evals/bench/families) for a seed that changes every release; `-T seed=` pins one.
Usually run through `python -m localcode_bench run`, which adds epochs, A B B A pairing and the Mac's state.
"""
from __future__ import annotations

import json
import math
import uuid
from pathlib import Path

import anyio
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput
from inspect_ai.scorer import (Score, SampleScore, Scorer, Target, Value, accuracy, grouped, mean, metric, scorer,
                               stderr)
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import concurrency, sandbox

from localcode_bench import families as fam
from localcode_bench.inference import client, prompts
from localcode_bench.transcript import RATE_KEYS, analyze

from .agent import localcode_ui, runtime_for
from .suite import hidden_tests, measurements, samples


# ----------------------------------------------------------------------------- metrics

@metric
def median() -> object:
    """Median of the finite values (speeds are skewed; a median resists one slow request)."""
    def compute(scores: list[SampleScore]) -> Value:
        xs = sorted(v for s in scores if isinstance(v := s.score.as_float(), float) and math.isfinite(v))
        if not xs:
            return float("nan")
        n = len(xs)
        return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2
    return compute


@metric
def per_100_calls() -> object:
    """Process events per 100 tool calls, pooled over samples (each sample already averaged over epochs)."""
    def compute(scores: list[SampleScore]) -> Value:
        rows = [s.score.value for s in scores if isinstance(s.score.value, dict)]
        calls = sum(float(r.get("calls") or 0) for r in rows)
        return {k: (100.0 * sum(float(r.get(k) or 0) for r in rows) / calls if calls else float("nan")) for k in RATE_KEYS}
    return compute


@metric
def budget_success() -> object:
    """Share of trials that passed with fewer than 3 failed tool calls (a tight error budget)."""
    def compute(scores: list[SampleScore]) -> Value:
        xs = [float(s.score.value.get("budget_success") or 0) for s in scores if isinstance(s.score.value, dict)]
        return sum(xs) / len(xs) if xs else float("nan")
    return compute


# ----------------------------------------------------------------------------- endpoint

async def _endpoint(state: TaskState, endpoint: str | None, api_key_file: str | None, ram_gb: int | None,
                    env: dict[str, str]) -> tuple[str, str | None, str, dict]:
    if endpoint:
        key = Path(api_key_file).expanduser().read_text().strip() if api_key_file else None
        return endpoint, key, state.model.name, {"endpoint": endpoint, "requested": state.model.name}
    if state.model.api != "localcode":
        raise RuntimeError("run with --model localcode/<installed model> or give -T endpoint=<url>")
    rt = await anyio.to_thread.run_sync(runtime_for, state.model.name, ram_gb, env)
    return f"http://127.0.0.1:{rt.mport}", rt.key, rt.alias, rt.describe()


SPEED_KEYS = ("ttft_s", "prefill_tps", "decode_tps", "completion_tokens", "prompt_tokens", "total_s", "draft_acceptance")


def _num(v) -> float:
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else float("nan")


@scorer(metrics={k: [median(), grouped(median(), "kind")] for k in SPEED_KEYS})
def speed() -> Scorer:
    """The server's own speeds for this request; unknown stays NaN, never zero."""
    async def score(state: TaskState, target: Target) -> Score:
        r = state.store.get("reply") or {}
        return Score(value={k: _num(r.get(k)) for k in SPEED_KEYS},
                     metadata={**{k: r.get(k) for k in ("error", "finish_reason", "server_timings", "draft_n", "draft_accepted", "reasoning_chars")},
                               "runtime": state.store.get("runtime"), "drafter": state.metadata.get("drafter")})
    return score


# ----------------------------------------------------------------------------- engine speed

@solver
def probe_endpoint(endpoint: str | None = None, api_key_file: str | None = None, ram_gb: int | None = None,
                   env: dict | None = None) -> Solver:
    overrides = {str(k): str(v) for k, v in (env or {}).items()}

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        p = state.metadata
        async with concurrency("localcode", 1):
            base, key, model, runtime = await _endpoint(state, endpoint, api_key_file, ram_gb, overrides)
            if p["kind"] == "prefill":
                ctx = (client.props(base, key).get("default_generation_settings") or {}).get("n_ctx")
                if ctx and p["prompt_tokens"] + 512 > ctx:
                    state.store.set("reply", {"error": f"skipped: {p['prompt_tokens']} tokens do not fit n_ctx {ctx}"})
                    state.output = ModelOutput.from_content(model=str(state.model), content="")
                    return state
                text = prompts.synthetic_prompt(p["prompt_tokens"], uuid.uuid4().hex)
            else:
                text = p["prompt"]
            reply = await anyio.to_thread.run_sync(lambda: client.chat(base, model, text, api_key=key, max_tokens=p["max_tokens"],
                                                                       ignore_eos=p["ignore_eos"]))
        state.store.set("reply", reply.to_dict())
        state.store.set("runtime", runtime)
        state.output = ModelOutput.from_content(model=str(state.model), content=reply.text[:4000])
        return state

    return solve


@task
def engine_speed(endpoint: str | None = None, api_key_file: str | None = None, sizes: str = "1024,8192",
                 decode_tokens: int = 512, drafter: str = "unknown", ram_gb: int | None = None, env: dict | None = None) -> Task:
    """Decode, prefill and time to first token on fixed prompts. Use --epochs for repeats.

    drafter: a label recorded with every sample (on, off, unknown); the server's own draft counts are recorded too,
    so a mislabelled run shows up. With no endpoint, `-T env='{"LOCALCODE_LLAMA_CPP_MTP_DRAFT": "0"}'` starts the
    model without its drafter.
    """
    data = [Sample(id=p["id"], input=p.get("prompt") or p["id"], metadata={**p, "drafter": drafter})
            for p in prompts.probes([int(x) for x in str(sizes).split(",") if x], decode_tokens)]
    return Task(dataset=data, solver=probe_endpoint(endpoint, api_key_file, ram_gb, env), scorer=[speed()],
                name="engine_speed", tags=["inference", f"drafter-{drafter}"])


# ----------------------------------------------------------------------------- fresh code generation

CODE_SUFFIX = "\n\nReply with the complete contents of {file} in a single fenced code block and nothing else."


@solver
def codegen_endpoint(endpoint: str | None = None, api_key_file: str | None = None, ram_gb: int | None = None,
                     env: dict | None = None, max_tokens: int = 4096, temperature: float = 0.0) -> Solver:
    overrides = {str(k): str(v) for k, v in (env or {}).items()}

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        spec = json.loads((Path(state.metadata["task_dir"]) / "tests" / "spec.json").read_text())
        prompt = state.user_prompt.text.strip() + CODE_SUFFIX.format(file=spec["file"])
        async with concurrency("localcode", 1):
            base, key, model, runtime = await _endpoint(state, endpoint, api_key_file, ram_gb, overrides)
            reply = await anyio.to_thread.run_sync(lambda: client.chat(base, model, prompt, api_key=key, max_tokens=max_tokens,
                                                                       temperature=temperature))
        sb = sandbox()
        for cmd in (["git", "init", "-q"], ["git", "add", "-A"],
                    ["git", "-c", "maintenance.auto=false", "-c", "gc.auto=0", "-c", "user.email=e@x", "-c", "user.name=e", "commit", "-qm", "init", "--allow-empty"]):
            await sb.exec(cmd)
        if not reply.error and reply.text.strip():
            await sb.write_file(spec["file"], client.extract_code(reply.text, spec["lang"]))
        await sb.write_file(".eval/final.txt", reply.text)
        await sb.write_file(".eval/diff.txt", (spec["file"] + "\n") if reply.text.strip() and not reply.error else "")
        state.store.set("reply", reply.to_dict())
        state.store.set("runtime", runtime)
        # hidden_tests reads these: a failed request cannot pass.
        state.store.set("metrics", {"wall_s": reply.total_s, "decode_tps": reply.decode_tps, "prefill_tps": reply.prefill_tps,
                                    "runtime_failed": bool(reply.error), "truncated": reply.finish_reason == "length",
                                    "usage_tokens": {"output": reply.completion_tokens} if reply.completion_tokens is not None else None})
        state.output = ModelOutput.from_content(model=str(state.model), content=reply.text)
        return state

    return solve


def _generated(seed: str | None, families: list[str], split: str | None = None, ids: str | None = None) -> tuple[Path, str]:
    seed = seed or fam.release_seed()
    root = fam.default_root(seed)
    fam.materialize(root, seed, families, split, ids.split(",") if ids else None)
    return root, seed


@task
def fresh_codegen(endpoint: str | None = None, api_key_file: str | None = None, seed: str | None = None, ids: str | None = None,
                  max_tokens: int = 4096, temperature: float = 0.0, drafter: str = "unknown", ram_gb: int | None = None,
                  env: dict | None = None) -> Task:
    """Write a new file from a written spec in one request; scored by hidden tests and by speed."""
    root, seed = _generated(seed, ["fresh_codegen"], None, ids)
    data = samples(None, None, root)
    if ids:
        data = [s for s in data if s.id in set(ids.split(","))]
    for s in data:
        s.metadata["drafter"] = drafter
        s.metadata["kind"] = "codegen"
    return Task(dataset=data, solver=codegen_endpoint(endpoint, api_key_file, ram_gb, env, max_tokens, temperature),
                scorer=[bench_tests(), measurements(), speed()], sandbox="workspace", name="fresh_codegen",
                tags=["inference", "codegen", f"seed-{seed}", f"drafter-{drafter}"])


# ----------------------------------------------------------------------------- the model track

@scorer(metrics=[accuracy(), stderr(cluster="family"), grouped(accuracy(), "family", all=False)])
def bench_tests() -> Scorer:
    """The task's own grader (hidden_tests), with the accuracy clustered and grouped by family."""
    inner = hidden_tests()

    async def score(state: TaskState, target: Target) -> Score:
        return await inner(state, target)
    return score


@scorer(metrics=[per_100_calls(), budget_success(), {"calls": [mean()], "loops": [mean()], "failed_calls": [mean()]}])
def process() -> Scorer:
    """Process metrics from the trial's UI events (localcode_bench.transcript): loops, invalid and printed calls,
    refusals, missing files, edit misses, rewrites, questions. Never part of pass or fail."""
    async def score(state: TaskState, target: Target) -> Score:
        sb = sandbox()
        workspace = (await sb.exec(["pwd", "-P"])).stdout.strip()
        turns = []
        for i in range(1, int(state.metadata.get("turns") or 1) + 1):
            try:
                text = await sb.read_file(f".eval/events-turn{i}.jsonl")
            except Exception:  # noqa: BLE001 - a turn that never ran has no events
                break
            rows = []
            for line in text.splitlines():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
            turns.append(rows)
        counts = analyze(turns, set(state.metadata.get("workspace_files") or []), workspace)
        m = state.store.get("metrics") or {}
        try:
            passed = bool(json.loads(await sb.read_file(".eval/reward.json")).get("pass"))
        except Exception:  # noqa: BLE001
            passed = False
        passed = passed and not m.get("timed_out") and not m.get("runtime_failed")
        return Score(value={**counts, "budget_success": float(passed and counts["failed_calls"] < 3)},
                     metadata={"passed": passed})
    return score


@task
def bench(split: str = "regression", families: str | None = None, ids: str | None = None, seed: str | None = None,
          ram_gb: int | None = None, env: dict | None = None) -> Task:
    """The ten task families through the real UI. split: regression, capability or heldout."""
    names = [f.strip() for f in families.split(",")] if families else list(fam.FAMILIES)
    root, seed = _generated(seed, names, split, ids)
    data = [s for s in samples(None, None, root) if s.metadata.get("split") == split and s.metadata.get("family") in names]
    if ids:
        data = [s for s in data if s.id in set(ids.split(","))]
    if not data:
        raise ValueError(f"no bench tasks for split={split} families={names}")
    runtime_envs = {json.dumps(s.metadata.get("runtime_env") or {}, sort_keys=True) for s in data}
    if len(runtime_envs) > 1:
        raise ValueError("these families need different server settings; run survives_compaction on its own "
                         "(-T families=survives_compaction) or use `python -m localcode_bench run`")
    merged = {**json.loads(runtime_envs.pop()), **(env or {})}
    return Task(dataset=data, solver=localcode_ui(ram_gb=ram_gb, env=merged), scorer=[bench_tests(), measurements(), process()],
                sandbox="workspace", name="bench", tags=[f"split-{split}", f"seed-{seed}"] + ([f"ram{ram_gb}"] if ram_gb else []))
