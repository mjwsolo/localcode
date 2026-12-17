"""LocalCode Bench command line: a thin wrapper over `inspect eval`.

    python -m localcode_bench controls  [--existing] [--seed S] [--families a,b] [--oracle-runs 5]
    python -m localcode_bench generate  [--seed S] [--out DIR]
    python -m localcode_bench inference --model M [--endpoint URL] [--drafter both|on|off] [--repeats 3] [--pairs 2]
    python -m localcode_bench run       --model M [--baseline-model B | --baseline-env JSON] [--split regression]
                                        [--tier 16] [--epochs 5] [--pairs 2]
    python -m localcode_bench report    LOG_DIR [LOG_DIR ...] [--margin 0.05] [--mlflow [URI]]
    python -m localcode_bench tiers     [--tier 16]

See evals/bench/README.md.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from . import families as fam

HERE = Path(__file__).resolve().parent
NO_DRAFTER = {"LOCALCODE_LLAMA_CPP_MTP_DRAFT": "0"}


def _tiers() -> dict:
    return tomllib.loads((HERE / "tiers.toml").read_text())


def _log_dir(arg: str | None, label: str) -> Path:
    if arg:
        return Path(arg).expanduser().resolve()
    return Path.home() / ".cache" / "localcode-bench" / "logs" / f"{time.strftime('%Y%m%d-%H%M%S')}-{label}"


def cmd_controls(a) -> int:
    from . import controls
    seed = a.seed or fam.release_seed()
    root = Path(tempfile.mkdtemp(prefix="localcode-bench-tasks-")).resolve()
    try:
        names = a.families.split(",") if a.families else list(fam.FAMILIES) + list(fam.EXTRA)
        dirs = [fam.write_task(v, root, seed, fam.split_of(v.id) if v.family not in fam.EXTRA else "regression")
                for v in fam.generate(seed, names)]
        if a.existing:
            dirs = controls.task_dirs(HERE.parent / "tasks") + dirs
        results = controls.run_controls(dirs, a.oracle_runs, a.jobs)
        print(controls.render(results, a.verbose))
        print(f"\nseed {seed}; per family:")
        for f, s in sorted(controls.by_family(results).items()):
            print(f"  {f:<22} {s['ok']}/{s['tasks']} tasks clean  oracle {s['oracle'][0]}/{s['oracle'][1]}  "
                  f"no-op {s['noop'][0]}/{s['noop'][1]}  mutants {s['mutants'][0]}/{s['mutants'][1]}")
        return 0 if all(r.ok or r.skipped for r in results) else 1
    finally:
        shutil.rmtree(root, ignore_errors=True)


def cmd_generate(a) -> int:
    seed = a.seed or fam.release_seed()
    out = Path(a.out).expanduser().resolve() if a.out else fam.default_root(seed)
    dirs = fam.materialize(out, seed, a.families.split(",") if a.families else list(fam.FAMILIES) + list(fam.EXTRA))
    print(f"{len(dirs)} tasks for seed {seed} in {out}")
    return 0


def _maybe_mlflow(a, log_dir: Path) -> None:
    if a.mlflow is None:
        return
    from . import report, tracking
    rows = report.load(log_dir)
    ids = tracking.log_run(rows, a.mlflow or tracking.DEFAULT_URI, run_label=log_dir.name)
    print(f"logged {len(ids)} MLflow run(s) to {a.mlflow or tracking.DEFAULT_URI}")


def cmd_inference(a) -> int:
    from . import report, run
    log_dir = _log_dir(a.log_dir, "inference")
    seed = a.seed or fam.release_seed()
    common = {"seed": seed}
    speed_args = {"sizes": a.sizes, "decode_tokens": a.decode_tokens}
    if a.endpoint:
        if a.drafter == "both":
            print("With --endpoint the server's drafter is whatever it was started with. Run once per setting with "
                  "--drafter on / --drafter off (and --arm A / --arm B), then report both folders together.", file=sys.stderr)
            return 2
        ep = {"endpoint": a.endpoint, **({"api_key_file": a.api_key_file} if a.api_key_file else {})}
        arms = [run.Arm(a.arm, a.model, {}, f"endpoint drafter={a.drafter}")]
        tasks = [("localcode_evals/engine_speed", {**ep, **speed_args, "drafter": a.drafter}),
                 ("localcode_evals/fresh_codegen", {**ep, **common, "drafter": a.drafter})]
        order = [arms[0]] * max(1, a.pairs)
        records = run.run_arms(order, tasks, a.repeats, log_dir, a.ram_gb, own_engines=1, position_offset=a.position)
    else:
        on, off = run.Arm("A", a.model, {}, "drafter on"), run.Arm("B", a.model, dict(NO_DRAFTER), "drafter off")
        order = run.abba(on, off, a.pairs) if a.drafter == "both" else [on if a.drafter == "on" else off] * a.pairs
        tasks = [("localcode_evals/engine_speed", {**speed_args}), ("localcode_evals/fresh_codegen", {**common})]
        records = []
        for arm in order:
            label = "on" if arm is on else "off"
            records += run.run_arms([arm], [(t, {**args, "drafter": label}) for t, args in tasks], a.repeats, log_dir,
                                    a.ram_gb, position_offset=len(records))
    print(report.render(report.load(log_dir), margin=a.margin))
    _maybe_mlflow(a, log_dir)
    print(f"\nlogs: {log_dir}  (inspect view --log-dir {log_dir})")
    return 0 if records else 1


def _bench_tasks(split: str, families: list[str], seed: str, compaction_ctx: int, context: str | int | None) -> list[tuple[str, dict]]:
    env = {"LOCALCODE_OVERRIDE_NCTX": str(context)} if isinstance(context, int) else {}
    main = [f for f in families if f != "survives_compaction"]
    out = []
    if main:
        out.append(("localcode_evals/bench", {"split": split, "families": ",".join(main), "seed": seed, **({"env": env} if env else {})}))
    if "survives_compaction" in families:
        out.append(("localcode_evals/bench", {"split": split, "families": "survives_compaction", "seed": seed,
                                              "env": {"LOCALCODE_OVERRIDE_NCTX": str(compaction_ctx)}}))
    return out


def cmd_run(a) -> int:
    from . import report, run
    cfg = _tiers()
    d = cfg.get("defaults", {})
    seed = a.seed or fam.release_seed()
    names = a.families.split(",") if a.families else list(fam.FAMILIES)
    ram_gb = a.ram_gb or a.tier
    epochs = a.epochs or d.get("epochs", 5)
    tasks = _bench_tasks(a.split, names, seed, int(d.get("compaction_context", 12288)), None)
    log_dir = _log_dir(a.log_dir, f"bench-{a.split}")
    models = [a.model] if a.model else [m["model"] for m in cfg.get("tier", {}).get(str(a.tier), {}).get("models", [])]
    if not models:
        print("give --model, or --tier with models listed in tiers.toml", file=sys.stderr)
        return 2
    if a.baseline_model or a.baseline_env or a.candidate_env:
        if len(models) != 1:
            print("an A/B run compares one model", file=sys.stderr)
            return 2
        base = run.Arm("A", a.baseline_model or models[0], json.loads(a.baseline_env or "{}"), "baseline")
        cand = run.Arm("B", models[0], json.loads(a.candidate_env or "{}"), "candidate")
        run.run_arms(run.abba(base, cand, a.pairs or d.get("pairs", 2)), tasks, epochs, log_dir, ram_gb)
    else:
        for i, m in enumerate(models):
            run.run_arms([run.Arm("A", m)], tasks, epochs, log_dir, ram_gb, position_offset=2 * i)
    print(report.render(report.load(log_dir), margin=a.margin or d.get("margin", 0.05)))
    _maybe_mlflow(a, log_dir)
    print(f"\nlogs: {log_dir}  (inspect view --log-dir {log_dir})")
    return 0


def cmd_report(a) -> int:
    from . import report
    rows = []
    for d in a.log_dirs:
        rows += report.load(Path(d).expanduser())
    print(report.render(rows, a.base, a.cand, a.margin, own_engines=a.own_engines, gate=not a.no_gate))
    if a.mlflow is not None:
        from . import tracking
        ids = tracking.log_run(rows, a.mlflow or tracking.DEFAULT_URI, run_label=",".join(Path(d).name for d in a.log_dirs))
        print(f"logged {len(ids)} MLflow run(s)")
    return 0


def cmd_tiers(a) -> int:
    from localcode_evals.agent import MODELS_DIR
    cfg = _tiers()
    from . import macstate
    phys = macstate.tier_of(macstate.physical_ram_gb())
    for tier, t in sorted(cfg.get("tier", {}).items(), key=lambda kv: int(kv[0])):
        if a.tier and int(tier) != a.tier:
            continue
        label = "real" if phys == int(tier) else ("emulated" if phys and int(tier) < phys else "needs a larger Mac")
        print(f"{tier} GB ({label})")
        for m in t.get("models", []):
            qs = m.get("quants", [])
            have = [q for q in qs if (MODELS_DIR / f"{q}.gguf").is_file()]
            print(f"  {m['model']:<22} context {m.get('context', 'picker'):<7} quants installed {len(have)}/{len(qs)} "
                  f"{' '.join(qs)}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="localcode_bench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("controls", help="prove every grader: oracle passes, no-op and mutants fail")
    c.add_argument("--seed"); c.add_argument("--families"); c.add_argument("--existing", action="store_true",
                                                                          help="also the hand-written tasks in evals/tasks")
    c.add_argument("--oracle-runs", type=int, default=5); c.add_argument("--jobs", type=int, default=0)
    c.add_argument("-v", "--verbose", action="store_true")

    g = sub.add_parser("generate", help="write the generated tasks for a seed")
    g.add_argument("--seed"); g.add_argument("--out"); g.add_argument("--families")

    for name in ("inference", "run"):
        s = sub.add_parser(name)
        s.add_argument("--model", required=(name == "inference"))
        s.add_argument("--seed"); s.add_argument("--log-dir"); s.add_argument("--ram-gb", type=int)
        s.add_argument("--pairs", type=int, default=None if name == "run" else 2)
        s.add_argument("--margin", type=float, default=0.05)
        s.add_argument("--mlflow", nargs="?", const="", default=None, help="log to MLflow (default: the bench store in ~/.cache/localcode-bench/mlflow)")
        if name == "inference":
            s.add_argument("--endpoint"); s.add_argument("--api-key-file")
            s.add_argument("--drafter", choices=("both", "on", "off"), default="both")
            s.add_argument("--repeats", type=int, default=3)
            s.add_argument("--sizes", default="1024,8192"); s.add_argument("--decode-tokens", type=int, default=512)
            s.add_argument("--arm", default="A"); s.add_argument("--position", type=int, default=0)
        else:
            s.add_argument("--baseline-model"); s.add_argument("--baseline-env"); s.add_argument("--candidate-env")
            s.add_argument("--split", default="regression", choices=("regression", "capability", "heldout"))
            s.add_argument("--families"); s.add_argument("--tier", type=int); s.add_argument("--epochs", type=int)

    r = sub.add_parser("report")
    r.add_argument("log_dirs", nargs="+"); r.add_argument("--base", default="A"); r.add_argument("--cand", default="B")
    r.add_argument("--margin", type=float, default=0.05); r.add_argument("--own-engines", type=int, default=0)
    r.add_argument("--no-gate", action="store_true")
    r.add_argument("--mlflow", nargs="?", const="", default=None)

    t = sub.add_parser("tiers"); t.add_argument("--tier", type=int)

    a = p.parse_args(argv)
    return {"controls": cmd_controls, "generate": cmd_generate, "inference": cmd_inference, "run": cmd_run,
            "report": cmd_report, "tiers": cmd_tiers}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
