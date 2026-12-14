"""OPTIC evaluation: plan, export, run and summarize the protocol (3 tests x 3 levels x 60 cases per suite).

  tests   match (Match), object (Object-follow; colour-follow in Suite 3), location (Spatial-follow)
  S1      benchmarks/suite1/cases.jsonl: views match/object/location, tiers A/B/C = L1/L2/L3
  S2      benchmarks/suite2/cases.jsonl: modes perfect_match/object_follow/spatial_follow, groups
          seen/unseen/reserved = L1/L2/L3
  S3      benchmarks/suite3/cases.jsonl: tiers seen_scene/new_colour = L1/L2; benchmarks/suite3/cases_l3.jsonl: L3
Every (test, level) cell holds 60 cases.

Test rounds: --round K (K = 0, 1, 2) evaluates the same cells with other random draws. Round K adds 10000 * K
(mod 2^32) to the seed fields of every case: Suite 1 perturbation_seed and policy_seed, Suite 2 policy_seed (its starts
are recorded states), Suite 3 start_seed and policy_seed. Round 0 is the case files verbatim. Suite 3 restores the plug
start of a target from the dataset's meta/scenes.jsonl, so rounds 1 and 2 read the round data directory
suite3_roundK, made once by tools/make_suite3_rounds.py. Case ids are the same in every round;
keep the results of each round in their own output directory.

Commands (run from the repository root with PYTHONPATH=src):
  plan       list the cells of a suite: cases per (test, level), case source, dataset directory, runner
  cases      write the cases of one or more cells to a JSONL file (verbatim lines of the case files in round 0)
  run        evaluate one policy on the cells: for each chunk of cases, start the policy server (--server), run the
             suite's runner against it, stop the server; resumable, cases with a result are skipped
  summarize  score results.jsonl files against the protocol and write the per-level table

`run` starts the policy server with `bash -c SERVER`, where SERVER may use {ready} (a JSON file the server must
write with its TCP "port" once it accepts connections, and optionally its observation "extras", optic.extras), {gpu},
{mode_id}, {suite}, {test} and {level}; it sets CUDA_VISIBLE_DEVICES={gpu} for the server. The runner runs with
PHYSICS_PYTHON, PYTHONPATH=src of this checkout, MUJOCO_EGL_DEVICE_ID={gpu} (unless set in the environment; Mesa
has a single EGL device, so set it to 0 there), LIBERO_SRC and LIBERO_CONFIG_PATH (and --extras {ready} when the
server declares extras); set the rendering variables (MUJOCO_GL=egl, PYOPENGL_PLATFORM=egl) in the environment.
Results go to OUT/<test>_<level>/chunk-<k>.a<attempt>/results.jsonl.

Mode token: --mode-id 0 or 1 gives every case the model's own token (single-rule models: object/match 0,
location 1); --mode-id test gives the test's token (location 1, otherwise 0) for models trained on several rules.

Scoring: the runner's `success`. Suite 1 cases listed in benchmarks/suite1/context_step_limits.json count a
success only if the first placement came by the listed step (512-frame context), for every policy.

Usage:
  python -m optic.evaluate plan --suite N [--round K] [--json FILE]
  python -m optic.evaluate cases --suite N [--round K] [--test T] [--level L] --output FILE
  python -m optic.evaluate run --suite N [--round K] --data DATA --server CMD --mode-id {0,1,test} --output OUT
      [--physics-python PY] [--libero DIR] [--gpus 0 ...] [--workers W] [--chunk 60] [--tests T ...]
      [--levels L ...] [--limit K] [--videos N] [--dry-run]
  python -m optic.evaluate summarize --suite N (--results DIR | --model NAME=DIR ...) [--output FILE.md]
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks"
TESTS = ("match", "object", "location")
LEVELS = ("L1", "L2", "L3")
TEST_LABELS = {"match": "Match", "object": "Object-follow", "location": "Spatial-follow"}
LEVEL_LABELS = {1: {"L1": "A", "L2": "B", "L3": "C"},
                2: {"L1": "Seen", "L2": "Unseen", "L3": "Reserved-60"},
                3: {"L1": "seen_scene", "L2": "new_colour", "L3": "65 mm panel"}}
S2_TEST = {"perfect_match": "match", "object_follow": "object", "spatial_follow": "location"}
S2_LEVEL = {"seen": "L1", "unseen": "L2", "reserved": "L3"}
S1_LEVEL = {"A": "L1", "B": "L2", "C": "L3"}
S3_LEVEL = {"seen_scene": "L1", "new_colour": "L2"}
RUNNERS = {1: "optic.suite1.runner", 2: "optic.suite2.runner",
           3: "optic.suite3.runner"}
CASES_PER_CELL = 60
ROUNDS = (0, 1, 2)
ROUND_OFFSET = 10000
SEED_FIELDS = {1: ("perturbation_seed", "policy_seed"), 2: ("policy_seed",), 3: ("start_seed", "policy_seed")}
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)  # noqa: E731


def _lines(path: Path) -> list[str]:
    return [line for line in path.read_text().splitlines() if line.strip()]


def shift_seeds(line: str, suite: int, round_: int) -> str:
    """A case line of test round `round_`: the seed fields moved by ROUND_OFFSET * round_ (mod 2^32), the rest as is."""
    if not round_:
        return line
    case = json.loads(line)
    for field in SEED_FIELDS[suite]:
        case[field] = (int(case[field]) + ROUND_OFFSET * round_) % 2 ** 32
    return json.dumps(case, sort_keys=list(case) == sorted(case))


def round_data(data: str, round_: int) -> str:
    """Suite 3 reads the plug start of round K > 0 from its round data directory."""
    return f"{data}_round{round_}" if round_ and data == "suite3" else data


def cells(suite: int, round_: int = 0) -> dict[tuple[str, str], dict]:
    """{(test, level): {"lines": [...], "source": file, "data": dataset directory}}."""
    if round_ not in ROUNDS:
        raise ValueError(f"Unknown test round {round_}")
    out: dict[tuple[str, str], dict] = {}

    def add(test, level, line, source, data):
        cell = out.setdefault((test, level), {"lines": [], "source": set(), "data": round_data(data, round_)})
        cell["lines"].append(shift_seeds(line, suite, round_))
        cell["source"].add(str(source.relative_to(ROOT)))

    if suite == 1:
        source = BENCH / "suite1/cases.jsonl"
        for line in _lines(source):
            case = json.loads(line)
            if case["view"] in TESTS:
                add(case["view"], S1_LEVEL[case["tier"]], line, source, "suite1")
    elif suite == 2:
        source = BENCH / "suite2/cases.jsonl"
        for line in _lines(source):
            case = json.loads(line)
            add(S2_TEST[case["mode"]], S2_LEVEL[case["group"]], line, source, "suite2")
    elif suite == 3:
        source = BENCH / "suite3/cases.jsonl"
        for line in _lines(source):
            case = json.loads(line)
            if case["tier"] in S3_LEVEL:
                add(case["view"], S3_LEVEL[case["tier"]], line, source, "suite3")
        source = BENCH / "suite3/cases_l3.jsonl"
        for line in _lines(source):
            add(json.loads(line)["view"], "L3", line, source, "suite3")
    else:
        raise ValueError(f"Unknown suite {suite}")
    if sorted(out) != sorted(itertools.product(TESTS, LEVELS)):
        raise ValueError(f"Suite {suite}: cells {sorted(out)}")
    for key, cell in out.items():
        ids = [json.loads(line)["evaluation_job_id"] for line in cell["lines"]]
        if len(ids) != CASES_PER_CELL or len(set(ids)) != CASES_PER_CELL:
            raise ValueError(f"Suite {suite} {key}: {len(ids)} cases, {len(set(ids))} distinct")
        cell["source"] = sorted(cell["source"])
    return out


def case_index(suite: int) -> dict[str, tuple[str, str, dict]]:
    return {(c := json.loads(line))["evaluation_job_id"]: (test, level, c)
            for (test, level), cell in cells(suite).items() for line in cell["lines"]}


def step_limits(suite: int) -> dict[str, int]:
    if suite != 1:
        return {}
    data = json.loads((BENCH / "suite1/context_step_limits.json").read_text())
    return {case_id: row["step_limit"] for case_id, row in data["cases"].items()}


def scored_success(row: dict, limit: int | None) -> bool:
    """The runner's success; with a context step limit, a first placement after it counts as not having happened."""
    if not row.get("success"):
        return False
    first = row.get("first_placed_step")
    return limit is None or first is None or first <= limit


def fill(template: str, fields: dict) -> str:
    """Substitute {name} placeholders; other braces in the command stay as they are."""
    for key, value in fields.items():
        template = template.replace("{" + key + "}", str(value))
    return template


def mode_for(test: str, mode_id: str) -> int:
    return int(test == "location") if mode_id == "test" else int(mode_id)


# ---------------------------------------------------------------- plan / cases

def plan(a) -> None:
    table = cells(a.suite, a.round)
    rows = []
    for (test, level), cell in sorted(table.items(), key=lambda kv: (TESTS.index(kv[0][0]), kv[0][1])):
        ids = sorted(json.loads(line)["evaluation_job_id"] for line in cell["lines"])
        rows.append({"suite": a.suite, "round": a.round, "test": test, "test_label": TEST_LABELS[test], "level": level,
                     "level_label": LEVEL_LABELS[a.suite][level], "cases": len(ids), "source": cell["source"],
                     "data": cell["data"], "runner": RUNNERS[a.suite],
                     "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()})
    print(f"Suite {a.suite}, round {a.round}: {sum(r['cases'] for r in rows)} cases, runner {RUNNERS[a.suite]}")
    print(f"{'test':<15} {'level':<18} {'cases':>5}  data directory        case source")
    for r in rows:
        print(f"{r['test_label']:<15} {r['level'] + ' ' + r['level_label']:<18} {r['cases']:>5}  "
              f"{r['data']:<21} {', '.join(r['source'])}")
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1) + "\n")


def export_cases(a) -> None:
    table = cells(a.suite, a.round)
    keys = [(t, l) for t in TESTS for l in LEVELS if t in (a.test or TESTS) and l in (a.level or LEVELS)]
    lines = [line for key in keys for line in table[key]["lines"]]
    a.output.write_text("\n".join(lines) + "\n")
    print(json.dumps({"output": str(a.output), "round": a.round, "cells": [f"{t}/{l}" for t, l in keys],
                      "cases": len(lines)}))


# ---------------------------------------------------------------- run

def done_ids(cell_dir: Path) -> set[str]:
    ids = set()
    for results in cell_dir.glob("*/results.jsonl"):
        for line in results.read_text().splitlines():
            if line.strip():
                ids.add(json.loads(line)["evaluation_job_id"])
    return ids


def make_chunks(a) -> list[dict]:
    chunks = []
    table = cells(a.suite, a.round)
    for test, level in itertools.product(TESTS, LEVELS):
        cell = table[test, level]
        if test not in a.tests or level not in a.levels:
            continue
        lines = cell["lines"][:a.limit]
        for k in range(0, len(lines), a.chunk):
            chunks.append({"test": test, "level": level, "index": k // a.chunk, "lines": lines[k:k + a.chunk],
                           "data": cell["data"], "dir": a.output / f"{test}_{level}"})
    return chunks


def wait_ready(ready: Path, server: subprocess.Popen, timeout: float, log_file: Path) -> tuple[int, bool]:
    """The server's port and whether it declares observation extras, once it has written its ready file."""
    deadline = time.monotonic() + timeout
    while True:
        if ready.exists():
            try:
                content = json.loads(ready.read_text())
                return int(content["port"]), "extras" in content
            except (ValueError, KeyError):
                pass  # still being written
        if server.poll() is not None:
            raise RuntimeError(f"policy server exited with {server.returncode}; see {log_file}")
        if time.monotonic() > deadline:
            raise RuntimeError(f"policy server not ready after {timeout:.0f} s; see {log_file}")
        time.sleep(2)


def stop(process: subprocess.Popen, grace: float) -> None:
    """Give the server `grace` seconds to exit by itself, then stop its whole process group."""
    import signal
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        for sig, wait in ((signal.SIGTERM, 60), (signal.SIGKILL, 10)):
            try:
                os.killpg(process.pid, sig)
                process.wait(timeout=wait)
                return
            except (ProcessLookupError, subprocess.TimeoutExpired):
                continue


def run_chunk(chunk: dict, gpu: int, a) -> str:
    cell_dir = chunk["dir"]
    cell_dir.mkdir(parents=True, exist_ok=True)
    ids = [json.loads(line)["evaluation_job_id"] for line in chunk["lines"]]
    todo = [line for line, case_id in zip(chunk["lines"], ids) if case_id not in done_ids(cell_dir)]
    if not todo:
        return "kept"
    stem = f"chunk-{chunk['index']:02d}"
    attempt = 1 + sum(1 for _ in cell_dir.glob(f"{stem}.a*.cases.jsonl"))
    name = f"{stem}.a{attempt}"
    cases = cell_dir / f"{name}.cases.jsonl"
    cases.write_text("\n".join(todo) + "\n")
    ready, server_log, runner_log = (cell_dir / f"{name}.{s}" for s in ("ready.json", "server.log", "runner.log"))
    mode = mode_for(chunk["test"], a.mode_id)
    fields = {"ready": ready, "gpu": gpu, "mode_id": mode, "suite": a.suite, "test": chunk["test"],
              "level": chunk["level"]}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    with server_log.open("x") as stream:
        server = subprocess.Popen(["bash", "-c", fill(a.server, fields)], env=env, stdout=stream,
                                  stderr=subprocess.STDOUT, start_new_session=True)
    try:
        port, extras = wait_ready(ready, server, a.ready_timeout, server_log)
        data = (a.data / chunk["data"]).resolve()
        runner = [str(a.physics_python), "-m", RUNNERS[a.suite], "--data", str(data), "--cases", str(cases),
                  "--port", str(port), "--mode-id", str(mode), "--output", str(cell_dir / name),
                  "--videos", str(a.videos)] + (["--extras", str(ready)] if extras else [])
        runner_env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(ROOT / "src"),
                                                                                 os.environ.get("PYTHONPATH")])),
                          CUDA_VISIBLE_DEVICES="",
                          MUJOCO_EGL_DEVICE_ID=os.environ.get("MUJOCO_EGL_DEVICE_ID", str(gpu)),
                          LIBERO_CONFIG_PATH=os.environ.get("LIBERO_CONFIG_PATH", str(a.output / ".libero-config")))
        if a.libero:
            runner_env["LIBERO_SRC"] = str(a.libero.resolve())
        Path(runner_env["LIBERO_CONFIG_PATH"]).mkdir(parents=True, exist_ok=True)
        with runner_log.open("x") as stream:
            subprocess.run(runner, cwd=ROOT, env=runner_env, stdout=stream, stderr=subprocess.STDOUT, check=True,
                           timeout=a.case_timeout * len(todo))
    finally:
        stop(server, a.server_grace)
    missing = set(ids) - done_ids(cell_dir)
    if missing:
        raise RuntimeError(f"{len(missing)} cases without a result; see {runner_log}")
    return "ran"


def run(a) -> None:
    a.tests, a.levels = a.tests or list(TESTS), a.levels or list(LEVELS)
    chunks = make_chunks(a)
    pending = [c for c in chunks if set(json.loads(l)["evaluation_job_id"] for l in c["lines"])
               - done_ids(c["dir"])]
    log(f"suite {a.suite} round {a.round}: {len(chunks)} chunks ({sum(len(c['lines']) for c in chunks)} cases), "
        f"{len(pending)} with cases to run; mode {a.mode_id}; gpus {a.gpus}; workers {a.workers}")
    for c in chunks:
        todo = len(set(json.loads(l)["evaluation_job_id"] for l in c["lines"]) - done_ids(c["dir"]))
        log(f"  {c['test']:<9} {c['level']} chunk {c['index']:02d}: {len(c['lines'])} cases, {todo} to run, "
            f"mode {mode_for(c['test'], a.mode_id)}, data {c['data']}")
    if a.dry_run:
        return
    for name in ("physics_python", "data"):
        if getattr(a, name) is None:
            raise SystemExit(f"--{name.replace('_', '-')} is required to run")
    for data in sorted({c["data"] for c in chunks}):
        if not (a.data / data).is_dir():
            hint = (f"; make it with tools/make_suite3_rounds.py --data {a.data} --round {a.round}"
                    if a.round and data.startswith("suite3_round") else "")
            raise SystemExit(f"{a.data / data} does not exist{hint}")
    gpus, lock, count, failed = itertools.cycle(a.gpus), threading.Lock(), itertools.count(1), []

    def one(item):
        i, chunk = item
        with lock:
            gpu = next(gpus)
        if i < a.workers:
            time.sleep(a.stagger * i)  # servers load their weights: ramp up
        label = f"{chunk['test']}_{chunk['level']} chunk {chunk['index']:02d}"
        for attempt in range(1, a.attempts + 1):
            t0 = time.monotonic()
            try:
                how = run_chunk(chunk, gpu, a)
                log(f"{how} {next(count)}/{len(pending)} {label} gpu {gpu} {time.monotonic() - t0:.0f}s")
                return
            except Exception as error:  # an engineering error, not an outcome: try again
                log(f"FAILED {label} attempt {attempt}: {error!r:.300}")
        failed.append(label)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(one, enumerate(pending)))
    log(f"finished; {len(failed)} chunks failed {failed[:10]}")
    raise SystemExit(1 if failed else 0)


# ---------------------------------------------------------------- summarize

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return 0.0, 0.0
    centre, half = (k + z * z / 2) / (n + z * z), z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return centre - half, centre + half


def collect(suite: int, root: Path) -> dict:
    index, limits = case_index(suite), step_limits(suite)
    rows, duplicates, outside = {}, 0, 0
    for results in sorted(root.rglob("results.jsonl")):
        for line in results.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            case_id = row["evaluation_job_id"]
            if case_id not in index:
                outside += 1
            elif case_id in rows:
                duplicates += 1
            else:
                rows[case_id] = row
    table = {}
    for test, level in itertools.product(TESTS, LEVELS):
        selected = [(case_id, row) for case_id, row in rows.items() if index[case_id][:2] == (test, level)]
        success = sum(scored_success(row, limits.get(case_id)) for case_id, row in selected)
        table[f"{test}/{level}"] = {
            "success": success, "n": len(selected), "of": CASES_PER_CELL,
            "runner_success": sum(bool(row["success"]) for _, row in selected),
            "mode_ids": sorted({row.get("mode_id") for _, row in selected}, key=str),
            "checkpoints": sorted({str(row.get("policy", {}).get("checkpoint_sha256", "-"))[:16] for _, row in selected})}
    return {"cells": table, "duplicates": duplicates, "outside_protocol": outside}


def fmt(cell: dict) -> str:
    k, n = cell["success"], cell["n"]
    if not n:
        return "-"
    return f"{k}/{n}" + ("" if n == cell["of"] else " (incomplete)")


def summarize(a) -> None:
    models = dict(item.split("=", 1) for item in a.model) if a.model else {}
    if a.results:
        models[a.results.name] = str(a.results)
    if not models:
        raise SystemExit("Give --results DIR or --model NAME=DIR")
    labels = LEVEL_LABELS[a.suite]
    md = [f"# OPTIC Suite {a.suite}", "",
          f"Successes out of {CASES_PER_CELL} per cell; levels L1 {labels['L1']}, L2 {labels['L2']}, L3 {labels['L3']}.",
          ""]
    out = {"suite": a.suite, "levels": labels, "models": {}}
    for name, root in models.items():
        result = collect(a.suite, Path(root))
        out["models"][name] = result
        md += [f"## {name}", "", "| Test | L1 | L2 | L3 | Total |", "|---|---|---|---|---|"]
        for test in TESTS:
            row = [result["cells"][f"{test}/{level}"] for level in LEVELS]
            k, n = sum(c["success"] for c in row), sum(c["n"] for c in row)
            total = "-" if not n else f"{k}/{n}"
            md.append(f"| {TEST_LABELS[test]} | " + " | ".join(fmt(c) for c in row) + f" | {total} |")
        notes = []
        if result["duplicates"]:
            notes.append(f"{result['duplicates']} duplicate rows ignored (first kept)")
        if result["outside_protocol"]:
            notes.append(f"{result['outside_protocol']} rows of cases outside the protocol ignored")
        mode_ids = {k: v["mode_ids"] for k, v in result["cells"].items() if v["n"]}
        notes.append("mode ids per cell: " + ", ".join(f"{k} {v}" for k, v in mode_ids.items()))
        md += ["", *[f"- {note}" for note in notes], ""]
        if a.suite == 1:
            md += ["- Suite 1 cases of `context_step_limits.json` are scored with their step limit.", ""]
    text = "\n".join(md)
    print(text)
    if a.output:
        a.output.write_text(text + "\n")
        a.output.with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("plan", help="list the cells of a suite")
    s.add_argument("--suite", type=int, choices=(1, 2, 3), required=True)
    s.add_argument("--round", type=int, choices=ROUNDS, default=0, help="test round (other seeds)")
    s.add_argument("--json", type=Path)
    s = sub.add_parser("cases", help="write the cases of cells to a file")
    s.add_argument("--suite", type=int, choices=(1, 2, 3), required=True)
    s.add_argument("--round", type=int, choices=ROUNDS, default=0, help="test round (other seeds)")
    s.add_argument("--test", choices=TESTS, action="append")
    s.add_argument("--level", choices=LEVELS, action="append")
    s.add_argument("--output", type=Path, required=True)
    s = sub.add_parser("run", help="evaluate one policy server on the protocol")
    s.add_argument("--suite", type=int, choices=(1, 2, 3), required=True)
    s.add_argument("--round", type=int, choices=ROUNDS, default=0, help="test round (other seeds)")
    s.add_argument("--server", required=True, help="policy server command; must write {ready} with its port")
    s.add_argument("--mode-id", choices=("0", "1", "test"), required=True)
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--data", type=Path, help="data root holding suite1/, suite2/, suite3/ (the Hugging Face dataset)")
    s.add_argument("--physics-python", type=Path, default=os.environ.get("PHYSICS_PYTHON"))
    s.add_argument("--libero", type=Path, default=os.environ.get("LIBERO_SRC"), help="LIBERO source tree")
    s.add_argument("--gpus", type=int, nargs="+", default=[0])
    s.add_argument("--workers", type=int, default=1, help="chunks run at the same time")
    s.add_argument("--chunk", type=int, default=CASES_PER_CELL, help="cases per server/runner process")
    s.add_argument("--tests", nargs="+", choices=TESTS)
    s.add_argument("--levels", nargs="+", choices=LEVELS)
    s.add_argument("--limit", type=int, help="first K cases of each cell (engineering checks)")
    s.add_argument("--videos", type=int, default=0, help="videos of the first N cases of each chunk")
    s.add_argument("--attempts", type=int, default=2)
    s.add_argument("--ready-timeout", type=float, default=3600,
                   help="seconds a server may take to load its model and write {ready}")
    s.add_argument("--case-timeout", type=float, default=1800, help="seconds per case before a runner is stopped")
    s.add_argument("--stagger", type=float, default=10, help="seconds between the first server starts")
    s.add_argument("--server-grace", type=float, default=30,
                   help="seconds a server may take to exit after its runner finished before it is stopped")
    s.add_argument("--dry-run", action="store_true", help="list the chunks and the cases to run, start nothing")
    s = sub.add_parser("summarize", help="score results against the protocol")
    s.add_argument("--suite", type=int, choices=(1, 2, 3), required=True)
    s.add_argument("--results", type=Path, help="one model: a directory searched for results.jsonl")
    s.add_argument("--model", action="append", default=[], metavar="NAME=DIR")
    s.add_argument("--output", type=Path, help="FILE.md; FILE.json gets the cells")
    a = p.parse_args()
    {"plan": plan, "cases": export_cases, "run": run, "summarize": summarize}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
