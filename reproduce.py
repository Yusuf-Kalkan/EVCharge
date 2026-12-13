"""Run the entire delivery pipeline against the archived inputs."""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT/"results"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-paper", action="store_true", help="Skip the LaTeX build")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--corridor-only", action="store_true", help="Regenerate extension tables and verify frozen inputs")
    parser.add_argument("--full-corridor", action="store_true", help="Also rerun the corridor portfolio search and simulations")
    parser.add_argument("--resolve-corridor-milp", action="store_true", help="Run fresh HiGHS branch-and-bound before OR replay")
    parser.add_argument("--corridor-milp-seconds", type=float, default=180, help="Time limit per new budget/pool solve")
    parser.add_argument("--corridor-bound-seconds", type=float, default=0, help="Optional additional score-cutoff solve")
    mode.add_argument("--investment-only", action="store_true", help="Run just the joint siting and investment screen")
    args = parser.parse_args()
    if args.investment_only and (args.full_corridor or args.resolve_corridor_milp):
        parser.error("--full-corridor requires the corridor stage")
    corridor_checks = ROOT/"corridor/SHA256SUMS.txt"
    if not corridor_checks.is_file():
        parser.exit(
            2,
            "The Antalya case study requires the separate frozen study archive. "
            "Use python examples/synthetic_study.py for the public example.\n",
        )
    for line in corridor_checks.read_text(encoding="utf-8").splitlines():
        checksum, relative = line.split(maxsplit=1)
        if hashlib.sha256((corridor_checks.parent/relative).read_bytes()).hexdigest()!=checksum:
            raise ValueError(f"Archived corridor file differs: {relative}")
    for line in (ROOT/"data/SHA256SUMS").read_text(encoding="utf-8").splitlines():
        checksum, relative = line.split(maxsplit=1)
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Input checksum differs: {relative}")
    env = dict(os.environ)
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    commands = [
        ["-m","unittest","discover"], ["run.py"], ["extended.py"],
        ["depth.py","--out","results/depth"], ["depth.py","--out","results/depth","--benchmark"],
        ["eligibility.py"], ["-m","evcover.highs"], ["-m","evcover.tradeoff"],
        ["extended_figures.py"], ["depth_figures.py"], ["-m","evcover.figures"],
        ["-m","evcover.paper_data"],
    ]
    (RESULTS/"extended").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT/"data/osrm_audit_2026-12-06.csv", RESULTS/"extended/road_audit.csv")
    if args.corridor_only:
        commands = []
    if args.full_corridor:
        commands += [["corridor/demand/build_demand.py"], ["corridor/capacity/evaluate.py"],
                     ["corridor/joint/run.py"], ["corridor/joint/finish.py"]]
    if not args.investment_only:
        commands += [["corridor/joint/verify.py"], ["external/replay.py"],
                     ["corridor/joint/neighborhood_audit.py"], ["corridor_tables.py"]]
    else:
        commands = []
    if not args.corridor_only or args.investment_only:
        commands += [["investment/investment_screen.py"], ["investment/verify.py"],
                     ["investment/portfolio.py"], ["investment/portfolio_risk.py"],
                     ["investment/benchmark_energy.py"], ["investment/verify_portfolio.py"],
                     ["investment/utilization.py"], ["investment/policy_risk.py"],
                     ["source_replay/kaynak_duyarliligi.py", "--project", ".", "--replay-archived"],
                     ["enrichment/replay.py"]]
    commands += [["enrichment/decision_audit.py"], ["investment_tables.py"], ["graphical_abstract.py"]]
    if args.resolve_corridor_milp:
        commands.append(["corridor/joint/exact_milp.py", "--seconds", str(args.corridor_milp_seconds),
                         "--refine-seconds", str(args.corridor_bound_seconds)])
    if not args.investment_only:
        commands += [["corridor/joint/exact_milp.py", "--verify"], ["corridor/joint/milp_replay.py"]]
    if not args.corridor_only:
        commands.append(["investment/decision_ramp.py"])
    commands += [["cross_pillar.py"], ["corridor/joint/co_location_audit.py"], ["or_tables.py"]]
    if not args.skip_paper:
        commands.append(["paper_tables.py"])
    for command in commands:
        subprocess.run([sys.executable,*command], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
