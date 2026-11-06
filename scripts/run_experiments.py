import argparse
import configparser
import os
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "experiments.ini"
SCRIPTS = ROOT / "scripts"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run named jobs from the paper experiment manifest."
    )
    parser.add_argument("jobs", nargs="*")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_jobs(config_path):
    parser = configparser.ConfigParser(interpolation=None)
    loaded = parser.read(config_path, encoding="utf-8")
    if not loaded:
        raise FileNotFoundError(f"Configuration not found: {config_path}")
    jobs = {}
    for section in parser.sections():
        if not section.startswith("job:"):
            continue
        name = section.removeprefix("job:")
        jobs[name] = {
            "description": parser.get(section, "description", fallback=""),
            "entrypoint": parser.get(section, "entrypoint"),
            "args": shlex.split(parser.get(section, "args", fallback="")),
        }
    if not jobs:
        raise ValueError("The configuration does not define any jobs")
    return jobs


def command_for(job):
    entrypoint = (SCRIPTS / job["entrypoint"]).resolve()
    if not entrypoint.is_relative_to(SCRIPTS.resolve()) or not entrypoint.is_file():
        raise ValueError(f"Invalid entrypoint {job['entrypoint']}")
    return [sys.executable, "-B", str(entrypoint), *map(str, job.get("args", []))]


def main():
    args = parse_args()
    jobs = load_jobs(args.config)
    if args.list:
        for name, job in jobs.items():
            print(f"{name:24s} {job.get('description', '')}")
        return
    if not args.jobs:
        raise SystemExit("Specify at least one job or use --list")

    unknown = [name for name in args.jobs if name not in jobs]
    if unknown:
        raise SystemExit(f"Unknown jobs: {', '.join(unknown)}")

    for name in args.jobs:
        command = command_for(jobs[name])
        print(f"[job] {name}", flush=True)
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            env = os.environ.copy()
            env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
