import argparse
from contextlib import contextmanager
import fcntl

from .common import config, read_json


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def followup_gate(cfg, key):
    work = cfg["work_dir"]
    result = read_json(work / "round-one" / "report.json")
    if result["decision"][key]:
        return
    confirmation = work / "confirmation" / "report.json"
    if key == "round_two_candidate" and confirmation.is_file() and read_json(confirmation)["decision"][key]:
        return
    raise ValueError(f"The pilot reports did not activate {key}")


def main():
    parser = argparse.ArgumentParser(description="Run the fixed ALRN–LFM3 pilot")
    parser.add_argument("--config", default="pilot.toml")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare-data", "train", "evaluate", "report"):
        sub = commands.add_parser(name)
        stage = sub.add_mutually_exclusive_group()
        stage.add_argument("--round-two", action="store_true")
        if name != "train":
            stage.add_argument("--confirmation", action="store_true")
        if name == "train":
            stage.add_argument("--smoke", action="store_true")
            sub.add_argument("--variant", choices=("b3", "alrn"))
            sub.add_argument("--seed", type=int)
        if name == "evaluate":
            stage.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    cfg = config(args.config)
    with exclusive(cfg["work_dir"] / ".lock"):
        if args.round_two:
            followup_gate(cfg, "round_two_candidate")
        confirmation = getattr(args, "confirmation", False)
        if confirmation:
            followup_gate(cfg, "independent_confirmation_needed")
        if args.command == "prepare-data":
            from .data import prepare

            prepare(cfg, round_two=args.round_two, confirmation=confirmation)
        elif args.command == "train":
            from .train import smoke, train

            if args.smoke:
                if args.variant is not None or args.seed is not None:
                    parser.error("--smoke checks both variants with the first pilot seed")
                smoke(cfg)
                return
            if args.seed is not None and args.seed not in cfg["seeds"]:
                parser.error("--seed must appear in the pilot configuration")
            seeds = cfg["seeds"] if args.seed is None else [args.seed]
            variants = ("b3", "alrn") if args.variant is None else (args.variant,)
            for seed in seeds:
                for variant in variants:
                    train(cfg, variant, seed, round_two=args.round_two)
        elif args.command == "evaluate":
            from .evaluate import evaluate

            evaluate(cfg, calibration_only=args.calibrate, round_two=args.round_two, confirmation=confirmation)
        else:
            from .report import report

            report(cfg, round_two=args.round_two, confirmation=confirmation)


if __name__ == "__main__":
    main()
