import argparse

from ..__main__ import exclusive
from ..common import config
from .runtime import Budget


def main():
    parser = argparse.ArgumentParser(description="Run the ALRN–LFM3 latent-step pilot")
    parser.add_argument("--config", default="latent-pilot.toml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare-data")
    commands.add_parser("scan-layers")
    train = commands.add_parser("train-phase1")
    phase1 = train.add_mutually_exclusive_group()
    phase1.add_argument("--smoke", action="store_true")
    phase1.add_argument("--distill", action="store_true")
    evaluation = commands.add_parser("evaluate-phase1")
    evaluation.add_argument("--distill", action="store_true")
    cot = commands.add_parser("eval-cot")
    cot.add_argument("--gsm-limit", type=int, default=100)
    cot.add_argument("--svamp-limit", type=int, default=100)
    cot.add_argument("--ood-per-stratum", type=int, default=12)
    cot.add_argument("--modes", nargs="*", default=None)
    cot.add_argument("--seeds", nargs="*", type=int, default=None)
    cot.add_argument("--active-loops", type=int, default=None)
    cot.add_argument("--b0-from", default=None)
    cot.add_argument("--report-name", default="report.json")
    grpo = commands.add_parser("train-grpo")
    options = grpo.add_mutually_exclusive_group()
    options.add_argument("--smoke", action="store_true")
    options.add_argument("--probe", action="store_true")
    options.add_argument("--evaluate", action="store_true")
    grpo.add_argument("--exploratory-variant", default=None)
    loop_scaling = commands.add_parser("loop-scaling")
    loop_scaling.add_argument("--loops", nargs="*", type=int, default=[0, 1, 2, 3, 4, 5, 6])
    loop_scaling.add_argument("--variants", nargs="*", default=["alrn_kvshare", "identity_kvshare"])
    loop_scaling.add_argument("--splits", nargs="*", default=["ood", "test"])
    router_eval = commands.add_parser("eval-router")
    router_eval.add_argument("--train-rows", type=int, default=2400)
    commands.add_parser("report")
    args = parser.parse_args()
    cfg = config(args.config)
    with exclusive(cfg["work_dir"] / ".lock"):
        if args.command == "prepare-data":
            from .data import prepare
            manifest = prepare(cfg)
            if manifest:
                print({name: split["count"] for name, split in manifest["splits"].items()})
        elif args.command == "scan-layers":
            from .sensitivity import scan_layers
            with Budget(cfg, "sensitivity") as budget:
                scan_layers(cfg, budget)
        elif args.command == "report":
            from .report import report
            report(cfg)
        elif args.command == "train-phase1":
            if args.distill:
                from .distill import train_distill
                with Budget(cfg, "train") as budget:
                    train_distill(cfg, budget)
            else:
                from .phase1 import train
                with Budget(cfg, "smoke" if args.smoke else "train") as budget:
                    train(cfg, budget, smoke=args.smoke)
        elif args.command == "evaluate-phase1":
            from .phase1 import evaluate
            with Budget(cfg, "evaluation") as budget:
                evaluate(cfg, budget, "distill" if args.distill else "solver")
        elif args.command == "eval-cot":
            from .cot_eval import evaluate_cot
            with Budget(cfg, "evaluation") as budget:
                evaluate_cot(
                    cfg, budget,
                    gsm_limit=args.gsm_limit,
                    svamp_limit=args.svamp_limit,
                    ood_per_stratum=args.ood_per_stratum,
                    modes=args.modes,
                    seeds=args.seeds,
                    active_loops=args.active_loops,
                    b0_from=args.b0_from,
                    report_name=args.report_name,
                )
        elif args.command == "loop-scaling":
            from .loop_scaling import evaluate_loop_scaling
            with Budget(cfg, "evaluation") as budget:
                evaluate_loop_scaling(
                    cfg, budget,
                    loops=args.loops,
                    variants=args.variants,
                    splits=args.splits,
                )
        elif args.command == "eval-router":
            from .router_eval import evaluate_calibrated_router
            with Budget(cfg, "evaluation") as budget:
                evaluate_calibrated_router(cfg, budget, train_rows_limit=args.train_rows)
        else:
            from .grpo import run
            run(cfg, smoke=args.smoke, probe=args.probe, evaluate=args.evaluate,
                exploratory_variant=args.exploratory_variant)


if __name__ == "__main__":
    main()
