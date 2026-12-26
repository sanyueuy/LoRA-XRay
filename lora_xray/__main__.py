"""Command line interface. The benchmark needs only the standard library."""

import argparse
import json
from math import isfinite
from pathlib import Path

from .benchmark import report


def main():
    parser = argparse.ArgumentParser(prog="lora-xray")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("benchmark", help="Recompute statistics for 36 archived measurements")
    probe = sub.add_parser("probe", help="Compare a local FLUX.1-dev pipeline with one adapter")
    probe.add_argument("--model", type=Path, required=True, help="Local Diffusers directory")
    probe.add_argument("--lora", type=Path, required=True, help="Local .safetensors adapter")
    probe.add_argument("--seed", type=int, default=60101)
    probe.add_argument("--strength", type=float, default=1.0)
    probe.add_argument("--prompt", help="Use a single prompt instead of the four reference prompts")
    probe.add_argument("--trigger", default="", help="Prefix text on both sides by default")
    probe.add_argument("--combined", action="store_true", help="Prefix only the adapter branch")
    probe.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if args.command == "benchmark":
        result = report()
    else:
        if args.combined and not args.trigger.strip():
            parser.error("--combined requires --trigger")
        if not isfinite(args.strength) or not 0 <= args.seed < 2**63:
            parser.error("Use finite strength and a non-negative signed 64-bit seed")
        try:
            from .flux import run

            result = run(args)
        except ImportError as exc:
            parser.error(f"Install the flux extra with pip install '.[flux]' ({exc})")
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
