import argparse
import json
import sys
from pathlib import Path

from qqtools.plugins.qchem.gaus_reader import create_g16_reader
from qqtools.utils.qtypecheck import numpy_to_native


def write_json(data, file_path):
    data = numpy_to_native(data)
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Read quantum chemistry logs and export structured JSON.")

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--g16", action="store_true", help="use Gaussian 16 log reader")

    parser.add_argument("input_file", type=str, help="input file path")
    parser.add_argument("-o", "--output", required=True, help="output file path")

    # reliance args
    parser.add_argument(
        "--opt", help="parse Gaussian 16 geometry optimization steps", default=None, action="store_true"
    )
    args = parser.parse_args(argv)

    # warning check
    if args.g16 and args.opt is None:
        print("Warning: --g16 mode requires --opt argument. Set to False by default.", file=sys.stderr)
        args.opt = False

    return args


def main(argv=None):
    args = parse_args(argv)

    input_path = Path(args.input_file)
    if not input_path.is_file():
        print(f"qread: input file not found: {args.input_file}", file=sys.stderr)
        return 1

    try:
        if args.g16:
            print(f"Mode: G16 \nInput: {args.input_file} \nOutput: {args.output}")
            g16_reader = create_g16_reader(opt=args.opt)
            result = g16_reader.read_file(args.input_file)
            write_json(result, args.output)
            return 0
        print("qread: unknown reader mode.", file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"qread: failed to read {args.input_file}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
