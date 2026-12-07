"""
qcgen - CLI entry point for qConfigGen interactive configuration generator
"""

import sys
from pathlib import Path

from qqtools.plugins.qConfigGen.main import main as _run_main


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:] if Path(sys.argv[0]).name == "qcgen" else []
    return _run_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
