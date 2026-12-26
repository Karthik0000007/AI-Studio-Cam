"""The ``aisc`` command."""

import argparse
from collections.abc import Sequence

from ai_studio_cam import __version__


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="aisc", description="AI Studio Cam: local-first visual memory."
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.parse_args(argv)
    parser.print_help()
    return 0
