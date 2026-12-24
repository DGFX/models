"""The command that copies the scenes of one source to the volume."""

import argparse
from importlib import import_module

SOURCES = (
    "blendedmvs",
    "megalith",
    "ppisp",
    "splatpipe",
    "tartanair",
    "uco3d",
    "wanderland",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("--first", type=int, help="copy only this many scenes")
    arguments = parser.parse_args()
    import_module(f"data.{arguments.source}").main(arguments.first)
