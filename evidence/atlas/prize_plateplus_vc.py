"""Optional post-score InpaintSurface baseline on the frozen five-family masks."""

import argparse
from pathlib import Path

import prize_vc

STREAM = "611ced859621801c16029cd569e7483891f084334d8bbebb3f6bee880455f0c3"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    args = cli.parse_args()
    prize_vc.ROOT = prize_vc.ROOT.with_name("plateplus01")
    prize_vc.STREAM = STREAM
    prize_vc.predict(args.binary)


if __name__ == "__main__":
    main()
