"""Prepare baseline estimates in an isolated directory using prior frozen workers."""

import json

import prize_followup as follow
from prize_plateplus_data import ROOT


def main():
    dev = [ROOT.with_name(k) for k in ("atlas01", "atlas02")]

    def families(d):
        return {r["scroll"][:9] for r in json.loads((d / "sites.json").read_text())}

    if any(families(d) & families(ROOT) for d in dev):
        raise ValueError("development overlap")
    follow.ROOT = ROOT
    follow.D = ROOT / "job"
    follow.solve()


if __name__ == "__main__":
    main()
