"""Regenerate both certificates and check the supplied numerical record."""

import argparse
import json
from pathlib import Path

import eight_sites
import memory


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled. Run without -O or PYTHONOPTIMIZE.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json",action="store_true",help="print regenerated results to standard output")
    args = parser.parse_args()
    # Neither computation consults the supplied results.
    result = {"S8": eight_sites.verify(), "S9": memory.verify()}
    encoded = json.dumps(result,indent=2,ensure_ascii=True)
    if args.json:
        print(encoded)
        return
    reference = json.loads(Path(__file__).with_name("results.json").read_text(encoding="utf-8-sig"))
    if json.loads(encoded) != reference:
        raise RuntimeError("Regenerated results differ from the supplied data.")
    print("S8 passed. Two exact interpolation grids and 54 block polynomials agree.")
    print("The three field witnesses give the same numerator 820.")
    print("S9 passed. 47 exact second moments, 12 full distributions and five component graphs agree.")
    print("The second term has coefficient 11/27.")


if __name__ == "__main__":
    main()
