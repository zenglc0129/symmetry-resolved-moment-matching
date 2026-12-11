"""Verify the six-site Lie certificate and the probability identities offline."""
import json
from pathlib import Path
from runpy import run_path

if not __debug__:
    raise RuntimeError("Run with assertions enabled")

here = Path(__file__).resolve().parent
projected = run_path(str(here / "lie_basis.py"))
physical = run_path(str(here / "physical_basis.py"))
constants = run_path(str(here / "exact_constants.py"))

minors = {key: [entry["rank"], entry["determinant"]]
          for key, entry in projected["minors"].items()}
physical_minors = {key: [entry["order"], entry["det"]]
                   for key, entry in physical["checked"].items()}
assert minors == physical_minors, "The two basis calculations disagree."
checks = constants["checks"]
result = {
    "lie_minors": minors,
    "symbolic_checks": len(checks),
    "nonzero_residuals": sum(x["residual"] != "0" for x in checks.values()),
    "length_by_s288": constants["lengths"],
    "area_by_s576": constants["areas"],
}
expected = json.loads((here / "expected.json").read_text(encoding="utf-8"))
assert result == expected, "Summary differs from expected.json."
print("All 35 Lie witnesses agree in both bases.")
for name, (rank, determinant) in minors.items():
    print(f"{name}: rank {rank}, determinant {determinant}")
print(f"Symbolic identities: {len(checks)} checked, {result['nonzero_residuals']} nonzero residuals.")
print("Window lengths and areas match expected.json.")
