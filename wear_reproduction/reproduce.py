"""Repeat archived fits and checks, with outputs separated from the archives."""
import subprocess
import sys
import time

from .common import OUT


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(exist_ok=True, parents=True)
    for module, args in (("rev_pinn", []), ("station_rmse", []),
                         ("identifiability", []), ("forward_checks", []),
                         ("restore_pilot", []), ("bound_checks", []),
                         ("v14_bounds", []), ("v14_compat", []),
                         ("v21_classifier_compat", []), ("classifier_transfer", []),
                         ("v23_inspection_design", []), ("v25_design_montecarlo", []),
                         ("test_classifiers", []),
                         ("synthetic_fixture", [str(OUT / "synthetic_buckets.json")]),
                         ("classifiers", [str(OUT / "synthetic_buckets.json"), str(OUT / "synthetic_classifiers.json")]),
                         ("compare", [])):
        subprocess.run([sys.executable, "-B", "-m", f"wear_reproduction.{module}", *args], check=True)
    print(f"REPRODUCTION_PASS elapsed_seconds={time.perf_counter() - started:.3f}", flush=True)


if __name__ == "__main__":
    main()
