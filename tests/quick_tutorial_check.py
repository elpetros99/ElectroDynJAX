"""
Quick Tutorial Verification

Tests key tutorials with short timeout to quickly identify issues.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Key tutorials to test
KEY_TUTORIALS = [
    "verify_nn_training.py",
    "ude_assimulo_validation.py",
    "simple_plotting_tutorial.py",
    "run_power_system_simulation.py",
    "extreme_challenge_large_network.py",
    "nn_dcopf_rpnn_dispatch_learning.py",
]


def test_tutorial(tutorial_path: Path, timeout: int = 30) -> dict:
    """Test a single tutorial with short timeout."""
    try:
        start = time.time()
        result = subprocess.run(
            [sys.executable, str(tutorial_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=PROJECT_ROOT,
        )
        elapsed = time.time() - start

        if result.returncode == 0:
            return {"status": "success", "time": elapsed, "error": None}
        else:
            # Extract error
            output = result.stdout + result.stderr
            error_lines = [l for l in output.split('\n') if 'Error' in l]
            error = error_lines[-1] if error_lines else output.split('\n')[-5:]
            return {"status": "error", "time": elapsed, "error": str(error)[:200]}

    except subprocess.TimeoutExpired:
        return {"status": "timeout", "time": timeout, "error": f"Timeout after {timeout}s"}
    except Exception as e:
        return {"status": "error", "time": 0, "error": str(e)[:200]}


def main():
    print("="*70)
    print("Quick Tutorial Verification")
    print("="*70)
    print()

    results = {}

    for tutorial_name in KEY_TUTORIALS:
        tutorial_path = PROJECT_ROOT / "tutorials" / tutorial_name

        if not tutorial_path.exists():
            print(f"⚠️  SKIP: {tutorial_name} (not found)")
            continue

        print(f"Testing: {tutorial_name:45s} ", end="", flush=True)

        result = test_tutorial(tutorial_path, timeout=60)
        results[tutorial_name] = result

        if result["status"] == "success":
            print(f"✓ PASS ({result['time']:.1f}s)")
        elif result["status"] == "timeout":
            print(f"⏱ TIMEOUT ({result['time']:.1f}s)")
        else:
            print(f"✗ FAIL ({result['time']:.1f}s)")
            if result["error"]:
                print(f"    Error: {result['error'][:100]}")

    # Summary
    print()
    print("="*70)
    print("SUMMARY")
    print("="*70)

    passed = sum(1 for r in results.values() if r["status"] == "success")
    failed = sum(1 for r in results.values() if r["status"] == "error")
    timeout = sum(1 for r in results.values() if r["status"] == "timeout")

    print(f"Total: {len(results)}")
    print(f"  ✓ Passed:  {passed}")
    print(f"  ✗ Failed:  {failed}")
    print(f"  ⏱ Timeout: {timeout}")
    print("="*70)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    exit(main())
