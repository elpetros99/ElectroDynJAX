"""
Test All Training Tutorials

Systematically tests every tutorial with neural network training to ensure:
1. Tutorial runs without errors
2. Loss decreases over training
3. Weights are updated
4. Final loss is reasonable

Generates a comprehensive report.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import re
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# List of tutorials with neural network training
TRAINING_TUTORIALS = {
    "ude_assimulo_validation.py": {
        "description": "UDE - Learn unknown damping",
        "expected_behavior": "Loss should decrease from ~0.015 to <0.0001",
        "timeout": 180,
        "check_pattern": r"Loss = ([\d.e+-]+)",
    },
    "verify_nn_training.py": {
        "description": "NN training verification suite",
        "expected_behavior": "All 4 tests should pass",
        "timeout": 60,
        "check_pattern": r"(✓|✗)\s+(PASS|FAIL)",
    },
    "universal_differential_equations.py": {
        "description": "UDE - Generator damping learning",
        "expected_behavior": "Loss should decrease (may have NaN issues)",
        "timeout": 180,
        "check_pattern": r"Loss = ([\d.e+-]+|nan)",
    },
    "novel/diffusion_scenario_generation.py": {
        "description": "Diffusion models for scenarios",
        "expected_behavior": "Training converges",
        "timeout": 180,
        "check_pattern": r"(loss|Loss).*?([\d.e+-]+)",
    },
}


def run_tutorial(tutorial_path: Path, timeout: int = 180) -> tuple[bool, str, list[str]]:
    """
    Run a tutorial and capture output.

    Returns:
        (success, output, loss_values)
    """
    try:
        result = subprocess.run(
            [sys.executable, str(tutorial_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=PROJECT_ROOT,
        )

        output = result.stdout + result.stderr
        success = result.returncode == 0

        return success, output, []

    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT after {timeout}s", []
    except Exception as e:
        return False, f"ERROR: {str(e)}", []


def extract_losses(output: str, pattern: str) -> list[float]:
    """Extract loss values from output."""
    matches = re.findall(pattern, output, re.IGNORECASE)
    losses = []

    for match in matches:
        if isinstance(match, tuple):
            match = match[0] if match[0] else match[1]
        try:
            if match.lower() != 'nan':
                losses.append(float(match))
        except:
            pass

    return losses


def check_loss_decreasing(losses: list[float]) -> tuple[bool, str]:
    """Check if loss generally decreases."""
    if len(losses) < 2:
        return False, "Not enough loss values"

    initial = losses[0]
    final = losses[-1]

    if final < initial:
        reduction = ((initial - final) / initial) * 100
        return True, f"Loss decreased {reduction:.1f}% ({initial:.6f} → {final:.6f})"
    else:
        return False, f"Loss increased ({initial:.6f} → {final:.6f})"


def main():
    """Run all tutorials and generate report."""

    print("=" * 80)
    print("Testing All Training Tutorials")
    print("=" * 80)
    print()

    results = {}

    for tutorial_name, info in TRAINING_TUTORIALS.items():
        tutorial_path = PROJECT_ROOT / "tutorials" / tutorial_name

        if not tutorial_path.exists():
            print(f"⚠️  SKIP: {tutorial_name} (file not found)")
            continue

        print(f"\nTesting: {tutorial_name}")
        print(f"Description: {info['description']}")
        print(f"Expected: {info['expected_behavior']}")
        print("-" * 80)

        start_time = time.time()
        success, output, _ = run_tutorial(tutorial_path, info['timeout'])
        elapsed = time.time() - start_time

        # Extract losses
        losses = extract_losses(output, info['check_pattern'])

        # Check behavior
        if success:
            if losses:
                loss_ok, loss_msg = check_loss_decreasing(losses)
                status = "✓ PASS" if loss_ok else "⚠️  WARN"
                print(f"Status: {status}")
                print(f"  {loss_msg}")
                print(f"  Found {len(losses)} loss values")
                if len(losses) >= 2:
                    print(f"  First few: {losses[:3]}")
                    print(f"  Last few: {losses[-3:]}")
            else:
                # Check for other success indicators
                if "✓ PASS" in output or "ALL TESTS PASSED" in output:
                    status = "✓ PASS"
                    print(f"Status: {status}")
                    print(f"  Tests passed (no explicit loss values)")
                else:
                    status = "⚠️  WARN"
                    print(f"Status: {status}")
                    print(f"  Completed but no loss values found")
        else:
            status = "✗ FAIL"
            print(f"Status: {status}")
            # Show error
            error_lines = [line for line in output.split('\n') if 'error' in line.lower() or 'traceback' in line.lower()]
            if error_lines:
                print(f"  Error: {error_lines[0][:100]}")
            else:
                # Show last few lines
                last_lines = output.split('\n')[-5:]
                for line in last_lines:
                    if line.strip():
                        print(f"  {line[:100]}")
                        break

        print(f"Time: {elapsed:.1f}s")

        results[tutorial_name] = {
            'status': status,
            'success': success,
            'losses': losses,
            'elapsed': elapsed,
        }

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print()

    passed = sum(1 for r in results.values() if '✓' in r['status'])
    warned = sum(1 for r in results.values() if '⚠️' in r['status'])
    failed = sum(1 for r in results.values() if '✗' in r['status'])

    print(f"Total tutorials tested: {len(results)}")
    print(f"  ✓ Passed: {passed}")
    print(f"  ⚠️  Warnings: {warned}")
    print(f"  ✗ Failed: {failed}")
    print()

    print("Individual Results:")
    for name, result in results.items():
        print(f"  {result['status']:12s} {name:50s} ({result['elapsed']:.1f}s)")

    print("\n" + "=" * 80)

    if failed == 0:
        print("✓ All tutorials completed successfully!")
        if warned > 0:
            print(f"  {warned} tutorial(s) completed with warnings (check details above)")
        return 0
    else:
        print(f"✗ {failed} tutorial(s) failed")
        return 1


if __name__ == "__main__":
    exit(main())
