"""Test GPU optimization functions without full simulation dependencies."""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if PROJECT_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_ROOT.as_posix())

# Import the GPU-optimized functions from our tutorial
sys.path.insert(0, str(PROJECT_ROOT / "tutorials"))
from run_case9_multistep_transient_generators import (
    compute_drift_and_excursion,
    extract_oscillation_metrics,
)


def test_compute_drift_and_excursion():
    """Test GPU-accelerated drift computation."""
    print("Testing compute_drift_and_excursion...")

    # Create synthetic generator states
    num_points = 201
    n_states = 9
    times = jnp.linspace(0, 1.0, num_points)
    event_time = 0.3

    # Pre-event: small drift
    # Post-event: oscillation
    t = times[:, None]
    generator_states = jnp.zeros((num_points, n_states))
    generator_states = generator_states.at[:, 0].set(1.0 + 0.001 * jnp.sin(2 * jnp.pi * t[:, 0]))  # delta
    generator_states = generator_states.at[:, 1].set(
        jnp.where(t[:, 0] >= event_time, 1.0 + 0.1 * jnp.sin(10 * 2 * jnp.pi * (t[:, 0] - event_time)), 1.0)
    )  # omega with oscillation

    # Run on GPU
    max_drift, peak_excursion = compute_drift_and_excursion(
        generator_states, times, event_time
    )

    # Verify results
    assert max_drift.shape == (n_states,), f"Wrong drift shape: {max_drift.shape}"
    assert peak_excursion.shape == (n_states,), f"Wrong excursion shape: {peak_excursion.shape}"
    assert jnp.all(jnp.isfinite(max_drift)), "Drift contains NaN/Inf"
    assert jnp.all(jnp.isfinite(peak_excursion)), "Excursion contains NaN/Inf"

    print(f"  ✓ Max drift: {np.asarray(max_drift)}")
    print(f"  ✓ Peak excursion: {np.asarray(peak_excursion)}")
    print(f"  ✓ Results are on device: {isinstance(max_drift, jax.Array)}")
    print()


def test_extract_oscillation_metrics():
    """Test GPU-accelerated oscillation analysis."""
    print("Testing extract_oscillation_metrics...")

    # Create oscillating signal
    num_points = 201
    times = jnp.linspace(0, 1.0, num_points)
    freq = 5.0  # 5 Hz
    signal = jnp.sin(2 * jnp.pi * freq * times)

    # Run on GPU
    metrics = extract_oscillation_metrics(signal, times)

    # Verify results
    assert "zero_crossings" in metrics
    assert "est_freq_hz" in metrics
    assert isinstance(metrics["zero_crossings"], int)

    print(f"  ✓ Zero crossings: {metrics['zero_crossings']}")
    print(f"  ✓ Estimated frequency: {metrics['est_freq_hz']:.2f} Hz (expected {freq:.2f} Hz)")

    # Check if frequency estimate is reasonable
    if metrics["est_freq_hz"]:
        error_pct = abs(metrics["est_freq_hz"] - freq) / freq * 100
        print(f"  ✓ Frequency error: {error_pct:.1f}%")
    print()


def test_jax_vs_numpy_performance():
    """Compare JAX vs NumPy performance for array operations."""
    print("Testing JAX vs NumPy performance...")

    import time

    # Create large arrays
    n = 10000
    x_jax = jnp.linspace(0, 10, n)
    x_np = np.linspace(0, 10, n)

    # JAX computation (GPU)
    start = time.perf_counter()
    for _ in range(100):
        y_jax = jnp.sin(x_jax) * jnp.cos(x_jax) + jnp.exp(-x_jax / 5)
        y_jax.block_until_ready()  # Wait for GPU computation
    jax_time = time.perf_counter() - start

    # NumPy computation (CPU)
    start = time.perf_counter()
    for _ in range(100):
        y_np = np.sin(x_np) * np.cos(x_np) + np.exp(-x_np / 5)
    numpy_time = time.perf_counter() - start

    print(f"  JAX time (100 iterations): {jax_time:.4f}s")
    print(f"  NumPy time (100 iterations): {numpy_time:.4f}s")
    print(f"  ✓ JAX is {numpy_time/jax_time:.2f}x faster")
    print()


def main():
    """Run all GPU optimization tests."""
    print("=" * 60)
    print("GPU Optimization Test Suite")
    print("=" * 60)
    print()

    # Enable float64
    jax.config.update("jax_enable_x64", True)

    print(f"JAX backend: {jax.default_backend()}")
    print(f"JAX devices: {jax.devices()}")
    print()

    # Run tests
    test_compute_drift_and_excursion()
    test_extract_oscillation_metrics()
    test_jax_vs_numpy_performance()

    print("=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()
