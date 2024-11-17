import math
from typing import Callable, Tuple

import pytest
import numpy as np

from function_tabulator import FunctionTabulator


Func = Callable[[np.ndarray], np.ndarray]


def poly_func(x: np.ndarray) -> np.ndarray:
    """Cubic polynomial with varying curvature."""
    return 0.5 * x**3 - 2.0 * x**2 + x + 1.0


def trig_func(x: np.ndarray) -> np.ndarray:
    """Smooth oscillatory function."""
    return np.sin(3.0 * x) + 0.3 * np.cos(5.0 * x)


def exp_func(x: np.ndarray) -> np.ndarray:
    """Exponential function with steep growth."""
    return np.exp(0.5 * x)


FUNCTIONS: Tuple[Tuple[str, Func, Tuple[float, float]], ...] = (
    ('poly', poly_func, (0.0, 1.0)),
    ('trig', trig_func, (0.0, 2.0)),
    ('exp', exp_func, (-1.0, 2.0)),
)


# Configurations to exercise the different breakpoint / intercept / minimisation methods.
VALID_CONFIGS: Tuple[Tuple[str, str, str], ...] = (
    ('regular', 'direct', 'sse'),
    ('analytical', 'direct', 'sse'),
    ('minimise', 'direct', 'sse'),
    ('minimise', 'direct', 'custom'),
    ('minimise', 'direct', 'guess'),
    ('regular', 'minimise', 'sse'),
    ('analytical', 'minimise', 'sse'),
    ('minimise', 'minimise', 'sse'),
)


def fit_and_evaluate(
    func: Func,
    domain: Tuple[float, float],
    breakpoint_method: str,
    intercept_method: str,
    minimisation_method: str,
    n_segments: int = 8,
) -> Tuple[float, float, float, FunctionTabulator, np.ndarray, np.ndarray, np.ndarray]:
    """Fit a function and compute error metrics on a dense evaluation grid."""
    tab = FunctionTabulator(
        function=func,
        domain=domain,
        n_segments=n_segments,
        function_params={},
        interpolate=True,
        breakpoint_method=breakpoint_method,
        intercept_method=intercept_method,
        minimisation_method=minimisation_method,
    )
    tab.fit(resolution=2_000)

    x_eval = np.linspace(domain[0], domain[1], 500)
    y_true = func(x_eval)
    y_pred = np.asarray(tab.predict(x_eval))

    err = y_pred - y_true
    mse = float(np.mean(err**2))
    max_err = float(np.max(np.abs(err)))

    scale = float(np.max(np.abs(y_true)))
    if not math.isfinite(scale) or scale == 0.0:
        scale = 1.0

    max_rel = max_err / scale
    return mse, max_err, max_rel, tab, x_eval, y_true, y_pred


@pytest.mark.parametrize('func_name, func, domain', FUNCTIONS)
@pytest.mark.parametrize('breakpoint_method, intercept_method, minimisation_method', VALID_CONFIGS)
def test_tabulation_accuracy_for_all_configs(
    func_name: str,
    func: Func,
    domain: Tuple[float, float],
    breakpoint_method: str,
    intercept_method: str,
    minimisation_method: str,
) -> None:
    """Check that all supported configurations produce reasonable approximations."""
    mse, max_err, max_rel, _, _, _, _ = fit_and_evaluate(
        func=func,
        domain=domain,
        breakpoint_method=breakpoint_method,
        intercept_method=intercept_method,
        minimisation_method=minimisation_method,
    )

    # Thresholds scaled to the function magnitude: loose but catch regressions.
    assert mse < 1e-2, f'{func_name} {breakpoint_method}/{intercept_method}/{minimisation_method} MSE too large: {mse}'
    assert max_err < 1e-1, f'{func_name} {breakpoint_method}/{intercept_method}/{minimisation_method} max_err too large: {max_err}'
    assert max_rel < 1e-1, f'{func_name} {breakpoint_method}/{intercept_method}/{minimisation_method} max_rel too large: {max_rel}'


@pytest.mark.parametrize('func_name, func, domain', FUNCTIONS)
def test_breakpoints_monotonic_and_in_domain(
    func_name: str,
    func: Func,
    domain: Tuple[float, float],
) -> None:
    """Breakpoints should be strictly increasing and lie within the domain."""
    mse, _, _, tab, *_ = fit_and_evaluate(
        func=func,
        domain=domain,
        breakpoint_method='analytical',
        intercept_method='direct',
        minimisation_method='sse',
    )
    assert mse < 1e-3, f'{func_name} analytical/direct baseline fit unexpectedly poor'

    assert tab.breakpoints is not None
    breaks = tab.breakpoints

    assert np.all(np.diff(breaks) > 0), 'Breakpoints must be strictly increasing'
    assert domain[0] <= breaks[0] + 1e-12, 'First breakpoint should not precede domain start'
    assert breaks[-1] <= domain[1] + 1e-12, 'Last breakpoint should not exceed domain end'


def test_predict_scalar_and_array() -> None:
    """predict should work with both scalar and vector inputs."""
    domain = (0.0, 1.0)
    tab = FunctionTabulator(
        function=poly_func,
        domain=domain,
        n_segments=8,
        function_params={},
        interpolate=True,
        breakpoint_method='regular',
        intercept_method='direct',
        minimisation_method='sse',
    )
    tab.fit(resolution=1_000)

    x_scalar = 0.3
    y_scalar = tab.predict(x_scalar)
    # We accept a NumPy scalar or Python scalar here; both are 'scalar-like'.
    assert np.isscalar(y_scalar), 'Scalar input should yield scalar-like output'

    x_array = np.array([0.2, 0.5, 0.8])
    y_array = tab.predict(x_array)
    assert isinstance(y_array, np.ndarray) or hasattr(y_array, '__len__')

    # Values should be finite and close to the true function.
    y_true_array = poly_func(x_array)
    y_array_np = np.asarray(y_array)
    assert np.all(np.isfinite(y_array_np))
    assert np.max(np.abs(y_array_np - y_true_array)) < 1e-2


def test_small_domain_min_distance() -> None:
    """On very small domains, enforce_min_distance should still keep points ordered and in range."""
    domain = (0.0, 1e-3)
    n_segments = 5
    tab = FunctionTabulator(
        function=poly_func,
        domain=domain,
        n_segments=n_segments,
        function_params={},
        interpolate=True,
        breakpoint_method='regular',
        intercept_method='direct',
        minimisation_method='sse',
    )
    tab.fit(resolution=500)

    assert tab.breakpoints is not None
    breaks = tab.breakpoints

    domain_range = domain[1] - domain[0]
    expected_min_distance = 0.01 * domain_range / n_segments

    diffs = np.diff(breaks)
    # Allow tiny numerical slack
    assert np.all(diffs >= expected_min_distance - 1e-9)
    assert domain[0] <= breaks[0] + 1e-12
    assert breaks[-1] <= domain[1] + 1e-12


def test_invalid_mse_minimisation_raises() -> None:
    """Using MSE minimisation should raise NotImplementedError."""
    domain = (0.0, 1.0)
    tab = FunctionTabulator(
        function=poly_func,
        domain=domain,
        n_segments=6,
        function_params={},
        interpolate=True,
        breakpoint_method='minimise',
        intercept_method='direct',
        minimisation_method='mse',
    )
    with pytest.raises(NotImplementedError):
        tab.fit(resolution=500)


@pytest.mark.parametrize('minimisation_method', ['custom', 'guess'])
def test_invalid_custom_guess_with_minimise_intercepts_raises(minimisation_method: str) -> None:
    """Certain combinations of intercept_method and minimisation_method are not implemented."""
    domain = (0.0, 1.0)
    tab = FunctionTabulator(
        function=poly_func,
        domain=domain,
        n_segments=6,
        function_params={},
        interpolate=True,
        breakpoint_method='regular',
        intercept_method='minimise',
        minimisation_method=minimisation_method,
    )
    with pytest.raises(NotImplementedError):
        tab.fit(resolution=500)


def test_repeated_fit_is_stable_and_cached() -> None:
    """Repeated fits with identical parameters should be numerically stable."""
    domain = (0.0, 1.0)

    tab1 = FunctionTabulator(
        function=trig_func,
        domain=domain,
        n_segments=8,
        function_params={},
        interpolate=True,
        breakpoint_method='minimise',
        intercept_method='direct',
        minimisation_method='sse',
    )
    tab1.fit(resolution=1_000)
    assert tab1.knot_x is not None and tab1.knot_y is not None

    knot_x_1 = np.array(tab1.knot_x, copy=True)
    knot_y_1 = np.array(tab1.knot_y, copy=True)

    tab2 = FunctionTabulator(
        function=trig_func,
        domain=domain,
        n_segments=8,
        function_params={},
        interpolate=True,
        breakpoint_method='minimise',
        intercept_method='direct',
        minimisation_method='sse',
    )
    tab2.fit(resolution=1_000)
    assert tab2.knot_x is not None and tab2.knot_y is not None

    assert np.allclose(knot_x_1, tab2.knot_x)
    assert np.allclose(knot_y_1, tab2.knot_y)


def _visualise_single_case(
    func_name: str,
    func: Func,
    domain: Tuple[float, float],
    breakpoint_method: str,
    intercept_method: str,
    minimisation_method: str,
    n_segments: int = 8,
) -> None:
    """Visualise true vs fitted function and the error for a single configuration."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - optional visualisation dependency
        raise RuntimeError('matplotlib is required for visualisation') from None

    mse, max_err, max_rel, tab, x, y_true, y_pred = fit_and_evaluate(
        func=func,
        domain=domain,
        breakpoint_method=breakpoint_method,
        intercept_method=intercept_method,
        minimisation_method=minimisation_method,
        n_segments=n_segments,
    )

    fig, (ax_top, ax_bottom) = plt.subplots(2, 1, sharex=True, figsize=(7, 6))

    ax_top.plot(x, y_true, label=f'{func_name} true')
    ax_top.plot(x, y_pred, '--', label='piecewise linear fit')

    if tab.breakpoints is not None:
        for bx in tab.breakpoints:
            ax_top.axvline(bx, color='grey', alpha=0.3, linewidth=0.8)

    ax_top.set_ylabel('y')
    ax_top.legend()
    ax_top.set_title(
        f'{func_name} | {breakpoint_method}/{intercept_method}/{minimisation_method} | '
        f'MSE={mse:.2e}, max_err={max_err:.2e}, max_rel={max_rel:.2e}'
    )

    ax_bottom.plot(x, y_pred - y_true, label='error (fit - true)')
    ax_bottom.axhline(0.0, color='black', linewidth=0.8)
    ax_bottom.set_xlabel('x')
    ax_bottom.set_ylabel('error')
    ax_bottom.legend()

    fig.tight_layout()
    plt.show()


def visualise_selected_cases() -> None:
    """Visualise a small set of representative test cases for manual inspection.

    Run this module directly:

        python test.py
    """
    # Pick a small, representative subset to keep the number of plots manageable.
    cases = [
        ('poly', poly_func, (0.0, 1.0), 'regular', 'direct', 'sse'),
        ('poly', poly_func, (0.0, 1.0), 'analytical', 'direct', 'sse'),
        ('trig', trig_func, (0.0, 2.0), 'minimise', 'direct', 'sse'),
        ('exp',  exp_func, (-1.0, 2.0), 'minimise', 'direct', 'custom'),
    ]

    for func_name, func, domain, bp_method, int_method, min_method in cases:
        _visualise_single_case(
            func_name=func_name,
            func=func,
            domain=domain,
            breakpoint_method=bp_method,
            intercept_method=int_method,
            minimisation_method=min_method,
        )


if __name__ == '__main__':
    visualise_selected_cases()
