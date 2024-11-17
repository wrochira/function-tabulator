<p align="center">
    <!-- <img src=".assets/img/icon_256.png" alt="Project Icon" width="150">
    <br> -->
    <h1 align="center">
        Function Tabulator
    </h1>
    <h3 align="center">
        A small library for building piecewise‑linear approximations to smooth functions.
    </h3>
    <p></p>
    <p align="center">
    <a href="#overview">Overview</a> •
    <a href="#configuration">Configuration</a> •
    <a href="#api">API</a> •
    <a href="#examples">Examples</a> •
    <a href="#caching">Caching</a> •
    <a href="#testing">Testing</a>
    </p>
    <p></p>
</p>

## Overview

Many numerical and physical models involve smooth scalar functions – potentials, force laws, activation functions, and so on – that ultimately need to be implemented as piecewise‑linear segments in downstream systems (for example, in hardware lookup tables).
`function_tabulator` provides a compact, configurable way to approximate such functions on a closed interval using a small number of linear segments.

At its core is the `FunctionTabulator` class, which:

- samples a user‑supplied Python callable on a dense grid over a domain
- chooses breakpoint locations using one of several strategies
- determines intercepts (y‑values) at those breakpoints
- exposes the resulting approximation via a `predict()` method that mirrors the original function's interface.

The implementation is deliberately small and transparent – it wraps the excellent [`pwlf`](https://github.com/cjekel/piecewise_linear_fit_py) library where appropriate, and fills in the rest with `numpy` and `scipy`.

<br>

## Configuration

### Core Parameters

The main configuration happens when constructing a `FunctionTabulator`:

```python
from function_tabulator import FunctionTabulator

tab = FunctionTabulator(
    function=my_function,         # Callable f(x, **params) -> ArrayLike
    domain=(x_min, x_max),        # Closed interval [x_min, x_max]
    n_segments=8,                 # Number of linear segments
    function_params={'a': 2.0},   # Optional kwargs for your function
    interpolate=True,             # True for linear segments, False for flat bins
    breakpoint_method='regular',  # 'regular', 'analytical', or 'minimise'
    intercept_method='direct',    # 'direct' or 'minimise'
    minimisation_method='sse',    # 'sse', 'custom', or 'guess'
)
```

- **`function`** – A callable with signature `f(x, **function_params)` that returns a NumPy array (or `ArrayLike`) for vector inputs.
- **`domain`** – Tuple `(x_min, x_max)` defining the approximation interval.
- **`n_segments`** – Number of linear segments. There will be `n_segments + 1` breakpoints.
- **`function_params`** – Optional dictionary of keyword arguments forwarded to `function`.
- **`interpolate`**:
  - `True`: each segment is a proper straight line between neighbouring breakpoints.
  - `False`: each segment is a flat bin; the stored value is sampled at the segment midpoint.

### Breakpoint Methods (`breakpoint_method`)

- **`regular`** – Uniform spacing of breakpoints between `x_min` and `x_max`.
- **`analytical`** – Curvature‑aware spacing:
  - Estimates first and second derivatives on the dense sampling grid.
  - Constructs an "importance" distribution from the second derivative.
  - Allocates more breakpoints in regions of high curvature.
- **`minimise`** – Numerical optimisation:
  - Delegates to `pwlf` to search for breakpoints that minimise error.
  - Uses the class‑level `minimisation_method` to control how the optimisation is performed.

### Intercept Methods (`intercept_method`)

- **`direct`**:
  - If `interpolate=True`, samples the true function at each breakpoint.
  - If `interpolate=False`, samples the true function at the midpoint of each segment.
- **`minimise`**:
  - Uses `pwlf` to optimise the y‑values (intercepts) for a fixed set of breakpoints.
  - Can be combined with any breakpoint method.

### Minimisation Methods (`minimisation_method`)

The `minimisation_method` controls how `pwlf` and optional custom optimisation are used:

- **`sse`** (default):
  - Uses `pwlf`'s standard sum‑of‑squared‑error optimiser.
  - Supports both free‑breakpoint and fixed‑breakpoint fits.
- **`custom`**:
  - Uses a custom loss function that combines mean absolute error and a log‑scaled error term.
  - Breakpoints are initialised from curvature information and refined using `scipy.optimize.minimise` with COBYLA.
  - Only supported when `breakpoint_method='minimise'` and `intercept_method='direct'`.
- **`guess`**:
  - Builds a curvature‑based initial guess for the breakpoints and passes it to `pwlf.fit_guess`.
  - Only supported when `breakpoint_method='minimise'` and `intercept_method='direct'`.

The library raises `NotImplementedError` for disallowed combinations (for example `minimisation_method='mse'` or using `custom`/`guess` with `intercept_method='minimise'`), and `ValueError` for unknown options.

### Minimum Distance Between Breakpoints

To avoid numerical pathologies on very small domains or with highly clustered breakpoints, the helper method `enforce_min_distance()` adjusts candidate breakpoint locations so that neighbouring points are separated by at least a small fraction of the domain:

- default minimum distance: `0.01 * (x_max - x_min) / n_segments`
- points are adjusted left‑to‑right whilst respecting the domain end.

This logic is automatically applied when computing the final set of breakpoints.

<br>

## API

### `FunctionTabulator`

The central class lives in `function_tabulator/function_tabulator.py` and is re‑exported at package level.

```python
from function_tabulator import FunctionTabulator
```

#### Construction

```python
tab = FunctionTabulator(
    function,
    domain=(x_min, x_max),
    n_segments=8,
    function_params=None,
    interpolate=True,
    breakpoint_method='regular',
    intercept_method='direct',
    minimisation_method='sse',
)
```

#### `fit(resolution: int = 10_000, importance_exponent: float = 0.5) -> None`

Drives the full approximation process:

- builds a dense grid of `resolution + 1` points over the domain
- evaluates the true function on that grid
- optionally loads cached breakpoints / intercepts if available
- computes breakpoints according to `breakpoint_method`
- enforces the minimum distance heuristic
- computes intercepts according to `intercept_method`
- derives per‑segment gradients and a rescaled gradient measure.

Attributes populated after `fit()` include:

- `knot_x`: all breakpoint x‑coordinates (length `n_segments + 1`)
- `knot_y`: corresponding y‑values
- `segment_x`: left x‑coordinate for each segment (length `n_segments`)
- `segment_y`: left y‑value for each segment
- `breakpoints`: alias for `segment_x`
- `gradients`: per‑segment slopes (if `interpolate=True`)
- `gradients_rescaled`: slopes rescaled by domain width and segment count.

#### `predict(x: ArrayLike) -> ArrayLike`

Evaluate the piecewise‑linear approximation at one or more points:

- Works with both scalar and array‑like inputs.
- For scalar inputs, returns a scalar‑like output (NumPy scalar or Python float).
- For array inputs, returns a NumPy array.

Internally it:

- finds the segment index for each `x` using `numpy.searchsorted`
- retrieves the corresponding stored value
- if `interpolate=True`, adds the gradient‑scaled offset inside the segment.

#### `calc_xy_true(resolution: int) -> Tuple[Array1D, Array1D]`

Convenience method used internally by `fit()` to generate the dense sampling grid and true function values.

#### `enforce_min_distance(x_points, min_distance: Optional[float] = None) -> Array1D`

Utility to adjust candidate breakpoint sets to maintain a minimum spacing. Mostly useful if you are experimenting with your own breakpoint‑generation strategies.

<br>

## Examples

### Simple Polynomial Example

The repository includes a minimal example in `example.py`

Run it with:

```bash
python example.py
```

You should see a plot of the true function and its approximation, and the mean‑squared error printed to the console.

### Exploring Different Configurations

The `test.py` file contains a more exhaustive set of examples used for testing:

- multiple function families:
  - `poly_func`: a cubic polynomial with varying curvature
  - `trig_func`: a smooth oscillatory function
  - `exp_func`: an exponential with steep growth
- multiple configuration combinations:
  - regular / analytical / minimise breakpoints
  - direct vs. minimised intercepts
  - different minimisation strategies.

For manual exploration you can call `visualise_selected_cases()`:

```bash
python test.py
```

This opens matplotlib windows showing:

- the true and fitted functions
- breakpoint locations
- the approximation error as a function of `x`.

<br>

## Caching

Fitting with numerical optimisation can be expensive, particularly when using `breakpoint_method='minimise'` with a large number of segments or a high sampling resolution.
To make repeated experiments fast, `function_tabulator` caches fit results on disk.

- The cache directory is determined via `platformdirs.user_cache_dir('function_tabulator')`.
- Each fit is identified by a hash over:
  - the sampled `x` and `y` arrays
  - `n_segments`
  - `function_params`
  - `breakpoint_method`
  - `intercept_method`
  - `minimisation_method` (where relevant)
  - `resolution`
  - `importance_exponent`.
- Two separate keys are used:
  - one for breakpoint locations (`knot_x`)
  - one for intercept values (`knot_y`).

When `fit()` is called:

- if a matching cache entry exists for the x‑fit, `knot_x` is loaded instead of recomputed
- if a matching cache entry exists for the y‑fit, `knot_y` is loaded instead of recomputed
- otherwise the values are computed and stored for future runs.

The hash function is implemented in `function_tabulator/utils.py` and uses a sorted, pickled representation of the parameter dictionary combined with `sha256`.

<br>

## Testing

The repository includes a small but useful test suite (`test.py`) based on `pytest`:

- **Accuracy checks** (`test_tabulation_accuracy_for_all_configs`):
  - ensures that all supported configuration combinations achieve reasonable error thresholds across several representative functions.
- **Breakpoint properties** (`test_breakpoints_monotonic_and_in_domain`):
  - verifies that breakpoints are strictly increasing and respect the specified domain.
- **Predict behaviour** (`test_predict_scalar_and_array`):
  - checks that scalar and array inputs behave as expected and that outputs remain finite and accurate.
- **Edge cases and error handling**:
  - tests that disallowed configuration combinations raise `NotImplementedError`.
  - exercises the minimum‑distance enforcement on very small domains.
- **Caching stability** (`test_repeated_fit_is_stable_and_cached`):
  - confirms that repeated fits with identical parameters reproduce identical breakpoint sets, and that caching works as intended.

Run the tests with:

```bash
pytest
```

This will exercise all configurations and functions and is a good sanity check if you modify the library.

<br>

## License

This project is licensed under the [CC BY-NC-SA 4.0 Licence](https://creativecommons.org/licenses/by-nc-sa/4.0/).
You can freely use, modify, and share this work for non-commercial purposes. You must give appropriate credit.
Any modifications must be shared under the same licence. You cannot use this work for commercial purposes without permission.

[![CC BY-NC-SA 4.0](https://licensebuttons.net/l/by-nc-sa/4.0/88x31.png)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

<br>

## References

[1] C. F. Jekel and G. Venter, *pwlf: A Python Library for Fitting 1D Continuous Piecewise Linear Functions*, 2019. Available: `https://github.com/cjekel/piecewise_linear_fit_py`
