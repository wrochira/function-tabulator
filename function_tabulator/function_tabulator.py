import os
import pickle
from typing import Any, Callable, Dict, Optional, Tuple

import pwlf
import numpy as np
from scipy.optimize import minimize
from platformdirs import user_cache_dir
from numpy.typing import ArrayLike, NDArray

from .utils import hash_parameters


CACHE_DIR = user_cache_dir('function_tabulator')
os.makedirs(CACHE_DIR, exist_ok=True)


Array1D = NDArray[np.float64]


class FunctionTabulator:
    """A class for performing piecewise linear fits to mathematical functions.

    This class provides methods to fit a mathematical function with a piecewise
    linear approximation. It supports various methods for determining breakpoint
    locations and intercept values, with optional caching of results.

    Attributes:
        function: The mathematical function to fit.
        domain: Tuple of (x_min, x_max) defining the domain.
        n_segments: Number of linear segments in the fit.
        function_params: Dictionary of parameters passed to the function.
        interpolate: Whether to use linear interpolation between breakpoints.
        breakpoint_method: Method for determining breakpoint locations.
        intercept_method: Method for determining intercept values.
        minimisation_method: Method for numerical optimisation.
    """

    def __init__(
        self,
        function: Callable[..., ArrayLike],
        domain: Tuple[float, float],
        n_segments: int,
        function_params: Optional[Dict[str, Any]] = None,
        interpolate: bool = True,
        breakpoint_method: str = 'regular',
        intercept_method: str = 'direct',
        minimisation_method: Optional[str] = None,
    ) -> None:
        self.function: Callable[..., ArrayLike] = function
        self.domain: Tuple[float, float] = domain
        self.n_segments: int = n_segments
        self.function_params: Dict[str, Any] = function_params or {}
        self.interpolate: bool = interpolate
        self.breakpoint_method: str = breakpoint_method
        self.intercept_method: str = intercept_method
        self.minimisation_method: str = minimisation_method or 'sse'

        assert self.breakpoint_method in ['regular', 'analytical', 'minimise']
        assert self.intercept_method in ['direct', 'minimise']
        assert self.minimisation_method in ['sse', 'mse', 'custom', 'guess']

        self.pwlf_solver: Optional[pwlf.PiecewiseLinFit] = None
        self.knot_x: Optional[Array1D] = None
        self.knot_y: Optional[Array1D] = None
        self.segment_x: Optional[Array1D] = None
        self.segment_y: Optional[Array1D] = None

        self.breakpoints: Optional[Array1D] = None
        self.intercepts: Optional[Array1D] = None
        self.gradients: Optional[Array1D] = None
        self.gradients_rescaled: Optional[Array1D] = None


    def f(self, x: ArrayLike) -> Array1D:
        """Evaluate the function with the given parameters."""
        return self.function(x, **self.function_params)  # type: ignore[no-any-return]


    def calc_xy_true(self, resolution: int) -> Tuple[Array1D, Array1D]:
        """Calculate the true function values over the domain."""
        x_min, x_max = self.domain
        x = np.linspace(x_min, x_max, resolution+1, endpoint=True)
        y = self.f(x)
        return x, y


    def enforce_min_distance(
        self,
        x_points: Array1D,
        min_distance: Optional[float] = None,
    ) -> Array1D:
        """Enforce minimum distance between breakpoints.

        This method adjusts breakpoints sequentially from left to right to ensure
        each point maintains the minimum distance from the previous point.

        Args:
            x_points: Array of x-coordinates to adjust.
            min_distance: Minimum allowed distance between points.
                If None, uses a default based on domain size and number of segments.

        Returns:
            Adjusted x-coordinates with minimum distance enforced.
        """
        if min_distance is None:
            # Default: 1% of domain range divided by number of segments
            domain_range = self.domain[1] - self.domain[0]
            min_distance = 0.01 * domain_range / self.n_segments

        x_adjusted: Array1D = x_points.copy()

        # Sequential adjustment from left to right
        for i in range(1, len(x_adjusted)):
            # Ensure current point is at least min_distance from previous point
            min_allowed = x_adjusted[i-1] + min_distance

            if x_adjusted[i] < min_allowed:
                x_adjusted[i] = min_allowed

                # Check if we've exceeded the domain
                if x_adjusted[i] > self.domain[1]:
                    # If we can't fit all points with minimum distance,
                    # redistribute the remaining points evenly in the remaining space
                    remaining_points = len(x_adjusted) - i
                    remaining_space = self.domain[1] - x_adjusted[i-1]

                    if remaining_points > 1:
                        # Distribute remaining points evenly in remaining space
                        spacing = remaining_space / remaining_points
                        for j in range(remaining_points):
                            x_adjusted[i + j] = x_adjusted[i-1] + (j + 1) * spacing
                    else:
                        # Just one point left, place it at domain end
                        x_adjusted[i] = self.domain[1]
                    break

        return x_adjusted


    def _custom_loss_function(
        self,
        breakpoints: Array1D,
        x_data: Array1D,
        y_data: Array1D,
    ) -> float:
        """Custom loss function for piecewise linear fit optimisation."""
        # Add the domain boundaries to the breakpoints
        x_fit_breaks = np.concatenate(([self.domain[0]], breakpoints, [self.domain[1]]))

        # Create a temporary pwlf object and fit with the current breakpoints
        temp_pwlf = pwlf.PiecewiseLinFit(x_data, y_data)
        temp_pwlf.fit_with_breaks(x_fit_breaks)
        y_pred = temp_pwlf.predict(x_data)

        # Calculate errors
        absolute_errors = np.abs(y_pred - y_data)
        log_errors = np.log(absolute_errors + 10)
        mean_absolute_error = np.mean(absolute_errors)
        mean_log_error = np.mean(log_errors)
        error: float = (mean_absolute_error ** 0.5) * (mean_log_error ** 1.0)

        return error


    def run_pwlf_solver(
        self,
        x: Array1D,
        y: Array1D,
        breakpoints: Optional[Array1D] = None,
    ) -> None:
        """Run the piecewise linear fit solver."""
        self.pwlf_solver = pwlf.PiecewiseLinFit(x, y)

        # TODO: use the same solver and parameters for all minimisation methods

        # SSE minimisation - default method
        if self.minimisation_method == 'sse':
            if breakpoints is None:
                self.pwlf_solver.fit(
                    self.n_segments,
                    recombination=0.000001,
                    maxiter=500,
                    popsize=1,
                    polish=False,
                    disp=False
                )
            else:
                self.pwlf_solver.fit_with_breaks(breakpoints)

        # MSE minimisation
        elif self.minimisation_method == 'mse':
            raise NotImplementedError('MSE minimisation not implemented')

        # Custom minimisation
        elif self.minimisation_method == 'custom':
            if breakpoints is None:
                # Use the analytical breakpoints (IE=0.2) as the initial guess
                importance_exponent = 0.2
                dy_dx = np.gradient(y, x)
                d2y_dx2 = np.gradient(dy_dx, x)
                importance = np.abs(d2y_dx2) ** importance_exponent
                cumulative = np.cumsum(importance) / np.sum(importance)
                x_guess = np.interp(np.linspace(0, 1, self.n_segments+1), cumulative, x)[1:-1]

                # Use the custom optimisation method
                self.pwlf_solver.use_custom_opt(self.n_segments)

                # Run the custom optimisation
                res = minimize(
                    self._custom_loss_function,
                    x_guess,
                    args=(x, y),
                    tol=1E-4,
                    method='COBYLA',
                    options={'maxiter': 1_000, 'disp': False}
                )

                x_fit = np.zeros(self.n_segments + 1)
                x_fit[0] = x[0]
                x_fit[-1] = x[-1]
                x_fit[1:-1] = res.x

                # Fit the piecewise linear fit
                self.pwlf_solver.fit_with_breaks(x_fit)

            else:
                raise NotImplementedError('Custom minimisation with breakpoints is not implemented')
                # self.pwlf_solver.fit_with_breaks(breakpoints)

        elif self.minimisation_method == 'guess':
            if breakpoints is None:
                # Create distribution based on second derivative
                dy_dx = np.gradient(y, x)
                d2y_dx2 = np.gradient(dy_dx, x)
                importance = np.abs(d2y_dx2) ** 0.5
                cumulative = np.cumsum(importance) / np.sum(importance)
                # Generate points that divide the cumulative importance equally
                x_guess = np.interp(np.linspace(0, 1, self.n_segments+1), cumulative, x)
                # Fit the piecewise linear fit with the guess
                self.pwlf_solver.fit_guess(
                    x_guess,
                    m=10,
                    factr=1E6,
                    pgtol=1e-9,
                    epsilon=1e-9,
                    maxfun=10_000,
                    maxiter=10_000,
                )
            else:
                raise NotImplementedError('Guess minimisation with breakpoints is not implemented')

        # Catch unrecognised methods
        else:
            raise ValueError(f'Invalid minimisation method: {self.minimisation_method}')


    def generate_cache_keys(
        self,
        x: Array1D,
        y: Array1D,
        resolution: int,
        importance_exponent: float,
    ) -> Tuple[str, str]:
        """Generate the cache keys for the fit."""
        is_minimised_x = self.breakpoint_method == 'minimise'
        is_minimised_y = self.intercept_method == 'minimise'

        # Get the fit parameters pertaining to the x-fit data
        # NOTE: explicitly cast as the expected types to ensure consistent hashing
        # (there was an issue with mismatching between equivalent Python integers and NumPy integers)
        params: Dict[str, Any] = {
            'x': np.array(x, dtype=np.float64),
            'y': np.array(y, dtype=np.float64),
            'n_segments': int(self.n_segments),
            'function_params': dict(self.function_params),
            'breakpoint_method': str(self.breakpoint_method),
            'minimisation_method': str(self.minimisation_method) if is_minimised_x else None,
            'resolution': int(resolution),
            'importance_exponent': float(importance_exponent)
        }
        fit_key_x: str = hash_parameters(**params)

        # Update with the additional fit parameters pertaining to the y-fit data
        params.update({
            'interpolate': bool(self.interpolate),
            'intercept_method': str(self.intercept_method),
            'minimisation_method': str(self.minimisation_method) if (is_minimised_x or is_minimised_y) else None,
        })
        fit_key_y: str = hash_parameters(**params)

        return fit_key_x, fit_key_y


    def fit(self, resolution: int = 10_000, importance_exponent: float = 0.5) -> None:
        """Perform a piecewise linear fit to the function.

        This method orchestrates the entire fitting process based on the
        parameters provided during the initialisation of the class instance.
        It generates the breakpoints, calculates the corresponding y-values
        (intercepts), and computes the gradients for each linear segment.

        The fitting process is controlled by three main attributes of the class:
        `interpolate`, `breakpoint_method`, and `intercept_method`.

        Args:
            resolution: Number of points to sample for fitting.
            importance_exponent: Exponent used for importance calculation in analytical method.

        Breakpoint Methods (`breakpoint_method`):
            'regular':
                Breakpoints are spaced uniformly across the domain.

            'analytical':
                Breakpoints are placed adaptively based on the function's
                curvature, which is calculated from its second derivative.
                Regions of high curvature are assigned a higher density of
                breakpoints.

            'minimise':
                The x-values are numerically optimised to minimise the error
                between the piecewise fit and the true function, for the
                given set of breakpoints.

        Intercept Methods (`intercept_method`):
            'direct':
                The y-value for each breakpoint is calculated directly by
                evaluating the true function at the breakpoint's
                x-coordinate.

            'minimise':
                The y-values are numerically optimised to minimise the error
                between the piecewise fit and the true function, for the
                given set of breakpoints.
        """

        # Calculate true x-y grid
        x_min, x_max = self.domain
        x, y = self.calc_xy_true(resolution)

        # Load cached values if they exist
        fit_key_x, fit_key_y = self.generate_cache_keys(x, y, resolution, importance_exponent)
        cache_path_x = os.path.join(CACHE_DIR, f'{fit_key_x}.pkl')
        cache_path_y = os.path.join(CACHE_DIR, f'{fit_key_y}.pkl')

        if os.path.exists(cache_path_x):
            with open(cache_path_x, 'rb') as f:
                self.knot_x = pickle.load(f)
        if os.path.exists(cache_path_y):
            with open(cache_path_y, 'rb') as f:
                self.knot_y = pickle.load(f)

        # Step 1: Calculate the fit x-values
        if self.knot_x is None:
            # * Regular
            if self.breakpoint_method == 'regular':
                self.knot_x = np.linspace(x_min, x_max, self.n_segments+1, endpoint=True)

            # * Analytical
            elif self.breakpoint_method == 'analytical':
                # Create distribution based on second derivative
                dy_dx = np.gradient(y, x)
                d2y_dx2 = np.gradient(dy_dx, x)
                importance = np.abs(d2y_dx2) ** importance_exponent
                cumulative = np.cumsum(importance) / np.sum(importance)
                # Generate points that divide the cumulative importance equally
                self.knot_x = np.interp(np.linspace(0, 1, self.n_segments+1), cumulative, x)

            # * Error minimisation
            elif self.breakpoint_method == 'minimise':
                # Calculate the fit x-values using the pwlf library
                self.run_pwlf_solver(x, y)
                self.knot_x = self.pwlf_solver.fit_breaks

            else:
                raise ValueError(f'Invalid breakpoint method: {self.breakpoint_method}')

            # Enforce minimum distance between breakpoints
            self.knot_x = self.enforce_min_distance(self.knot_x)

            # Cache the fit x-values if appropriate (minimised breakpoints)
            if self.breakpoint_method == 'minimise':
                with open(cache_path_x, 'wb') as f:
                    pickle.dump(self.knot_x, f)

        # Step 2: Calculate the intercepts (or load from cache)
        if self.knot_y is None:
            # * Direct
            if self.intercept_method == 'direct':
                if self.interpolate:
                    # Get the function values at the start of the segments (i.e. the breakpoints)
                    self.knot_y = self.f(self.knot_x)
                else:
                    # Get the function values at the midpoints of the segments
                    x_midpoints = self.knot_x.copy()
                    x_midpoints[:-1] += (x_midpoints[1:] - x_midpoints[:-1]) / 2
                    self.knot_y = self.f(x_midpoints)

            # * Error minimisation
            elif self.intercept_method == 'minimise':
                if self.pwlf_solver is None:
                    # Run the pwlf solver if it hasn't already been run for the breakpoints
                    self.run_pwlf_solver(x, y, breakpoints=self.knot_x)
                self.knot_y = self.pwlf_solver.predict(self.knot_x)

            else:
                raise ValueError(f'Invalid intercept method: {self.intercept_method}')

            # Cache the fit y-values if appropriate (minimised intercepts)
            if self.intercept_method == 'minimise':
                with open(cache_path_y, 'wb') as f:
                    pickle.dump(self.knot_y, f)

        # Calculate the breakpoints, intercepts, and gradients (if interpolated)
        self.segment_x = self.knot_x[:-1]
        self.segment_y = self.knot_y[:-1]
        self.breakpoints = self.knot_x[:-1]
        if self.interpolate:
            self.gradients = np.diff(self.knot_y) / np.diff(self.knot_x)
            self.gradients_rescaled = self.gradients * (x_max - x_min) / self.n_segments
            self.intercepts = self.segment_y - (self.gradients * self.segment_x)


    def predict(self, x: ArrayLike) -> ArrayLike:
        """Predict y-values using the fitted piecewise linear function."""
        # Find the segment that the x-value is in, and calculate the y-value
        segment_id = np.searchsorted(self.segment_x, x, side='right') - 1  # type: ignore[arg-type]
        y = self.segment_y[segment_id]  # type: ignore[index]
        # Add the gradient if we are interpolating
        if self.interpolate:
            y = y + self.gradients[segment_id] * (x - self.segment_x[segment_id])  # type: ignore[index]
        return y
