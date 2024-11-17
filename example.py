import numpy as np
import matplotlib.pyplot as plt

from function_tabulator import FunctionTabulator


def cubic(x: np.ndarray, a: float) -> np.ndarray:
    """Simple cubic function used for the example."""
    return a * x**3


def run_example() -> float:
    """Fit 2x^3 with a piecewise linear approximation and optionally plot the result.

    Returns:
        Mean squared error between the true function and the fitted approximation.
    """
    n_segments = 8
    domain = (0.0, 1.0)

    tabulator = FunctionTabulator(
        function=cubic,
        domain=domain,
        n_segments=n_segments,
        function_params={'a': 2.0},
        interpolate=True,
        breakpoint_method='regular',
        intercept_method='minimise'
    )
    tabulator.fit(resolution=1_000)

    x = np.linspace(*domain, 1_000)
    y_true = cubic(x, a=2.0)
    y_pred = np.asarray(tabulator.predict(x))

    mse = float(np.mean((y_pred - y_true) ** 2))  # Calculate the mean squared error
    print(f'MSE: {mse}')

    plt.figure()
    plt.plot(x, y_true, label='True function: 2x^3')
    plt.plot(x, y_pred, '--', label='Piecewise linear fit')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.tight_layout()
    plt.show()

    return mse


if __name__ == '__main__':
    mse = run_example()
    assert mse < 1e-3
