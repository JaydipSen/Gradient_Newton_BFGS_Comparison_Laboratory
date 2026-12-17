# Gradient Descent, Newton & BFGS Comparison Laboratory

A Streamlit application comparing first-order Gradient Descent, exact second-order Newton's Method, and quasi-Newton BFGS on smooth two-variable unconstrained optimization problems.

## Default problem: Rosenbrock function

`f(x,y) = 100(y - x^2)^2 + (1 - x)^2`

The global minimum is `(1,1)` with objective value `0`. Its narrow curved valley makes it a useful benchmark for observing steepest-descent zig-zagging and the effect of curvature information.

Other objectives: Himmelblau (multiple minima), a strictly convex quadratic, and Beale's function.

## Features
- Select four objective landscapes and configure the starting point.
- Set maximum iterations and gradient-norm tolerance.
- Configure the initial Gradient Descent trial step.
- Armijo backtracking line search for all methods.
- Safeguarded/damped Newton direction.
- BFGS inverse-Hessian approximation with curvature safeguard.
- Side-by-side objective, gradient norm, iteration and evaluation metrics.
- Contour plot with all optimization trajectories.
- Objective and gradient-norm convergence plots.
- Step-size history and grouped computational-effort chart.
- Per-iteration data table and CSV export.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Method summary
- **Gradient Descent:** `p_k = -grad f(x_k)`.
- **Newton:** solve `H_k p_k = -grad f(x_k)`, with diagonal shifting if needed to obtain a descent direction.
- **BFGS:** update an inverse-Hessian approximation using `s_k = x_(k+1)-x_k` and `y_k = grad f(x_(k+1))-grad f(x_k)`.

All methods use Armijo sufficient-decrease backtracking. The main stopping condition is `||grad f(x)||_2 <= tolerance`.

## Interpretation
Gradient Descent has inexpensive iterations but may require many steps. Newton uses exact curvature but requires Hessian evaluation and a linear solve. BFGS learns curvature from gradient changes and can offer a useful compromise. No method is universally best; compare final objective, gradient norm, iterations, evaluations, and trajectory.

Evaluation counts are not wall-clock benchmarks and do not fully account for Hessian construction/linear solves or BFGS matrix-update costs. The app is an educational numerical laboratory, not a certified global optimizer.
