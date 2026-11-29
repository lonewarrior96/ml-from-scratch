# Logistic regression with L2

A linear classifier that outputs probabilities, fitted by Newton's method on the same
objective scikit-learn uses.

**Maths.** `p = sigmoid(X w + b)`, objective `J = 0.5 ||w||^2 + C * sum_i logloss(y_i, p_i)`.
Gradient `w + C X^T (p - y)`; Hessian `I + C X^T diag(p (1 - p)) X` (no penalty on `b`).
Newton step: `theta <- theta - H^{-1} grad`, quadratic convergence near the optimum.

**Shapes.** `X (n, d)`, `y (n,)` in `{0, 1}`; `coef_ (d,)`, `intercept_` scalar,
`predict_proba` returns `(n, 2)`.

**Pitfalls.**
- scikit-learn's `C` multiplies the *sum* of losses: a larger `C` means *less* regularisation.
- Do not penalise the intercept, or the model is biased towards `p = 0.5`.
- `log(sigmoid(z))` overflows for large `|z|`; use `logaddexp(0, -z)`.
- On perfectly separable data with large `C`, weights grow without bound.

Tests: coefficients, probabilities and labels against `sklearn.linear_model.LogisticRegression`
for three `C`, a zero gradient at the solution, finite differences, shrinkage, stable sigmoid.
