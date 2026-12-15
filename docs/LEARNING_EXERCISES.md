# Learning exercises

These exercises build on the existing implementation. Make one small change at a time, add a failing test first, then implement and rerun the focused test before the full suite.

## Five independent coding exercises

1. **Pandas cleaning report:** In `tests/test_uploads.py`, add a CSV fixture with whitespace-only store IDs. Write a test that asserts the blank-dimension count and cleaned row count, then adjust only the summary if its meaning is unclear.
2. **Column mapping:** Add `branch_name` as an alias for `store_id`. Test both automatic suggestion and a case where two fields are accidentally mapped to the same input column.
3. **Chronological split:** Add a test that records the maximum training date and minimum test date. Explain why random splitting would give an overly optimistic estimate for a time forecast.
4. **API validation:** Add a test for an empty or whitespace store identifier and another for an unknown store. First observe the current behavior, then design the test that a future fix should satisfy.
5. **Model comparison:** With synthetic data, print the metrics already returned by `train_and_evaluate()`. Add assertions that every model receives the same number of holdout rows and discuss whether MAE or RMSE better reflects a large stockout-planning miss.

## More practice by topic

- **Python:** Add a small helper that converts the upload summary into a user-facing warning message; unit-test its no-issues and invalid-row cases.
- **Pandas:** Compare `duplicated()` (exact full-row repeats) with `groupby()` aggregation (multiple legitimate sales rows on one day). Create a tiny example where both occur.
- **Machine learning:** Change one hyperparameter in a temporary branch, record actual results, and compare all metrics on identical held-out dates. Do not tune using the holdout repeatedly and present it as a final unbiased estimate.
- **MLP concepts:** The current `MLPRegressor(hidden_layer_sizes=(8, 4))` has two hidden layers with 8 then 4 neurons. ReLU is the hidden activation. Regression uses squared-error loss; `solver="lbfgs"` is the optimizer. A `StandardScaler` also transforms the target through `TransformedTargetRegressor`, then reverses that scaling for predictions. This is a small sklearn MLP; it does not use a neural-network framework.
- **API:** Use TestClient to try valid JSON, a negative lag, an unknown field, and a missing model artifact. Compare status codes and messages.
- **Debugging:** Work through `DEBUGGING_GUIDE.md`; capture the failing test output before editing, then explain the smallest change that resolves the root cause.

Keep generated metrics tied to the exact dataset, code, and split that produced them. Synthetic results are useful for software checks, not claims about real retail performance.
