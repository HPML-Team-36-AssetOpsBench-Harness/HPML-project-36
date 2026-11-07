# optimize/

GEPA prompt optimization of the harness (H2). Waiting on Dr. Patel's GEPA code.

Named `optimize/` rather than `gepa/` so it never shadows the `gepa` package that `dspy.GEPA` depends on.

Rules: train feedback for proposals, validation for selection, test untouched until methods are frozen. Cache off, several seeds per config, absolute percentage points.
