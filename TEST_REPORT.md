# Local validation report

- Python 3.13.5, pytest 9.0.2
- `PYTHONPATH=src python -m pytest -q`: **28 passed**.
- Built wheel with `python -m pip wheel --no-build-isolation --no-deps --no-index`.
- Installed the wheel into an isolated target directory and checked the CLI technique and dataset registries.
- Network/model calls were tested with mock HTTP transport, not live inference.
- Dataset adapters were tested using synthetic original-schema fixtures and a synthetic ProofWriter ZIP. Live downloads and the optional symbolic Math-Verify backend were not tested.
- No accuracy claims from mock models; no performance benchmarks were performed.
