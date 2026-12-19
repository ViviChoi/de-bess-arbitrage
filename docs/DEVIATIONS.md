# Architectural Decision Records & Deviations (`docs/DEVIATIONS.md`)

## ADR-001: Clean-Room MIT LEAR Implementation (`src/de_bess/models/lear.py`)
- **Context**: `jeslago/epftoolbox` provides the reference implementation for Lago et al. (2021), but individual source files carry `AGPL-3.0` license headers (even though the repo root `LICENSE` file is Apache-2.0) and historically pulled TensorFlow/older dependencies incompatible with modern Python 3.11 + NumPy 2.x + pandas 2.3.x stacks.
- **Decision**: Inspect `references/epftoolbox` read-only strictly to verify lag indices, scaling formulas, and DM test definitions; write `src/de_bess/models/lear.py` 100% clean-room under MIT using `numpy`, `pandas`, and `scikit-learn` (`LassoLarsIC` + `Lasso`).
- **Consequences**: Whole repository remains cleanly MIT-licensed with zero copyleft ambiguity and zero TensorFlow conflict. Adds a small numerical safeguard in `AsinhMedianScaler` (fallback to `std`, then `1.0` when `MAD == 0`, preventing division-by-zero on sparse nighttime solar columns), filters strictly constant columns before fitting, and uses causal `TimeSeriesSplit` Lasso CV with per-fold scaler & active-column mask fitting (zero inner-CV leakage) when `n_samples <= n_features + 1` (e.g., 84-day `lear_short`) because `scikit-learn >= 1.2` `LassoLarsIC` requires `p < n` to estimate OLS noise variance.

## ADR-002: Dual Dependency Isolation (5-Package Web App vs 12-Package Offline Pipeline)
- **Context**: Streamlit deployment should stay lean, fast-booting, and free of native solver/ML binaries (`highspy`, `lightgbm`, `pyomo`, `entsoe-py`, etc.).
- **Decision**: Keep `pyproject.toml` `dependencies = []`; pin strictly 5 web packages (`numpy`, `pandas`, `plotly`, `pyarrow`, `streamlit`) in root `requirements.txt` and 12 disjoint offline packages in `requirements-pipeline.txt`, enforced by `make check-app-env` using strict PEP-440 exact-pin matching.
- **Consequences**: `app/` will import strictly stdlib + those 5 web packages (verified via AST test in Task 5) and read precomputed Parquets/JSON from `data/processed/`. Pinned `pandas==2.3.3` instead of `pandas==3.1.2` because `utilsforecast 0.2.17` (pulled by `mlforecast 1.0.2`) emits `Pandas4Warning` on `df.rename(..., copy=False)` under `pandas 3.x`.

## ADR-003: ENTSO-E Native 15-Minute MTU Handling & `SMARD.de` Fallback Policy
- **Context**: On `2025-10-01` (`Europe/Amsterdam`), SDAC cut over from 60-minute to 15-minute day-ahead prices (`DE_LU` `sequence=1`), while `entsoe-py` preserves 60-minute pre-cutover and 15-minute post-cutover series.
- **Decision**: Preserve raw native 15-minute Q4 2025 DA prices in `data/processed/prices_15m_q4_2025_de.parquet` while aggregating to hourly means for the unified 2023–2025 modeling panel (`data/processed/panel_de.parquet`). Official Bundesnetzagentur `SMARD.de` API is allowlisted strictly as a documented fallback for extended ENTSO-E outages (never silently mixed without logging).
- **Consequences**: Enables exact apples-to-apples Q4 2025 15m vs 60m uplift evaluation (H4a) without sacrificing 2023–2025 hourly consistency. Based on Phase 0 probe latency (~20s/query), `http_timeout_seconds` is set to `60` in `config.yaml` and Task 2 must use monthly checkpointed retries.

## ADR-004: Secret-Handling, Redirect Allowlist & Local-Only Repo Hygiene
- **Context**: `entsoe-py` transmits `ENTSOE_API_KEY` as an HTTP query parameter (`securityToken=...`), which `requests` exceptions can echo inside error strings.
- **Decision**: Load `.env` strictly via `python-dotenv(override=False)`, never print/log/commit tokens, scrub `securityToken=...` and raw token substrings from raised exceptions via `_redact_secret()`, restrict direct HTTP downloads (e.g. Zenodo `DE.csv`) to HTTPS + explicit host allowlist with manual hop-by-hop redirect validation, and enforce local-only git (no remote, no push).
- **Consequences**: Zero credential leakage in logs, reports, tests, or git history.
