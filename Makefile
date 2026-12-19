PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
STREAMLIT ?= .venv/bin/streamlit
UV ?= uv

.PHONY: install check-app-env smoke probe test all app

install:
	test -x "$(PYTHON)" || "$(UV)" venv --python 3.11 .venv
	"$(UV)" pip install --python "$(PYTHON)" -r requirements.txt -r requirements-pipeline.txt
	"$(UV)" pip install --python "$(PYTHON)" --no-deps -e .

define CHECK_APP_ENV_SCRIPT
import re
import sys

allowed = {"numpy", "pandas", "plotly", "pyarrow", "streamlit"}
pin_re = re.compile(r"([A-Za-z0-9_.-]+)==([0-9]+(?:\.[0-9]+)*)")

def parse_exact(path):
    with open(path, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        sys.exit(f"{path} is empty")
    seen = set()
    for ln in lines:
        m = pin_re.fullmatch(ln)
        if not m:
            sys.exit(f"Non-exact PEP-440 pin in {path}: {ln!r}")
        pkg = re.sub(r"[-_.]+", "-", m.group(1)).lower()
        if pkg in seen:
            sys.exit(f"Duplicate package in {path}: {pkg}")
        seen.add(pkg)
    return seen

web_pkgs = parse_exact("requirements.txt")
if web_pkgs != allowed:
    sys.exit(f"requirements.txt mismatch: got {sorted(web_pkgs)}, expected {sorted(allowed)}")

pipe_pkgs = parse_exact("requirements-pipeline.txt")
overlap = web_pkgs & pipe_pkgs
if overlap:
    sys.exit(f"Overlap between web and pipeline requirements: {sorted(overlap)}")

print(f"check-app-env OK: web={sorted(web_pkgs)} ({len(web_pkgs)}), pipeline={len(pipe_pkgs)} disjoint exact pins")
endef
export CHECK_APP_ENV_SCRIPT

check-app-env:
	@"$(PYTHON)" -c "$$CHECK_APP_ENV_SCRIPT"

smoke:
	"$(PYTHON)" -m de_bess.smoke_check --mode all

probe:
	"$(PYTHON)" -m de_bess.smoke_check --mode entsoe-probe

test:
	"$(PYTEST)" -v

all:
	"$(PYTHON)" -m de_bess.pipeline

app:
	"$(STREAMLIT)" run app/Home.py --server.headless true
