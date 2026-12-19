"""AST isolation, security, AppTest, interactive-control, and MetricColor tests for app/."""

from __future__ import annotations

import ast
import html
import sys
from pathlib import Path

import pytest
from streamlit.proto import Metric_pb2
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = REPO_ROOT / "app"
APP_PAGES = [
    APP_DIR / "Home.py",
    APP_DIR / "pages" / "1_Daily_and_Uncertainty_Inspector.py",
    APP_DIR / "pages" / "2_Model_Arena_and_Failure_Regimes.py",
    APP_DIR / "pages" / "3_German_Market_Dynamics.py",
    APP_DIR / "pages" / "4_Traders_Post_Mortem_Notes.py",
]

ALLOWED_THIRD_PARTY = {"numpy", "pandas", "plotly", "pyarrow", "streamlit"}
ALLOWED_LOCAL = {"utils"}
ALLOWED_STDLIB = {"__future__", "datetime", "html", "json", "math", "pathlib", "typing"}
ALLOWED_ROOTS = ALLOWED_THIRD_PARTY | ALLOWED_LOCAL | ALLOWED_STDLIB

FORBIDDEN_ROOTS = {
    "de_bess",
    "pyomo",
    "highspy",
    "lightgbm",
    "mlforecast",
    "sklearn",
    "scipy",
    "statsmodels",
    "dotenv",
    "yaml",
    "requests",
    "entsoe",
    "subprocess",
    "importlib",
    "shutil",
    "pickle",
    "urllib",
    "http",
    "socket",
    "os",
    "sys",
}
FORBIDDEN_CALLS = {"__import__", "eval", "exec", "compile", "open"}
HARDCODED_KPI_STRINGS = (
    "56,623",
    "56622.71",
    "59,764",
    "59763.83",
    "94.74%",
    "82,808",
    "79,472",
    "11.42 EUR",
    "9,623",
    "4,681",
)
EXPECTED_FOOTER = (
    "Data: ENTSO-E Transparency Platform (DE-LU). Built with Pyomo, HiGHS, MLForecast & Plotly. MIT License"
)


def _all_app_py_files() -> list[Path]:
    files = sorted(APP_DIR.rglob("*.py"))
    assert len(files) >= 6, f"Expected >= 6 files in app/, found {files}"
    return files


def test_app_ast_strict_5_package_isolation_and_no_dangerous_patterns() -> None:
    home_str = str(Path.home())
    users_prefix = "/Users" + "/"
    for py_file in _all_app_py_files():
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))

        # Forbidden substrings (.env, local home path, hardcoded KPI numbers)
        assert ".env" not in src, f".env reference found in {py_file}"
        assert home_str not in src, f"Local home path found in {py_file}"
        assert users_prefix not in src, f"Local user path prefix found in {py_file}"
        for magic in HARDCODED_KPI_STRINGS:
            assert magic not in src, f"Hardcoded KPI string {magic!r} found in {py_file}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in FORBIDDEN_ROOTS, f"Forbidden import {root!r} in {py_file}"
                    assert root in ALLOWED_ROOTS, f"Unexpected import {root!r} in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, f"Relative import banned in {py_file}"
                assert node.module is not None, f"Empty module in ImportFrom in {py_file}"
                root = node.module.split(".")[0]
                assert root not in FORBIDDEN_ROOTS, f"Forbidden from-import {root!r} in {py_file}"
                assert root in ALLOWED_ROOTS, f"Unexpected from-import {root!r} in {py_file}"
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in FORBIDDEN_CALLS, (
                        f"Forbidden call {node.func.id!r} in {py_file}"
                    )
                elif isinstance(node.func, ast.Attribute):
                    assert node.func.attr not in {"__import__", "import_module", "system", "popen"}, (
                        f"Forbidden method call {node.func.attr!r} in {py_file}"
                    )


def test_utils_security_and_contrast_helpers() -> None:
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    import utils  # noqa: E402

    assert utils.safe_text('<script>alert("x")</script>') == "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;"
    assert utils.escape_plotly_text("<b>Bad</b>") == "&lt;b&gt;Bad&lt;/b&gt;"
    assert utils.safe_color("#0F4C81") == "#0F4C81"
    assert utils.safe_color("red;background:url(x)") == utils.NAVY
    assert utils.safe_https_url("https://transparency.entsoe.eu/") == "https://transparency.entsoe.eu/"
    assert utils.safe_https_url("javascript:alert(1)") == "#"
    assert utils.contrast_text_color("#0F4C81") == "#FFFFFF"
    assert utils.contrast_text_color("#F3F4F6") == utils.TEXT_DARK
    assert utils.contrast_text_color("#ZZZZZZ") == utils.TEXT_DARK
    assert utils.contrast_text_color("0F4C81") == utils.TEXT_DARK
    assert utils._is_valid_hex_color("#E6F6F1") is True
    assert utils._is_valid_hex_color("#ZZZZZZ") is False
    assert utils._is_valid_hex_color("#123") is False
    assert utils.VERBATIM_FOOTER_TEXT == EXPECTED_FOOTER

    from datetime import date, datetime

    utils.st.session_state["_test_dt"] = datetime(2025, 1, 1)
    assert utils.validate_session_date("_test_dt", date(2025, 1, 1), date(2025, 12, 31), date(2025, 6, 1)) == date(2025, 6, 1)
    del utils.st.session_state["_test_dt"]


@pytest.mark.parametrize("page_path", APP_PAGES, ids=lambda p: p.name)
def test_all_5_pages_render_cleanly_with_banner_and_verbatim_footer(page_path: Path) -> None:
    at = AppTest.from_file(str(page_path), default_timeout=20).run()
    assert len(at.exception) == 0, f"{page_path.name} raised: {at.exception}"
    assert len(at.error) == 0, f"{page_path.name} emitted st.error: {at.error}"

    combined_md = html.unescape("\n".join(m.value for m in at.markdown))
    assert "DA-Only Honesty Disclosure" in combined_md, f"Missing honesty banner on {page_path.name}"
    assert EXPECTED_FOOTER in combined_md, f"Missing verbatim footer on {page_path.name}"
    assert "nan" not in " ".join(m.value.lower() for m in at.metric), f"NaN in metric on {page_path.name}"


def test_home_page_controls_frontier_keys_and_metric_colors() -> None:
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=20).run()
    assert len(at.exception) == 0

    # Baseline realistic (c_deg=20, max_daily_cycles=1.5)
    by_label = {m.label: m for m in at.metric}
    assert by_label["ens_ewa Net Revenue"].value == "56,623 EUR"
    assert by_label["Capture Rate vs PF"].value == "94.74%"
    assert by_label["PF Upper Bound"].value == "59,764 EUR"
    assert by_label["ens_ewa Cycling (EFC)"].value == "390.3 EFC"
    assert by_label["MAE (EUR/MWh)"].value == "11.42"

    # Verify MetricColor semantics:
    # - ens_ewa Cycling (+8.0 vs PF) with delta_color="inverse" => RED (0)
    # - MAE (-16.04 vs naive) with delta_color="inverse" => GREEN (1)
    # - PF Upper Bound with delta_color="off" => GRAY (2)
    # - ens_ewa Net Revenue (-3,141 EUR vs PF) with delta_color="normal" => RED (0)
    assert by_label["ens_ewa Cycling (EFC)"].proto.color == Metric_pb2.Metric.MetricColor.RED
    assert by_label["MAE (EUR/MWh)"].proto.color == Metric_pb2.Metric.MetricColor.GREEN
    assert by_label["PF Upper Bound"].proto.color == Metric_pb2.Metric.MetricColor.GRAY
    assert by_label["ens_ewa Net Revenue"].proto.color == Metric_pb2.Metric.MetricColor.RED

    # Switch frontier controls (exact float64 matching)
    at.selectbox(key="home_c_deg").set_value(0.0).run()
    assert len(at.exception) == 0
    assert {m.label: m for m in at.metric}["ens_ewa Net Revenue"].value == "74,726 EUR"

    at.selectbox(key="home_c_deg").set_value(20.0)
    at.selectbox(key="home_max_cycles").set_value(2.0).run()
    assert len(at.exception) == 0
    assert {m.label: m for m in at.metric}["ens_ewa Net Revenue"].value == "57,834 EUR"

    at.selectbox(key="home_max_cycles").set_value(1.0).run()
    assert len(at.exception) == 0
    assert {m.label: m for m in at.metric}["ens_ewa Net Revenue"].value == "51,764 EUR"

    # Switch regime to Ideal (RTE 90%, c_deg=0)
    at.radio(key="home_regime").set_value("ideal").run()
    assert len(at.exception) == 0
    ideal_metrics = {m.label: m for m in at.metric}
    assert ideal_metrics["ens_ewa Net Revenue"].value == "79,472 EUR"
    assert ideal_metrics["PF Upper Bound"].value == "82,808 EUR"
    assert ideal_metrics["Capture Rate vs PF"].value == "95.97%"


def test_page2_extreme_day_presets_switch_dates_cleanly() -> None:
    at = AppTest.from_file(str(APP_DIR / "pages" / "1_Daily_and_Uncertainty_Inspector.py"), default_timeout=20).run()
    assert len(at.exception) == 0

    seen_dates: set[str] = set()
    for btn_key in ("preset_best", "preset_worst", "preset_neg_pv", "preset_dunkelflaute"):
        at.button(key=btn_key).click().run()
        assert len(at.exception) == 0, f"Preset {btn_key} raised: {at.exception}"
        cur_date = at.date_input(key="inspector_date").value.isoformat()
        seen_dates.add(cur_date)

    assert seen_dates == {"2025-01-20", "2025-12-03", "2025-05-11", "2025-10-14"}

    # Check causal confidence drop on 2025-11-26 via direct date_input selection
    from datetime import date

    at.date_input(key="inspector_date").set_value(date(2025, 11, 26)).run()
    assert len(at.exception) == 0
    assert {m.label: m for m in at.metric}["Causal Confidence"].value == "31.3 / 100"


def test_page3_and_page4_interactive_toggles() -> None:
    # Page 3: DM norm toggle + regime toggle
    at3 = AppTest.from_file(str(APP_DIR / "pages" / "2_Model_Arena_and_Failure_Regimes.py"), default_timeout=20).run()
    assert len(at3.exception) == 0
    md3_real = "\n".join(m.value for m in at3.markdown)
    assert "#4/9 non-oracle net revenue" in md3_real
    at3.radio(key="arena_dm_norm").set_value(2).run()
    assert len(at3.exception) == 0
    assert "norm = 2" in "\n".join(m.value for m in at3.markdown)
    at3.radio(key="arena_regime").set_value("ideal").run()
    assert len(at3.exception) == 0
    md3_ideal = "\n".join(m.value for m in at3.markdown)
    assert "In the ideal regime" in md3_ideal
    assert "79,472" in md3_ideal
    assert "82,808" in md3_ideal
    assert "95.97%" in md3_ideal

    # Page 4: Q4 regime + daily strategy + frontier strategy
    at4 = AppTest.from_file(str(APP_DIR / "pages" / "3_German_Market_Dynamics.py"), default_timeout=20).run()
    assert len(at4.exception) == 0
    m_real = {m.label: m for m in at4.metric}
    assert m_real["PF Upper Bound (92d)"].value == "+1,958 EUR/MW"
    assert m_real["D-1 Lower Bound (92d)"].value == "+934 EUR/MW"

    at4.radio(key="dyn_q4_regime").set_value("ideal").run()
    assert len(at4.exception) == 0
    m_ideal = {m.label: m for m in at4.metric}
    assert m_ideal["PF Upper Bound (92d)"].value == "+2,474 EUR/MW"
    assert any("10/92 days in this slice" in c.value for c in at4.caption)

    at4.radio(key="dyn_q4_daily_strat").set_value("d1_persistence").run()
    assert len(at4.exception) == 0
    assert any("17/92 days in this slice" in c.value for c in at4.caption)

    at4.selectbox(key="dyn_frontier_strat").set_value("perfect_foresight").run()
    assert len(at4.exception) == 0
    # Verify the frontier heatmap spec actually switched to Perfect Foresight
    plotly_payloads = [el.proto.spec for el in at4.get("plotly_chart")]
    assert any("12-Cell Frontier Heatmap: Perfect Foresight" in spec for spec in plotly_payloads)


def test_page5_renders_all_6_postmortem_days_and_honest_notes() -> None:
    at5 = AppTest.from_file(str(APP_DIR / "pages" / "4_Traders_Post_Mortem_Notes.py"), default_timeout=20).run()
    assert len(at5.exception) == 0
    md_text = "\n".join(m.value for m in at5.markdown)
    for dt in ("2025-01-20", "2025-09-08", "2025-07-01", "2025-12-03", "2025-11-26", "2025-09-19"):
        assert dt in md_text, f"Missing post-mortem day {dt} on Page 5"
    assert "CVaR80 Cash vs SOC Note" in md_text
    assert "Low Causal Confidence Flag" in md_text
    assert "31.3" in md_text
    assert "55.8 EUR/MWh" in md_text
    assert "55.9 EUR/MWh" not in md_text
