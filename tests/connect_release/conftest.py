import pytest


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport():
    """These tests are the check that Connect and OCB still read a call the same way: one that is skipped fails."""
    report = yield
    if report.skipped:
        report.outcome, report.longrepr = "failed", f"skipped: {report.longrepr}"
    return report


def pytest_report_header():
    from importlib.metadata import version

    return f"olas-connect {version('olas-connect')} (the released one, from PyPI)"
