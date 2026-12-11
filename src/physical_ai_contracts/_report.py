"""Compatibility exports of the report vocabulary.

The supported import path is :mod:`physical_ai_contracts.reports`; this
private module keeps the historical location working for internal imports.
"""

from .reports import CheckResult, Finding, Status, combine_statuses

__all__ = ["CheckResult", "Finding", "Status", "combine_statuses"]
