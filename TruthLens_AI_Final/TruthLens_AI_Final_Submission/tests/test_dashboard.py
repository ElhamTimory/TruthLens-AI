"""Lightweight Stage 10 ethical dashboard tests without network/model downloads.

Why AST extraction? Importing app.py normally downloads two AI models. These tests
compile just the dashboard logic, keeping them fast and suitable for CI.
"""
import ast
import html
import re
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd


def load_dashboard_functions():
    source = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    wanted = {"claim_fact_type", "_safe_text", "_human_verification_steps", "build_ethical_dashboard"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    assert {f.name for f in functions} == wanted
    module = ast.Module(body=functions, type_ignores=[])
    env = {"re": re, "html": html, "urlparse": urlparse, "_EVENT_WORDS":
           ("open", "closed", "close", "canceled", "cancelled", "approved", "announced", "finished", "completed")}
    exec(compile(ast.fix_missing_locations(module), "<dashboard-only>", "exec"), env)
    return env


def make_row(label, publisher="Fictional publisher", decision="Compare", text="Evidence text"):
    return {
        "Publisher": publisher,
        "Source URL": "",
        "Date / date type": "Not provided",
        "Selected evidence sentence": text,
        "Relevance decision": decision,
        "NLI text relationship": label,
    }


def test_conflicting_evidence():
    fun = load_dashboard_functions()["build_ethical_dashboard"]
    rows = pd.DataFrame([make_row("Entailment"), make_row("Contradiction")])
    report = fun("The Riverside Museum is open on Mondays.", "Paste evidence", rows)
    assert "Conflicting text evidence" in report
    assert "not authenticated" in report.lower()
    assert "Do not choose a winner" in report


def test_contradiction():
    fun = load_dashboard_functions()["build_ethical_dashboard"]
    rows = pd.DataFrame([make_row("Contradiction")])
    report = fun("The Riverside Museum is open on Mondays.", "Paste evidence", rows)
    assert "Contradicted by selected text" in report
    assert "human" in report.lower()


def test_no_evidence_is_not_false():
    fun = load_dashboard_functions()["build_ethical_dashboard"]
    report = fun("The Riverside Museum has ten computers.", "Paste evidence", pd.DataFrame())
    assert "Insufficient automatically comparable evidence" in report
    assert "Lack of evidence is not proof" in report


def test_review_results_do_not_change_automatic_verdict():
    fun = load_dashboard_functions()["build_ethical_dashboard"]
    rows = pd.DataFrame([make_row("Entailment"), make_row("Contradiction", decision="Review")])
    report = fun("The Riverside Museum is open on Mondays.", "Paste evidence", rows)
    assert "Supported by selected text" in report
    assert "Conflicting text evidence" not in report
    assert "require human review" in report


def test_escaping_untrusted_publisher():
    fun = load_dashboard_functions()["build_ethical_dashboard"]
    rows = pd.DataFrame([make_row("Entailment", publisher="<script>alert('x')</script>")])
    report = fun("The Riverside Museum is open on Mondays.", "Paste evidence", rows)
    assert "<script>" not in report
    assert "&lt;script&gt;" in report
