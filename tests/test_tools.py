import json

from rag.tools import FUNCTIONS, POLICY_SOURCE, TOOLS, calculate_expense_approval, run_tool


def test_cfo_is_needed_only_strictly_above_25000():
    assert calculate_expense_approval(30_000)["approvers"] == ["team lead", "CFO"]
    assert calculate_expense_approval(25_000)["approvers"] == ["team lead"]
    assert calculate_expense_approval(1_200)["approvers"] == ["team lead"]


def test_conclusion_states_who_approves_and_who_does_not():
    result = calculate_expense_approval(25_000)
    assert result["conclusion"].startswith("A claim of BDT 25,000 must be approved by the team lead;")
    assert "CFO is not needed" in result["conclusion"] and "department head must also approve if" in result["conclusion"]
    assert "CFO is needed" in calculate_expense_approval(30_000)["conclusion"]
    assert result["source"] == POLICY_SOURCE


def test_run_tool_accepts_formatted_amounts_and_rejects_bad_input():
    assert json.loads(run_tool("calculate_expense_approval", {"amount": "30,000"}))["approvers"] == ["team lead", "CFO"]
    assert "error" in json.loads(run_tool("calculate_expense_approval", {"amount": -5}))
    assert "error" in json.loads(run_tool("calculate_expense_approval", {"amount": "a lot"}))
    assert "error" in json.loads(run_tool("calculate_expense_approval", {}))
    assert "error" in json.loads(run_tool("delete_everything", {}))


def test_every_described_tool_has_a_function():
    assert {tool["function"]["name"] for tool in TOOLS} == set(FUNCTIONS)
