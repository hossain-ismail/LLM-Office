"""Tools the LLM can ask us to run (function calling).

The model never runs code. It sees each tool's JSON description, may answer with a request like
calculate_expense_approval(amount=30000), and our code runs the function and sends the result back.
Rules that need exact arithmetic or several conditions are safer in code than in a 4B model's reasoning.
"""
import json
from collections.abc import Callable

from rag.llm import ToolCall

POLICY_SOURCE = "expense_reimbursement_policy.pdf"
CFO_THRESHOLD = 25_000  # BDT; section 3 of the policy: "Any single claim above BDT 25,000 also needs ... the CFO"


def calculate_expense_approval(amount: float | str) -> dict:
    """Approvers for one expense claim, from section 3 of the expense policy.

    The amount alone cannot tell whether an item is above its category limit (5 hotel nights at
    BDT 6,000 are 30,000 and all within the limit), so the department head is reported as conditional.
    """
    amount = float(str(amount).replace(",", ""))  # the model may send "30,000"
    if amount <= 0:
        return {"error": "The amount must be a positive number of BDT."}
    cfo = amount > CFO_THRESHOLD
    approvers = ["team lead"] + (["CFO"] if cfo else [])
    cfo_rule = f"the CFO is needed because it is above BDT {CFO_THRESHOLD:,}" if cfo else \
        f"the CFO is not needed, because only claims above BDT {CFO_THRESHOLD:,} need the CFO"
    return {
        "approvers": approvers,
        # A finished sentence: the 4B model restates it reliably, but re-derives (and gets wrong) raw fields.
        "conclusion": f"A claim of BDT {amount:,.0f} must be approved by the {' and the '.join(approvers)}; "
        f"{cfo_rule}. The department head must also approve if any expense in the claim is above its "
        f"category limit.",
        "source": POLICY_SOURCE,
    }


FUNCTIONS: dict[str, Callable[..., dict]] = {"calculate_expense_approval": calculate_expense_approval}

# What the model sees. The description says when to use the tool, so the model leaves it alone otherwise.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate_expense_approval",
            "description": "Find who must approve an expense reimbursement claim of a given amount, "
            "according to the Nodi Tech expense policy. Use it only when the user asks who approves "
            "a claim and gives an amount.",
            "parameters": {
                "type": "object",
                "properties": {"amount": {"type": "number", "description": "The claim amount in BDT"}},
                "required": ["amount"],
            },
        },
    }
]


def run_tool(name: str, arguments: dict) -> str:
    """Run a tool the model asked for and return its result as JSON text for the next prompt.
    Model output is untrusted: an unknown tool or bad arguments give an error result, not a crash."""
    function = FUNCTIONS.get(name)
    if function is None:
        return json.dumps({"error": f"Unknown tool: {name}"})
    try:
        return json.dumps(function(**arguments))
    except (TypeError, ValueError):
        return json.dumps({"error": f"Invalid arguments for {name}: {arguments}"})


def tool_messages(calls: list[ToolCall]) -> list[dict]:
    """The model's tool requests and our results, in the chat format the model was trained on.
    They go after the question, so the answer is written with the results in view."""
    if not calls:
        return []
    request = {"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": c.name, "arguments": c.arguments}} for c in calls]}
    return [request, *({"role": "tool", "tool_name": c.name, "content": run_tool(c.name, c.arguments)} for c in calls)]
