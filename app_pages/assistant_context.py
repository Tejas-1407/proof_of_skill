"""Privacy preview of the request context sent to CareerOrchestrator."""

from __future__ import annotations

from typing import Any

from src.agents.orchestrator import build_llm_system_instruction
from src.models.agent import AgentState


def _request_preview(state: AgentState, question: str) -> dict[str, Any]:
    messages = [
        {
            "role": message.role,
            "content": message.content,
            "tool_calls": [
                {
                    "call_id": call.call_id,
                    "name": call.name,
                    "arguments": call.arguments,
                }
                for call in message.tool_calls
            ],
            "tool_name": message.tool_name,
            "tool_call_id": message.tool_call_id,
        }
        for message in state.messages
    ]
    messages.append({"role": "user", "content": question})
    return {
        "system_instruction": build_llm_system_instruction(state),
        "messages": messages,
        "tools": [],
    }
