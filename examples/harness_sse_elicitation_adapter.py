"""Example elicitation adapter for Harness SSE agents.

Loads when listed under ``plugins`` in an eval YAML. Registers
``HarnessSseElicitationAdapter`` for ``conversation.elicitation_adapter:
harness_sse``.

Config::

    plugins:
      - examples.harness_sse_elicitation_adapter

    conversation:
      elicitation_adapter: harness_sse
"""

from __future__ import annotations

from copy import deepcopy

from harness_evals.conversation.golden import ConversationGolden
from harness_evals.conversation.human_input import (
    ElicitationAdapter,
    HumanInputSimulator,
    PendingHumanInput,
    intents,
    resolve_intent,
)
from harness_evals.core.types import Message
from harness_evals.llm.base import BaseLLM
from harness_evals.plugins import register_elicitation_adapter


@register_elicitation_adapter("harness_sse")
class HarnessSseElicitationAdapter(ElicitationAdapter):
    """Build Harness ``system_event`` responses for SSE elicitation payloads."""

    async def respond(
        self,
        pending: PendingHumanInput,
        golden: ConversationGolden,
        history: list[Message],
    ) -> dict:
        payload = pending.payload
        if pending.type == "elicitation_form":
            return self._with_capability_id(self._form_response(payload, golden), pending)
        if pending.type == "elicitation_free_text":
            return self._with_capability_id(self._free_text_response(payload, golden), pending)
        if pending.type == "elicitation_yaml":
            return self._with_capability_id(self._yaml_response(payload, golden), pending)
        raise ValueError(f"Unsupported Harness elicitation type {pending.type!r}")

    def post_process(self, response: dict, pending: PendingHumanInput) -> dict:
        return self._with_capability_id(response, pending)

    def _form_response(self, payload: dict, golden: ConversationGolden) -> dict:
        form_values: dict[str, str] = {}
        intent_values = intents(golden)
        for field in (payload.get("content") or {}).get("fields") or []:
            if not isinstance(field, dict):
                continue
            label = str(field.get("label") or field.get("key") or "")
            intent = resolve_intent(label, golden)
            desired = intent_values.get(intent or "", "")
            if desired:
                form_values[label] = _select_option(field.get("options") or [], desired)
            elif field.get("options"):
                first = field["options"][0]
                form_values[label] = str(first.get("value") or first.get("label") or "")
        return {
            "event_type": "action_completed",
            "result": {
                "success": True,
                "action_id": "respond",
                "form_values": form_values,
            },
        }

    def _free_text_response(self, payload: dict, golden: ConversationGolden) -> dict:
        question = str((payload.get("content") or {}).get("question") or payload.get("title") or "")
        intent = resolve_intent(question, golden)
        free_text = intents(golden).get(intent or "", "")
        return {
            "event_type": "action_completed",
            "result": {
                "success": True,
                "action_id": "respond",
                "free_text": free_text,
            },
        }

    def _yaml_response(self, payload: dict, golden: ConversationGolden) -> dict:
        hints = golden.elicitation_hints or {}
        action_id = str((hints.get("yaml") or {}).get("default_action") or "accept")
        content = payload.get("content") or {}
        entity_info = payload.get("entity_info") or {}
        result = {
            "success": True,
            "action_id": action_id,
            "yaml": content.get("yaml", ""),
            "entity_type": payload.get("entity_type") or entity_info.get("entity_type"),
            "entity_info": entity_info,
            "request_action": payload.get("request_action") or entity_info.get("request_action"),
            "tool_input": payload.get("tool_input"),
        }
        return {
            "event_type": "action_completed",
            "result": {k: v for k, v in result.items() if v is not None},
        }

    @staticmethod
    def _with_capability_id(system_event: dict, pending: PendingHumanInput) -> dict:
        result = deepcopy(system_event)
        result["event_type"] = result.get("event_type", "action_completed")
        correlation_id = pending.correlation_id or pending.payload.get("review_id")
        if correlation_id is not None:
            result["capability_id"] = correlation_id
        return result


class ElicitationSimulator(HumanInputSimulator):
    """Backward-compatible alias for Harness SSE human-input simulation."""

    def __init__(self, llm: BaseLLM | None = None) -> None:
        super().__init__(llm, adapter=HarnessSseElicitationAdapter())

    async def generate_system_event(
        self,
        elicitation: dict,
        golden: ConversationGolden,
        history: list[Message],
    ) -> dict:
        return await self.respond(elicitation, golden, history)


def _select_option(options: list, desired: str) -> str:
    desired_lower = desired.lower()
    for option in options:
        if not isinstance(option, dict):
            continue
        value = str(option.get("value") or "")
        label = str(option.get("label") or "")
        if desired_lower in value.lower() or desired_lower in label.lower():
            return value or label
    return desired
