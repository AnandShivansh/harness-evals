"""Tests for HarnessSseElicitationAdapter."""

import pytest
from examples.harness_sse_elicitation_adapter import HarnessSseElicitationAdapter

from harness_evals.conversation import ConversationGolden
from harness_evals.conversation.human_input import PendingHumanInput
from harness_evals.llm.base import BaseLLM


def _golden() -> ConversationGolden:
    return ConversationGolden(
        scenario="Create a k8s connector",
        expected_outcome="Connector testconnector created",
        elicitation_hints={
            "intents": {
                "auth_method": "Inherit from Delegate",
                "scope": "Project (Recommended)",
                "project_id": "AICHAT",
                "connector_name": "testconnector",
                "delegate_selector": "hello",
            },
            "matchers": [
                {"intent": "auth_method", "question_contains": ["auth", "authentication"]},
                {"intent": "project_id", "question_contains": ["which project", "project in the", "project should"]},
                {"intent": "scope", "question_contains": ["what scope", "at what scope", "scope should"]},
                {"intent": "delegate_selector", "question_contains": ["delegate", "selector", "tag"]},
                {
                    "intent": "connector_name",
                    "question_contains": ["name would you like", "name for the", "identifier"],
                },
            ],
            "yaml": {"default_action": "accept"},
        },
    )


@pytest.mark.unit
async def test_form_elicitation_uses_live_labels_and_hint_values():
    pending = PendingHumanInput.from_metadata(
        {
            "type": "elicitation_form",
            "payload": {
                "review_id": "ask-form",
                "content": {
                    "fields": [
                        {
                            "label": "Which authentication method should be used for the Kubernetes connector?",
                            "options": [
                                {"label": "Inherit from Delegate", "value": "Inherit from Delegate"},
                                {"label": "Service Account Token", "value": "Service Account Token"},
                            ],
                        },
                        {
                            "label": "What scope should this connector be created at?",
                            "options": [
                                {"label": "Project (Recommended)", "value": "Project (Recommended)"},
                                {"label": "Account", "value": "Account"},
                            ],
                        },
                    ]
                },
            },
        }
    )

    result = await HarnessSseElicitationAdapter().respond(pending, _golden(), [])

    assert result["capability_id"] == "ask-form"
    assert result["result"]["action_id"] == "respond"
    assert result["result"]["form_values"] == {
        "Which authentication method should be used for the Kubernetes connector?": "Inherit from Delegate",
        "What scope should this connector be created at?": "Project (Recommended)",
    }


@pytest.mark.unit
async def test_free_text_elicitation_maps_question_to_intent():
    pending = PendingHumanInput.from_metadata(
        {
            "type": "elicitation_free_text",
            "payload": {
                "review_id": "ask-name",
                "content": {"question": "What name would you like for the Kubernetes connector?"},
            },
        }
    )

    result = await HarnessSseElicitationAdapter().respond(pending, _golden(), [])

    assert result["capability_id"] == "ask-name"
    assert result["result"] == {"success": True, "action_id": "respond", "free_text": "testconnector"}


@pytest.mark.unit
async def test_select_elicitation_maps_question_to_intent():
    pending = PendingHumanInput.from_metadata(
        {
            "type": "elicitation_select",
            "payload": {
                "review_id": "ask-delegate",
                "title": "Select a delegate selector tag",
                "content": {
                    "question": "Which delegate selector tag should be used for this connector?",
                    "options": [
                        {"label": "hello", "value": "hello"},
                        {"label": "prod-delegate", "value": "prod-delegate"},
                    ],
                },
            },
        }
    )

    result = await HarnessSseElicitationAdapter().respond(pending, _golden(), [])

    assert result["capability_id"] == "ask-delegate"
    assert result["result"]["action_id"] == "respond"
    assert result["result"]["selected_value"] == "hello"
    assert result["result"]["form_values"] == {
        "Which delegate selector tag should be used for this connector?": "hello"
    }


@pytest.mark.unit
async def test_project_question_maps_to_project_id_not_scope():
    pending = PendingHumanInput.from_metadata(
        {
            "type": "elicitation_select",
            "payload": {
                "review_id": "ask-project",
                "content": {
                    "question": "Which project in the 'AI_Devops' org should the connector be created in?",
                    "options": [
                        {"label": "AICHAT", "value": "AICHAT"},
                        {"label": "Project", "value": "Project"},
                    ],
                },
            },
        }
    )

    result = await HarnessSseElicitationAdapter().respond(pending, _golden(), [])

    assert result["capability_id"] == "ask-project"
    assert result["result"]["selected_value"] == "AICHAT"
    assert result["result"]["form_values"] == {
        "Which project in the 'AI_Devops' org should the connector be created in?": "AICHAT"
    }


@pytest.mark.unit
async def test_adapter_accepts_yaml_without_elicitation_hints():
    yaml_text = "connector:\n  identifier: testconnector\n"
    pending = PendingHumanInput.from_metadata(
        {
            "type": "elicitation_yaml",
            "payload": {
                "review_id": "rev-yaml",
                "content": {"yaml": yaml_text, "language": "yaml"},
                "entity_info": {"entity_type": "connector", "request_action": "CREATE_CONNECTOR"},
                "tool_input": {"resource_type": "connector"},
            },
        }
    )
    golden = ConversationGolden(
        scenario="Create a Kubernetes connector named testconnector",
        expected_outcome="Connector testconnector created",
        context=["Org: AI_Devops, Project: AICHAT"],
    )

    result = await HarnessSseElicitationAdapter().respond(pending, golden, [])

    assert result["capability_id"] == "rev-yaml"
    assert result["result"]["action_id"] == "accept"
    assert result["result"]["yaml"] == yaml_text


@pytest.mark.unit
async def test_adapter_uses_llm_for_select_without_elicitation_hints():
    class ScriptedLLM(BaseLLM):
        async def generate(self, prompt: str, **kwargs) -> str:
            return ""

        async def generate_json(self, prompt: str, schema: dict, **kwargs) -> dict:
            return {
                "result": {
                    "success": True,
                    "action_id": "respond",
                    "selected_value": "Account",
                }
            }

    golden = ConversationGolden(
        scenario="Create a Kubernetes service named testservice at account scope",
        expected_outcome="Service testservice created at account scope",
        context=["Create the service at Account scope, not project scope"],
    )
    pending = PendingHumanInput.from_metadata(
        {
            "type": "elicitation_select",
            "payload": {
                "review_id": "ask-scope",
                "title": "Service scope",
                "content": {
                    "question": "What scope should this service be created at?",
                    "options": [
                        {"label": "Project (Recommended)", "value": "Project (Recommended)"},
                        {"label": "Account", "value": "Account"},
                    ],
                },
            },
        }
    )

    adapter = HarnessSseElicitationAdapter()
    adapter.llm = ScriptedLLM()
    result = await adapter.respond(pending, golden, [])

    assert result["capability_id"] == "ask-scope"
    assert result["result"]["selected_value"] == "Account"
    assert result["result"]["form_values"] == {
        "What scope should this service be created at?": "Account",
    }


@pytest.mark.unit
async def test_adapter_uses_llm_when_elicitation_hints_are_omitted():
    class ScriptedLLM(BaseLLM):
        async def generate(self, prompt: str, **kwargs) -> str:
            return ""

        async def generate_json(self, prompt: str, schema: dict, **kwargs) -> dict:
            return {
                "result": {
                    "success": True,
                    "action_id": "respond",
                    "form_values": [{"label": "Connector name", "value": "testconnector"}],
                }
            }

    golden = ConversationGolden(
        scenario="Create a Kubernetes connector named testconnector",
        expected_outcome="Connector testconnector created",
        context=["Org: AI_Devops, Project: AICHAT"],
    )
    pending = PendingHumanInput.from_metadata(
        {
            "type": "elicitation_form",
            "payload": {
                "review_id": "ask-form",
                "content": {
                    "fields": [
                        {
                            "label": "Connector name",
                            "options": [
                                {"label": "testconnector", "value": "testconnector"},
                            ],
                        }
                    ]
                },
            },
        }
    )

    adapter = HarnessSseElicitationAdapter()
    adapter.llm = ScriptedLLM()
    result = await adapter.respond(pending, golden, [])

    assert result["capability_id"] == "ask-form"
    assert result["result"]["form_values"] == {"Connector name": "testconnector"}


@pytest.mark.unit
async def test_yaml_elicitation_accepts_and_echoes_payload():
    yaml_text = "connector:\n  identifier: testconnector\n"
    pending = PendingHumanInput.from_metadata(
        {
            "type": "elicitation_yaml",
            "payload": {
                "review_id": "rev-yaml",
                "content": {"yaml": yaml_text, "language": "yaml"},
                "entity_info": {"entity_type": "connector", "request_action": "CREATE_CONNECTOR"},
                "tool_input": {"resource_type": "connector"},
            },
        }
    )

    result = await HarnessSseElicitationAdapter().respond(pending, _golden(), [])

    assert result["capability_id"] == "rev-yaml"
    assert result["result"]["action_id"] == "accept"
    assert result["result"]["yaml"] == yaml_text
    assert result["result"]["entity_type"] == "connector"
    assert result["result"]["request_action"] == "CREATE_CONNECTOR"
    assert result["result"]["tool_input"] == {"resource_type": "connector"}


@pytest.mark.unit
async def test_scripted_response_takes_precedence():
    golden = ConversationGolden(
        scenario="Create a k8s connector",
        expected_outcome="Connector created",
        metadata={
            "elicitation_script": [
                {
                    "trigger": "elicitation_free_text",
                    "match_question_contains": "delegate",
                    "system_event": {
                        "event_type": "action_completed",
                        "result": {"success": True, "action_id": "respond", "free_text": "scripted"},
                    },
                }
            ]
        },
    )
    pending = PendingHumanInput.from_metadata(
        {
            "type": "elicitation_free_text",
            "payload": {"review_id": "ask-delegate", "content": {"question": "Delegate selector?"}},
        }
    )

    from harness_evals.conversation.human_input import HumanInputSimulator

    result = await HumanInputSimulator(adapter=HarnessSseElicitationAdapter()).respond(pending, golden, [])

    assert result["capability_id"] == "ask-delegate"
    assert result["result"]["free_text"] == "scripted"
