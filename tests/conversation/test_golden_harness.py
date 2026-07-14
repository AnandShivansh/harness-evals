"""Tests for the Harness-agent conversation golden example."""

from pathlib import Path

import pytest

from harness_evals.conversation import ConversationMode, load_conversation_dataset


@pytest.fixture(autouse=True)
def harness_agent_env(monkeypatch):
    monkeypatch.setenv("HARNESS_ORG", "AI_Devops")
    monkeypatch.setenv("HARNESS_PROJECT", "AICHAT")


def _golden_by_id(golden_id: str):
    goldens = load_conversation_dataset("examples/harness-agent.goldens.jsonl")
    return next(golden for golden in goldens if golden.id == golden_id)


@pytest.mark.unit
def test_harness_agent_golden_loads():
    path = Path("examples/harness-agent.goldens.jsonl")
    goldens = load_conversation_dataset(path)

    assert len(goldens) == 3
    assert {golden.id for golden in goldens} == {
        "k8s-connector-create",
        "k8s-pipeline-create",
        "k8s-service-account-create",
    }

    golden = _golden_by_id("k8s-connector-create")
    assert golden.id == "k8s-connector-create"
    assert golden.mode == ConversationMode.SIMULATE
    assert golden.max_turns == 1
    assert golden.max_elicitation_rounds == 6
    assert golden.initial_prompt == "Create a k8s connector named testconnector"


@pytest.mark.unit
def test_harness_agent_new_goldens_load():
    pipeline = _golden_by_id("k8s-pipeline-create")
    service = _golden_by_id("k8s-service-account-create")

    assert pipeline.mode == ConversationMode.SIMULATE
    assert pipeline.max_turns == 1
    assert pipeline.max_elicitation_rounds == 8
    assert pipeline.initial_prompt == "Create a k8s deployment pipeline named testk8spipeline"

    assert service.mode == ConversationMode.SIMULATE
    assert service.max_turns == 1
    assert service.max_elicitation_rounds == 6
    assert service.initial_prompt == "Create a Kubernetes service at account scope named testservice"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("golden_id", "resource_type", "identifier_check", "has_form"),
    [
        ("k8s-connector-create", "connector", {"equals": "testconnector"}, True),
        ("k8s-pipeline-create", "pipeline_v1", {"equals": "testk8spipeline"}, False),
        ("k8s-service-account-create", "service", {"contains": "testservice"}, False),
    ],
)
def test_harness_agent_goldens_have_outcome_checks(golden_id, resource_type, identifier_check, has_form):
    golden = _golden_by_id(golden_id)
    checks = golden.metadata["sse_checks"]

    if has_form:
        assert {"event": "elicitation_form", "exists": True} in checks
    assert {"event": "elicitation_yaml", "exists": True} in checks
    assert {"event": "entity_mutation", "path": "$.resource_type", "equals": resource_type} in checks
    assert {"event": "entity_mutation", "path": "$.identifier", **identifier_check} in checks
    assert {"event": "assistant_message", "exists": True} in checks


@pytest.mark.unit
@pytest.mark.parametrize(
    ("golden_id", "intent_key", "intent_value"),
    [
        ("k8s-connector-create", "connector_identifier", "testconnector"),
        ("k8s-pipeline-create", "pipeline_version", "v1"),
        ("k8s-service-account-create", "service_identifier", "testservice"),
    ],
)
def test_harness_agent_goldens_have_deterministic_elicitation_hints(golden_id, intent_key, intent_value):
    golden = _golden_by_id(golden_id)

    assert golden.elicitation_hints["intents"][intent_key] == intent_value
    assert golden.elicitation_hints["yaml"]["default_action"] == "accept"
    assert golden.elicitation_hints["matchers"]
