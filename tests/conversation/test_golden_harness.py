"""Tests for the Harness-agent conversation golden example."""

from pathlib import Path

import pytest

from harness_evals.conversation import ConversationMode, load_conversation_dataset


@pytest.mark.unit
def test_harness_agent_golden_loads():
    path = Path("examples/harness-agent.goldens.jsonl")
    goldens = load_conversation_dataset(path)

    assert len(goldens) == 1
    golden = goldens[0]

    assert golden.id == "k8s-connector-create"
    assert golden.mode == ConversationMode.SIMULATE
    assert golden.max_turns == 1
    assert golden.max_elicitation_rounds == 6
    assert golden.initial_prompt == "Create a k8s connector"


@pytest.mark.unit
def test_harness_agent_golden_matches_turn_fixtures():
    golden = load_conversation_dataset("examples/harness-agent.goldens.jsonl")[0]
    intents = golden.elicitation_hints["intents"]

    assert intents["auth_method"] == "Inherit from Delegate"
    assert intents["scope"] == "Project (Recommended)"
    assert intents["connector_name"] == "testconnector"
    assert intents["delegate_selector"] == "hello"
    assert golden.elicitation_hints["yaml"]["default_action"] == "accept"
    assert golden.metadata["reference_fixture"] == "DATA/turn1-turn6"


@pytest.mark.unit
def test_harness_agent_golden_has_outcome_checks():
    golden = load_conversation_dataset("examples/harness-agent.goldens.jsonl")[0]
    checks = golden.metadata["sse_checks"]

    assert {"event": "elicitation_form", "exists": True} in checks
    assert {"event": "elicitation_yaml", "exists": True} in checks
    assert {"event": "entity_mutation", "path": "$.resource_type", "equals": "connector"} in checks
    assert {"event": "entity_mutation", "path": "$.identifier", "equals": "testconnector"} in checks
    assert {"event": "assistant_message", "exists": True} in checks
