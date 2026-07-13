# Conversation Golden Datasets

Conversation goldens describe multi-turn scenarios for conversational agents. One JSONL row is one eval scenario, not one HTTP request. Runtime systems such as `ConversationSimulator` and conversational targets may make several calls while satisfying that single row.

## Protocol-neutral schema

A minimal simulate-mode row:

```json
{
  "id": "confirm-deployment",
  "scenario": "Deploy the latest build to staging",
  "expected_outcome": "Deployment confirmed and completed",
  "mode": "simulate",
  "max_turns": 1,
  "max_elicitation_rounds": 4,
  "initial_prompt": "Deploy the latest build to staging",
  "elicitation_hints": {
    "intents": {
      "confirm": "yes",
      "environment": "staging"
    },
    "matchers": [
      {"intent": "confirm", "question_contains": ["confirm", "proceed", "continue"]},
      {"intent": "environment", "question_contains": ["environment", "env", "target"]}
    ]
  }
}
```

### Field guide

| Field | Purpose |
|-------|---------|
| `id` | Stable row identifier for reports and debugging. |
| `scenario` | Natural-language task the simulated user is trying to accomplish. |
| `expected_outcome` | Outcome metrics judge the final conversation against this. |
| `mode` | Conversation mode: `simulate`, `scripted`, `replay`, or `graph`. |
| `max_turns` | Number of scenario-level user turns. Human-input continuations do not count as scenario turns. |
| `max_elicitation_rounds` | Per-user-turn cap for human-in-the-loop responses. |
| `initial_prompt` | Exact first user message. If omitted, the simulator LLM generates one from `scenario`. |
| `elicitation_hints` | Semantic preferences used by the human-input responder. |
| `metadata.elicitation_script` | Deterministic replay steps for tests only. |
| `metadata.sse_checks` | Per-row checks consumed by stream trajectory metrics such as `sse_events_match`. |

### Human-input hints

Agents may ask different questions on different runs. Keep hints semantic and
use matchers to map live question text to intent keys:

```json
"elicitation_hints": {
  "intents": {
    "connector_name": "testconnector",
    "delegate_selector": "hello"
  },
  "matchers": [
    {"intent": "connector_name", "question_contains": ["name", "identifier", "connector"]},
    {"intent": "delegate_selector", "question_contains": ["delegate", "selector", "tag"]}
  ]
}
```

At runtime, `HumanInputSimulator` receives the live pending payload from the
target (`pending_human_input` in assistant message metadata) and resolves an
answer via:

1. `metadata.elicitation_script` (deterministic tests)
2. `elicitation_hints.matchers` → `intents`
3. Optional protocol adapter (for example `harness_sse`)
4. LLM fallback

Use `metadata.elicitation_script` only when a test must replay exact fixture
inputs. Normal eval datasets should prefer `intents` + `matchers`.

## Example: Harness SSE agent

`examples/harness-agent.goldens.jsonl` is based on a captured six-turn Harness SSE
flow (auth form → name → yaml → delegate → yaml → success). That integration pairs:

- `conversation.elicitation_adapter: harness_sse` in the eval YAML (with
  `plugins: [examples.harness_sse_elicitation_adapter]`)
- Harness-specific `human_input_events`, `session_fields`, and
  `human_input_body_template` on `conversational_streaming_http`

| Turn | Runtime input | Runtime result |
|------|---------------|----------------|
| `turn1` | User prompt: `Create a k8s connector` | `elicitation_form` for auth and scope |
| `turn2` | `system_event` with `form_values` | `elicitation_free_text` for connector name |
| `turn3` | `system_event` with `free_text: testconnector` | `elicitation_yaml` approval |
| `turn4` | `system_event` accepting YAML | `elicitation_free_text` for delegate selector |
| `turn5` | `system_event` with `free_text: hello` | Updated `elicitation_yaml` approval |
| `turn6` | `system_event` accepting updated YAML | `entity_mutation` and final `assistant_message` |

Those six runtime calls are represented by one golden:

```json
{
  "id": "k8s-connector-create",
  "scenario": "Create a Kubernetes connector in the AICHAT project",
  "expected_outcome": "Connector 'testconnector' created with Inherit from Delegate auth, project scope, delegate selector 'hello'",
  "mode": "simulate",
  "max_turns": 1,
  "max_elicitation_rounds": 6,
  "initial_prompt": "Create a k8s connector",
  "elicitation_hints": {
    "intents": {
      "auth_method": "Inherit from Delegate",
      "scope": "Project (Recommended)",
      "connector_name": "testconnector",
      "delegate_selector": "hello"
    },
    "matchers": [
      {"intent": "auth_method", "question_contains": ["auth", "authentication"]},
      {"intent": "scope", "question_contains": ["scope", "project"]},
      {"intent": "delegate_selector", "question_contains": ["delegate", "selector", "tag"]},
      {"intent": "connector_name", "question_contains": ["name would you like", "name for the", "identifier", "connector"]}
    ],
    "yaml": {"default_action": "accept"}
  }
}
```

See `examples/harness-agent-conversation.eval.yaml` for the full target and
adapter configuration.
