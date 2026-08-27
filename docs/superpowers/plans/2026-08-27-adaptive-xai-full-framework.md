# Adaptive XAI Full Framework Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Evolve the current credit-risk finance explanation slice into a fail-closed, local-deployment adaptive-XAI research framework with a user-selectable local Ollama or cloud Gemini explanation provider, then add a separately specified healthcare domain.

**Architecture:** Keep a Python modular monolith. Prediction, XAI, evidence validation, routing, generation, verification, criticism, feedback, and persistence are internal modules with typed boundaries. The LLM is only an evidence-grounded renderer: it cannot choose a prediction, evidence, domain, or safety policy; every output passes deterministic fidelity and critic checks before display.

**Tech Stack:** Python 3.12+, FastAPI, Pydantic v2, scikit-learn, SHAP, LangGraph, Streamlit, Plotly, Ollama, optional Google GenAI SDK, PostgreSQL, SQLAlchemy, Alembic, pytest, HTTPX, Ruff, mypy.

**Spec:** `C:\Users\kowsh\Downloads\adaptive-xai-implementation-blueprint.md`

## Current Baseline

The completed vertical slice provides one German Credit tabular domain, a local Random Forest, TreeSHAP, validated evidence, deterministic novice/intermediate/expert explanations, a claim-level fidelity check, FastAPI, Streamlit, and automated tests. It intentionally does **not** yet include orchestration, logical agents, an LLM provider, a critic loop, persistence, feedback, refinement, evaluation, or more domains. Git commit `edf42d2` establishes the repository, but the implementation files still need a deliberate baseline commit before feature work begins.

## Global Constraints

- Keep the current application educational; it must never make a real lending decision or claim real-world causal truth.
- Preserve the fail-closed rule: no LLM-generated explanation text is returned when evidence, fidelity, or criticism fails.
- Treat local and cloud generation as approved modes, not arbitrary user-entered model names or provider URLs.
- Deployment remains local for this stage. Ollama and PostgreSQL are already available on the host; do not install or containerize replacements unless the user requests it.
- Local mode sends evidence only to `http://127.0.0.1:11434`; cloud mode requires an explicit acknowledgement in the UI before data is sent to Gemini.
- Keep API keys server-side in environment configuration; never send a key to Streamlit, a browser, a response payload, logs, or source control.
- Initial active LLM provider: cloud `gemini-2.5-pro`, configured with a backend-only key supplied later by the user. The Ollama adapter and local-model UI choice are deferred until a local model has passed the same compatibility and safety evaluation.
- Use JSON-schema/Pydantic structured generation, then independently validate semantics against `ValidatedEvidence`.
- Permit at most three total generation attempts: the initial attempt plus two corrective retries. After the third failed attempt, return the existing deterministic explanation with an explicit fallback status.
- Until a detailed privacy/retention policy is agreed, persist no raw applicant or patient feature values by default. Store only non-sensitive trace metadata needed for research evaluation.
- Finance is the first selected domain, initially represented by the current educational German Credit use case. Healthcare is the second selected domain but has no approved prediction task, dataset, or safety policy yet. Do not implement the healthcare agent until those details are agreed.
- No third domain is selected. If the project expands to one, it requires a user-approved prediction task, public/approved dataset, safety policy, and a separate onboarding plan before implementation.
- Do not stage, commit, reset, or delete work as part of this plan unless the user explicitly requests that Git action.

---

## Target Request Flow

```text
User input + selected domain + explanation level + provider mode
    -> User-context manager (preferences, expertise, consent)
    -> Orchestrator
    -> Domain and intent router
    -> Domain agent (model, schema, policies, XAI selection)
    -> Prediction + XAI adapter
    -> ValidatedEvidence
    -> ExplanationPlan
    -> Local Ollama OR cloud Gemini structured generation
    -> Fidelity verifier
    -> Domain/quality critic
    -> approved explanation, corrective retry, or deterministic fallback
    -> consent-aware trace, user refinement, and optional feedback
```

### Task 1: Extend typed contracts and configuration

**Files:**
- Modify: `app/schemas/explanation.py`
- Modify: `app/core/config.py`
- Create: `app/schemas/workflow.py`
- Create: `app/core/provider_config.py`
- Create: `tests/test_workflow_contracts.py`
- Modify: `pyproject.toml`

**Interfaces:**
- Produces: `FeatureValue`, `ProviderMode`, `ProviderSelection`, `UserContext`, `RefinementRequest`, `DomainPolicy`, `RoutingDecision`, `ExplanationPlan`, `CriticResult`, `GenerationAttempt`, and `WorkflowState`.
- Consumed by: provider adapters, graph orchestration, persistence, API, and Streamlit.

- [ ] **Step 1: Write failing contract tests**

```python
def test_cloud_provider_requires_consent() -> None:
    with pytest.raises(ValidationError):
        ProviderSelection(mode="cloud", consent_given=False)


def test_explanation_plan_rejects_unpermitted_evidence_id() -> None:
    with pytest.raises(ValidationError):
        ExplanationPlan(
            level="novice",
            permitted_evidence_ids=[],
            required_disclosures=["Educational demonstration"],
        )
```

- [ ] **Step 2: Run `pytest tests/test_workflow_contracts.py -v`**

Expected: FAIL because the new contracts do not exist.

- [ ] **Step 3: Define the contracts and settings**

```python
class ProviderMode(str, Enum):
    LOCAL = "local"
    CLOUD = "cloud"
    DETERMINISTIC = "deterministic"


class ProviderSelection(BaseModel):
    mode: ProviderMode
    consent_given: bool = False

    @model_validator(mode="after")
    def require_cloud_consent(self) -> "ProviderSelection":
        if self.mode is ProviderMode.CLOUD and not self.consent_given:
            raise ValueError("Cloud generation requires explicit consent")
        return self


FeatureValue = str | int | float


class DomainPolicy(BaseModel):
    domain_id: str
    required_disclosures: list[str]
    prohibited_claim_patterns: list[str]


class RoutingDecision(BaseModel):
    domain_id: str | None
    confidence: float = Field(ge=0.0, le=1.0)
    requires_clarification: bool


class UserContext(BaseModel):
    explanation_level: ExplanationLevel
    intent: Literal["initial", "simplify", "expand", "focus", "follow_up"]
    cloud_consent_given: bool = False


class RefinementRequest(BaseModel):
    trace_id: str
    action: Literal["simplify", "expand", "focus", "change_level"]
    focus_evidence_id: str | None = None
```

Extend `ExplanationRequest` with `domain_id: str`, `provider: ProviderSelection`, and the existing feature/level fields. Extend `ExplanationResponse` with selected provider/model IDs, `generation_attempts`, critic result, and a `deterministic_fallback` status. Add settings for configured provider choices, a two-retry limit, the loopback Ollama base URL, and an optional Gemini model/key. Read secrets from environment variables only.

- [ ] **Step 4: Run contract and static checks**

Run: `pytest tests/test_workflow_contracts.py -v`, `ruff check app tests`, and `mypy app`.
Expected: all exit with code 0.

### Task 2: Make the current credit-risk module a domain agent

**Files:**
- Create: `app/agents/domain/base.py`
- Create: `app/agents/domain/credit_risk.py`
- Create: `app/agents/registry.py`
- Create: `app/xai/selector.py`
- Modify: `app/workflow/service.py`
- Create: `tests/test_domain_registry.py`
- Create: `tests/test_xai_selector.py`

**Interfaces:**
- Consumes: the existing predictor, TreeSHAP adapter, German Credit feature metadata, and evidence validator.
- Produces: `DomainAgent.predict_and_validate(features) -> ValidatedEvidence`, `DomainRegistry.get(domain_id) -> DomainAgent`, and `XaiSelector.select(model_metadata, modality, intent) -> Explainer`.
- Consumed by: router and LangGraph orchestration.

- [ ] **Step 1: Write failing registry tests**

```python
def test_credit_risk_agent_is_registered() -> None:
    registry = DomainRegistry([CreditRiskDomainAgent.from_settings(Settings.default())])

    assert registry.get("credit_risk").domain_id == "credit_risk"


def test_unknown_domain_is_rejected() -> None:
    registry = DomainRegistry([])

    with pytest.raises(UnknownDomainError):
        registry.get("unknown")


def test_tabular_tree_model_selects_tree_shap() -> None:
    explainer = XaiSelector().select(model_type="tree", modality="tabular", intent="initial")

    assert isinstance(explainer, TreeShapExplainer)
```

- [ ] **Step 2: Run `pytest tests/test_domain_registry.py -v`**

Expected: FAIL because the registry and domain agent do not exist.

- [ ] **Step 3: Introduce the protocol without duplicating ML code**

```python
class DomainAgent(Protocol):
    domain_id: str

    def validate_request(self, features: Mapping[str, FeatureValue]) -> None: ...

    def predict_and_validate(
        self, features: Mapping[str, FeatureValue]
    ) -> ValidatedEvidence: ...

    def explanation_policies(self) -> DomainPolicy: ...
```

`CreditRiskDomainAgent` must call the existing `CreditRiskPredictor`, `XaiSelector`, `TreeShapExplainer`, and `validate_evidence`; it must not reimplement prediction or SHAP calculation. The selector returns TreeSHAP for the current tree/tabular model and rejects unsupported modality/model combinations with a typed unavailable result.

- [ ] **Step 4: Run focused and existing regression tests**

Run: `pytest tests/test_domain_registry.py tests/test_xai_selector.py tests/test_prediction_and_xai.py tests/test_end_to_end.py -v`.
Expected: the credit-risk request still returns real validated TreeSHAP evidence.

### Task 3: Add routing and graph orchestration

**Files:**
- Add dependency: `langgraph` in `pyproject.toml`
- Create: `app/orchestration/state.py`
- Create: `app/orchestration/routing.py`
- Create: `app/orchestration/graph.py`
- Create: `app/orchestration/errors.py`
- Create: `app/profiles/context_manager.py`
- Create: `app/agents/domain/general_fallback.py`
- Create: `tests/test_routing.py`
- Create: `tests/test_orchestration_graph.py`
- Create: `tests/test_context_manager.py`

**Interfaces:**
- Consumes: `ExplanationRequest`, `ProviderSelection`, `UserContext`, `DomainRegistry`, and `WorkflowState`.
- Produces: `route_request(state) -> RoutingDecision` and `build_graph(registry, providers) -> CompiledStateGraph`.
- Consumed by: FastAPI dependency wiring.

- [ ] **Step 1: Write deterministic routing tests**

```python
def test_manual_credit_risk_selection_routes_to_credit_agent() -> None:
    decision = route_request(domain_id="credit_risk", registry=credit_registry)

    assert decision.domain_id == "credit_risk"
    assert decision.confidence == 1.0


def test_ambiguous_automatic_route_requires_clarification() -> None:
    decision = route_intent("Can you explain this?", registry=registered_domain_registry)

    assert decision.requires_clarification is True


def test_context_manager_preserves_requested_expertise_level() -> None:
    context = ContextManager().resolve(level="expert", cloud_consent_given=True)

    assert context.explanation_level == "expert"
```

- [ ] **Step 2: Run `pytest tests/test_routing.py tests/test_orchestration_graph.py -v`**

Expected: FAIL because the graph does not exist.

- [ ] **Step 3: Implement graph nodes with explicit terminal paths**

```text
START -> context -> route -> domain_evidence -> plan -> generate -> verify -> critic -> END
                                                ^                 |          |
                                                |                 +--retry---+
                                                +--fallback-------------------+
```

The first release must support manual domain selection, a context manager for expertise/preferences/consent, a deterministic low-confidence clarification path, and a general fallback agent that returns a safe unavailable response for unsupported domains. Automatic routing is enabled only after each configured domain has a measured routing evaluation set.

- [ ] **Step 4: Run graph and full backend tests**

Run: `pytest tests/test_routing.py tests/test_orchestration_graph.py tests/test_context_manager.py tests/test_end_to_end.py -v`, `ruff check app tests`, and `mypy app`.
Expected: all exit with code 0.

### Task 4: Add Gemini structured generation now; retain the provider boundary for a later local-model option

**Files:**
- Add dependency: `google-genai` in `pyproject.toml`
- Create: `app/llm/base.py`
- Create: `app/llm/gemini_provider.py`
- Create: `app/llm/factory.py`
- Create: `app/llm/errors.py`
- Create: `tests/test_llm_factory.py`
- Create: `tests/test_gemini_provider.py`

**Interfaces:**
- Consumes: `ExplanationPlan`, `ValidatedEvidence`, and `ProviderSelection`.
- Produces: `ExplanationProvider.generate(plan, evidence) -> GeneratedExplanation`.
- Consumed by: the graph's generate node.

- [ ] **Step 1: Write provider-selection tests**

```python
def test_local_choice_uses_only_loopback_ollama() -> None:
    provider = provider_factory.create(ProviderSelection(mode="local"))

    assert provider.status == "unavailable"


def test_cloud_choice_requires_configured_key_and_consent() -> None:
    selection = ProviderSelection(mode="cloud", consent_given=True)

    with pytest.raises(ProviderUnavailableError):
        provider_factory_without_key.create(selection)
```

- [ ] **Step 2: Run `pytest tests/test_llm_factory.py -v`**

Expected: FAIL because provider selection is not implemented.

- [ ] **Step 3: Implement a narrow provider protocol**

```python
class ExplanationProvider(Protocol):
    provider_id: str
    model_id: str

    def generate(
        self, plan: ExplanationPlan, evidence: ValidatedEvidence
    ) -> GeneratedExplanation: ...
```

`GeminiExplanationProvider` uses the configured `gemini-2.5-pro` model and a backend-only key. It receives serialized plan/evidence, requests the Pydantic JSON schema, sets low randomness, and returns no provider-generated text after a transport, parsing, or schema error. The provider factory must reserve a local mode with an explicit `unavailable` result rather than silently redirecting it to the cloud. A later Ollama adapter must implement the same protocol and pass the same provider tests before local mode is enabled.

- [ ] **Step 4: Test adapters without calling paid or downloaded services**

Use injected client transports to assert the outgoing model ID, schema, timeout, and refusal behavior. Add an opt-in manual Gemini smoke command documented in the README; it is never part of the default test suite.

- [ ] **Step 5: Run provider checks**

Run: `pytest tests/test_llm_factory.py tests/test_gemini_provider.py -v`, `ruff check app tests`, and `mypy app`.
Expected: all exit with code 0.

### Task 5: Add explanation planning, fidelity retry, critic, and safe fallback

**Files:**
- Create: `app/agents/explanation_planner.py`
- Create: `app/agents/critic.py`
- Create: `app/fidelity/claim_extractor.py`
- Modify: `app/fidelity/verifier.py`
- Modify: `app/orchestration/graph.py`
- Create: `tests/test_explanation_planner.py`
- Create: `tests/test_critic.py`
- Create: `tests/test_generation_retry.py`

**Interfaces:**
- Consumes: `ValidatedEvidence`, selected explanation level, domain policy, and LLM structured output.
- Produces: `ExplanationPlan`, `FidelityResult`, `CriticResult`, and a terminal response marked `verified` or `deterministic_fallback`.

- [ ] **Step 1: Write failing safety tests**

```python
def test_wrong_direction_retries_then_uses_deterministic_fallback() -> None:
    response = run_graph_with_generated_directions(
        ["increases_risk", "increases_risk", "increases_risk"]
    )

    assert response.explanation_status == "deterministic_fallback"
    assert response.generation_attempts == 3


def test_critic_blocks_causal_claim_not_supported_by_evidence() -> None:
    result = critic.review("Increasing your income will cause approval", evidence)

    assert result.approved is False
    assert "causal_overstatement" in result.violation_codes
```

- [ ] **Step 2: Run the new tests**

Run: `pytest tests/test_explanation_planner.py tests/test_critic.py tests/test_generation_retry.py -v`.
Expected: FAIL because planning, criticism, and retries do not exist.

- [ ] **Step 3: Implement plan and review policies**

The planner must generate a permitted-evidence list, required educational/uncertainty disclosures, a level-specific word budget, and forbidden claim patterns. The deterministic critic must reject unsupported evidence IDs, numerical claims that do not match evidence, causal/guarantee wording, and missing limitations. An optional LLM critic may add feedback but must never override a deterministic rejection.

- [ ] **Step 4: Implement three total attempts (initial plus two corrective retries)**

```python
for attempt in range(settings.max_generation_attempts):
    generated = provider.generate(plan.with_violations(violations), evidence)
    fidelity = verify_fidelity(generated, evidence)
    critic = critic_agent.review(generated, evidence, plan)
    if fidelity.passed and critic.approved:
        return approved_response(generated)
return deterministic_fallback_response(evidence, level)
```

Set `max_generation_attempts = 3`. Only attempts two and three receive the structured correction report from the previous verifier or critic failure.

- [ ] **Step 5: Run safety regressions**

Run: `pytest tests/test_fidelity_verifier.py tests/test_critic.py tests/test_generation_retry.py tests/test_end_to_end.py -v`.
Expected: wrong, malformed, unsafe, or repeatedly failed LLM content is never shown.

### Task 6: Add local PostgreSQL persistence, consent, feedback, and audit traces

**Files:**
- Add dependencies: `sqlalchemy`, `alembic`, and `psycopg` in `pyproject.toml`
- Create: `app/database/session.py`
- Create: `app/database/models.py`
- Create: `app/database/repositories.py`
- Create: `app/profiles/service.py`
- Create: `app/feedback/service.py`
- Create: `migrations/`
- Create: `tests/test_trace_repository.py`
- Create: `tests/test_feedback.py`

**Interfaces:**
- Consumes: terminal workflow response, user context/consent, provider/model IDs, evidence and explanation hashes, non-sensitive trace metadata, and user feedback.
- Produces: trace IDs, profile/consent records, evidence/explanation audit records, and offline feedback records.
- Consumed by: API and evaluation jobs.

- [ ] **Step 1: Write persistence-boundary tests**

```python
def test_trace_excludes_raw_applicant_features_without_storage_consent(session) -> None:
    trace = trace_repository.save(completed_response, consent=Consent(storage=False))

    assert trace.raw_features is None


def test_feedback_is_linked_to_trace_and_never_changes_live_model(session) -> None:
    feedback_service.record(trace_id="trace-1", rating=3, refinement="simpler")

    assert model_registry.current_version == "unchanged"
```

- [ ] **Step 2: Run `pytest tests/test_trace_repository.py tests/test_feedback.py -v`**

Expected: FAIL because the persistence boundary does not exist.

- [ ] **Step 3: Implement consent-minimised tables and migration**

Persist user preference/consent, provider/model/prompt versions, evidence hashes, retry/verification/critic results, latency, explanation/refinement linkage, and feedback. Encrypt or omit raw features according to explicit storage consent. Feedback enters an offline queue only; it cannot automatically alter a prompt, model, or policy.

- [ ] **Step 4: Run migration and repository tests against the existing dedicated local PostgreSQL development database**

Expected: the migration creates tables only in the configured development database; tests verify consent behaviour and no online learning.

### Task 7: Upgrade the Streamlit research UI

**Files:**
- Modify: `frontend/streamlit_app.py`
- Modify: `app/api/routes.py`
- Modify: `app/schemas/explanation.py`
- Modify: `README.md`
- Create: `tests/test_provider_selection_api.py`
- Create: `tests/test_refinement_api.py`
- Modify: `tests/test_frontend_contract.py`

**Interfaces:**
- Consumes: provider selection, consent state, domain list, response status, trace ID, and feedback endpoints.
- Produces: a request that can select only approved mode/domain combinations.

- [ ] **Step 1: Write UI/API contract tests**

```python
def test_cloud_request_without_consent_is_rejected(client) -> None:
    response = client.post("/api/v1/explanations", json=cloud_payload(consent_given=False))

    assert response.status_code == 422


def test_frontend_discloses_cloud_data_transfer() -> None:
    source = Path("frontend/streamlit_app.py").read_text(encoding="utf-8")

    assert "sent to the configured cloud provider" in source


def test_refinement_reuses_original_trace_evidence(client) -> None:
    response = client.post("/api/v1/refinements", json={"trace_id": "trace-1", "action": "simplify"})

    assert response.status_code == 200
    assert response.json()["source_trace_id"] == "trace-1"
```

- [ ] **Step 2: Run `pytest tests/test_provider_selection_api.py tests/test_frontend_contract.py -v`**

Expected: FAIL until the UI and API have the new contract.

- [ ] **Step 3: Implement the research interaction**

Show an approved domain selector, Gemini-cloud/deterministic selection, a cloud-consent checkbox, selected model/provider label, verification/critic/retry/fallback status, and a feedback form. Add simplify, expand, change-level, and focus-on-factor refinement actions; each invokes a refinement endpoint that reloads the original validated evidence by trace ID and re-runs generation, fidelity, and critic checks. Display local mode as unavailable until its adapter passes its test/evaluation gate. Never render an unverified provider response. On cloud failure, show the deterministic fallback rather than silently switching provider.

- [ ] **Step 4: Run UI and API checks**

Run: `pytest tests/test_provider_selection_api.py tests/test_refinement_api.py tests/test_frontend_contract.py tests/test_api.py -v`, `ruff format --check app frontend tests`, `ruff check app frontend tests`, and `mypy app`.
Expected: all exit with code 0.

### Task 8: Extend finance deliberately, then onboard healthcare through an approval gate

**Files:**
- Modify: `app/agents/domain/credit_risk.py` only after the finance scope is expanded beyond the current educational German Credit task.
- Create after healthcare approval: `domain_configs/healthcare.yaml`
- Create after healthcare approval: `app/agents/domain/healthcare.py`
- Create after healthcare approval: `app/data/healthcare.py`
- Create after healthcare approval: `tests/test_healthcare_agent.py`
- Modify after healthcare approval: `app/agents/registry.py`, routing evaluation data, and UI domain choices.

**Interfaces:**
- Consumes: a user-approved healthcare specification with a precise task, licensed/public dataset, feature schema, model type, prohibited claims, and XAI method.
- Produces: one independently testable healthcare `DomainAgent` alongside the existing finance agent.

- [ ] **Step 1: Produce and approve a healthcare specification before code**

The healthcare specification must contain this exact information:

```text
domain_id
prediction target and label definitions
dataset source, licence, version, and retention limits
feature schema and sensitive/prohibited fields
baseline model and compatible XAI method
novice/intermediate/expert terminology
required uncertainty and safety statements
evaluation instances and acceptance metrics
```

- [ ] **Step 2: Write a domain-specific failing end-to-end test**

```python
def test_approved_domain_request_returns_verified_explanation(client) -> None:
    response = client.post("/api/v1/explanations", json=approved_domain_payload)

    assert response.status_code == 200
    assert response.json()["fidelity"]["passed"] is True
```

- [ ] **Step 3: Implement only the approved domain agent and XAI adapter**

The agent must expose its own schema and policy, generate canonical evidence, and use the shared planner/provider/verifier/critic. Register it only after tests prove an end-to-end verified response.

- [ ] **Step 4: Evaluate routing before enabling automatic selection**

Run manual-selection tests first. Add automatic routing only when the fixed cross-domain evaluation set meets the agreed threshold and low-confidence requests ask for clarification.

### Task 9: Evaluation, ablations, and offline feedback analysis

**Files:**
- Add dependency: `mlflow` in `pyproject.toml`
- Create: `app/evaluation/metrics.py`
- Create: `app/evaluation/runner.py`
- Create: `app/evaluation/offline_worker.py`
- Create: `app/evaluation/mlflow_tracking.py`
- Create: `experiments/fixed_evaluation_set.jsonl`
- Create: `tests/test_evaluation_metrics.py`
- Create: `tests/test_offline_worker.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: consent-safe traces, feedback, and fixed evaluation cases.
- Produces: fidelity, critic rejection, retry, latency, provider, routing, and cross-level consistency metrics, MLflow experiment records, and human-reviewable update candidates.

- [ ] **Step 1: Write metric tests**

```python
def test_supported_claim_ratio_counts_verified_claims() -> None:
    report = calculate_fidelity_metrics([supported_trace, rejected_trace])

    assert report.supported_claim_ratio == 0.5
```

- [ ] **Step 2: Add a fixed, versioned evaluation set**

Include known contradictions, unsupported features, incorrect directions, ambiguous domain requests, local-provider failures, cloud-provider failures, and all three explanation levels.

- [ ] **Step 3: Run the required ablations**

Compare deterministic XAI only, generic LLM without verification, adaptive LLM without verification, adaptive LLM with verification, and the complete feedback-enabled workflow. Report the metrics separately; never infer real-world correctness from model-fidelity scores.

- [ ] **Step 4: Implement offline-only feedback analysis and MLflow tracking**

The worker aggregates traces and feedback into versioned metric reports and creates prompt/policy/routing update candidates. Every candidate remains pending until a human explicitly approves it; the worker must have no code path that changes a live prompt, model, or routing rule.

- [ ] **Step 5: Run evaluation tests and document findings**

Run: `pytest tests/test_evaluation_metrics.py tests/test_offline_worker.py -v` and the evaluation runner against the fixed set. Expected: reproducible reports with provider/model/prompt versions recorded in MLflow and no automatic live updates.

### Task 10: Hardening and deployment only after research evidence

**Files:**
- Create: `.github/workflows/ci.yml`
- Create: `Dockerfile`
- Create: `docker-compose.yml`
- Create: `docs/operations.md`
- Create: `tests/test_security_boundaries.py`

**Interfaces:**
- Consumes: evaluated modular-monolith workflow and configuration.
- Produces: reproducible local deployment, CI checks, authentication/consent/audit controls, timeouts, and rate limits.

- [ ] **Step 1: Write safety-boundary tests**

```python
def test_api_never_returns_provider_secret(client) -> None:
    response = client.get("/health")

    assert "API_KEY" not in response.text


def test_cloud_mode_cannot_be_selected_without_consent(client) -> None:
    assert client.post("/api/v1/explanations", json=cloud_payload(False)).status_code == 422
```

- [ ] **Step 2: Add timeouts, rate limits, and safe logs**

Set provider request timeouts, bounded retries, request-size limits, and structured logs with trace IDs only. Redact secrets and raw applicant values unless storage consent explicitly allows their protected storage.

- [ ] **Step 3: Add reproducible deployment and CI**

CI must run pytest, Ruff formatting, Ruff linting, mypy, and the fixed evaluation subset. Container configuration must expose no provider keys and must require explicit environment configuration for cloud mode.

- [ ] **Step 4: Decide on service extraction from measurements**

Keep the modular monolith unless evaluation shows a clear scaling, isolation, hardware, or privacy reason to extract model inference, XAI, LLM gateway, or offline evaluation.

## Implementation Order and Exit Gates

1. Tasks 1-3: the current credit-risk path becomes an orchestrated, single-domain agent system.
2. Tasks 4-5: Gemini generation and deterministic fallback become available and remain fail-closed; local-model generation is enabled only after its later evaluation gate.
3. Tasks 6-7: consent-aware persistence, feedback, and the full research UI are available.
4. Task 8: healthcare is independently specified, approved, tested, and evaluated before registration; any third domain follows the same approval gate.
5. Tasks 9-10: evidence of usefulness and safety comes before production hardening or service extraction.

The project is not “finished” when an LLM is connected. It reaches the intended research framework only when all configured domains produce evidence-grounded explanations, failed generations are safely contained, user choice is honoured, and the evaluation demonstrates the separate value of adaptation, verification, and feedback.
