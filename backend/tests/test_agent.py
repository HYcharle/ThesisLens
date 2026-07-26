"""Tests for app.agent - state, graph, and harness."""


import pytest

from app.agent.graph import (
    CLASSIFY,
    COMPLETE,
    DRAFT,
    PLAN,
    StateGraph,
    build_default_graph,
)
from app.agent.harness import AgentHarness
from app.agent.nodes import classify_node, verify_node
from app.agent.state import AgentState
from app.gateway.base import ToolCallRequest
from app.gateway.fake_provider import FakeModelProvider, ScriptedResponse
from app.tools.financial_calculator import FinancialCalculatorTool
from app.tools.registry import ToolRegistry
from app.tools.verify_citations import VerifyCitationsTool

# ---------------------------------------------------------------------------
# AgentState creation and serialization
# ---------------------------------------------------------------------------


class TestAgentState:
    """Test AgentState dataclass."""

    def test_default_creation(self):
        state = AgentState()
        assert state.run_id  # Should have auto-generated UUID
        assert state.status == "pending"
        assert state.current_step == "CLASSIFY"
        assert state.step_count == 0
        assert state.evidence == []
        assert state.tool_calls == []

    def test_creation_with_params(self):
        state = AgentState(
            workspace_id="ws-123",
            user_query="比亚迪2023年营业收入是多少？",
            task_type="research",
        )
        assert state.workspace_id == "ws-123"
        assert state.user_query == "比亚迪2023年营业收入是多少？"
        assert state.task_type == "research"

    def test_to_dict(self):
        state = AgentState(workspace_id="ws-1", user_query="test query")
        d = state.to_dict()
        assert d["workspace_id"] == "ws-1"
        assert d["user_query"] == "test query"
        assert d["status"] == "pending"
        assert "run_id" in d

    def test_from_dict(self):
        data = {
            "run_id": "abc123",
            "workspace_id": "ws-1",
            "user_query": "test",
            "status": "running",
            "step_count": 5,
            "input_tokens": 1000,
            "output_tokens": 500,
        }
        state = AgentState.from_dict(data)
        assert state.run_id == "abc123"
        assert state.workspace_id == "ws-1"
        assert state.status == "running"
        assert state.step_count == 5
        assert state.input_tokens == 1000

    def test_from_dict_ignores_unknown_fields(self):
        data = {"run_id": "x", "unknown_field": "should be ignored"}
        state = AgentState.from_dict(data)
        assert state.run_id == "x"
        assert not hasattr(state, "unknown_field")

    def test_roundtrip_serialization(self):
        """to_dict -> from_dict should preserve state."""
        original = AgentState(
            workspace_id="ws-rt",
            user_query="roundtrip test",
            status="running",
            step_count=3,
            input_tokens=100,
            output_tokens=50,
            evidence=[{"text": "ev1"}],
            plan=["step1", "step2"],
        )
        restored = AgentState.from_dict(original.to_dict())
        assert restored.workspace_id == original.workspace_id
        assert restored.user_query == original.user_query
        assert restored.status == original.status
        assert restored.step_count == original.step_count
        assert restored.evidence == original.evidence
        assert restored.plan == original.plan

    def test_add_evidence(self):
        state = AgentState()
        state.add_evidence({"text": "营业收入6023亿元", "page": 5})
        assert len(state.evidence) == 1
        assert "collected_at" in state.evidence[0]

    def test_add_tool_call(self):
        state = AgentState()
        state.add_tool_call({"tool": "search", "arguments": {"q": "test"}})
        assert len(state.tool_calls) == 1
        assert state.tool_calls[0]["call_index"] == 0
        assert "timestamp" in state.tool_calls[0]

    def test_increment_tokens(self):
        state = AgentState()
        state.increment_tokens(input_tokens=100, output_tokens=50)
        state.increment_tokens(input_tokens=200, output_tokens=100)
        assert state.input_tokens == 300
        assert state.output_tokens == 150


# ---------------------------------------------------------------------------
# Budget exceeded detection
# ---------------------------------------------------------------------------


class TestBudgetExceeded:
    """Test AgentState.is_budget_exceeded."""

    def test_under_budget(self):
        state = AgentState()
        state.increment_tokens(input_tokens=50000, output_tokens=50000)
        assert state.is_budget_exceeded(token_budget=200_000) is False

    def test_at_budget(self):
        state = AgentState()
        state.increment_tokens(input_tokens=100_000, output_tokens=100_000)
        assert state.is_budget_exceeded(token_budget=200_000) is True

    def test_over_budget(self):
        state = AgentState()
        state.increment_tokens(input_tokens=150_000, output_tokens=100_000)
        assert state.is_budget_exceeded(token_budget=200_000) is True

    def test_custom_budget(self):
        state = AgentState()
        state.increment_tokens(input_tokens=500, output_tokens=500)
        assert state.is_budget_exceeded(token_budget=1000) is True
        assert state.is_budget_exceeded(token_budget=2000) is False


# ---------------------------------------------------------------------------
# StateGraph node registration and execution
# ---------------------------------------------------------------------------


class TestStateGraph:
    """Test StateGraph registration and execution."""

    def test_register_node(self):
        graph = StateGraph()

        async def handler(state):
            return COMPLETE, state

        graph.register_node(CLASSIFY, handler)
        assert CLASSIFY in graph._nodes

    def test_duplicate_node_raises(self):
        graph = StateGraph()

        async def handler(state):
            return COMPLETE, state

        graph.register_node(CLASSIFY, handler)
        with pytest.raises(ValueError, match="already registered"):
            graph.register_node(CLASSIFY, handler)

    @pytest.mark.asyncio
    async def test_simple_graph_execution(self):
        """Graph should run from entry to terminal state."""
        graph = StateGraph()

        async def classify_handler(state):
            state.current_step = PLAN
            return PLAN, state

        async def plan_handler(state):
            state.current_step = COMPLETE
            state.status = "completed"
            state.answer = "Done"
            return COMPLETE, state

        graph.register_node(CLASSIFY, classify_handler)
        graph.register_node(PLAN, plan_handler)

        state = AgentState()
        state.current_step = CLASSIFY
        result = await graph.run(state)
        assert result.status == "completed"
        assert result.step_count == 2

    @pytest.mark.asyncio
    async def test_graph_stops_at_terminal(self):
        """Graph should stop when reaching COMPLETE or FAILED."""
        graph = StateGraph()
        call_count = 0

        async def handler(state):
            nonlocal call_count
            call_count += 1
            return COMPLETE, state

        graph.register_node(CLASSIFY, handler)
        state = AgentState()
        state.current_step = CLASSIFY
        await graph.run(state)
        assert call_count == 1

    @pytest.mark.asyncio
    async def test_graph_max_steps_guard(self):
        """Graph should route to DRAFT when max_steps exceeded."""
        graph = StateGraph()
        loop_count = 0

        async def looping_handler(state):
            nonlocal loop_count
            loop_count += 1
            return CLASSIFY, state  # Loop forever

        async def draft_handler(state):
            state.status = "completed"
            state.answer = "Forced completion"
            return COMPLETE, state

        graph.register_node(CLASSIFY, looping_handler)
        graph.register_node(DRAFT, draft_handler)

        state = AgentState(max_steps=3)
        state.current_step = CLASSIFY
        result = await graph.run(state)
        # Should have been forced to DRAFT after max_steps
        assert result.status == "completed"
        assert loop_count <= 4  # Should not loop indefinitely

    @pytest.mark.asyncio
    async def test_graph_unregistered_node_fails(self):
        """Graph should fail if current state has no handler."""
        graph = StateGraph()
        state = AgentState()
        state.current_step = "NONEXISTENT"
        result = await graph.run(state)
        assert result.status == "failed"
        assert "No handler" in result.error

    @pytest.mark.asyncio
    async def test_conditional_edge(self):
        """Conditional edges should override handler's next state."""
        graph = StateGraph()

        async def classify_handler(state):
            return PLAN, state  # Handler says go to PLAN

        async def draft_handler(state):
            state.status = "completed"
            return COMPLETE, state

        graph.register_node(CLASSIFY, classify_handler)
        graph.register_node(DRAFT, draft_handler)

        # Add conditional edge: CLASSIFY -> DRAFT if step_count > 0
        graph.register_edge(CLASSIFY, DRAFT, condition=lambda s: s.step_count > 0)

        state = AgentState()
        state.current_step = CLASSIFY
        result = await graph.run(state)
        # step_count is incremented before edge resolution, so condition is True
        assert result.status == "completed"

    def test_build_default_graph(self):
        """build_default_graph should create a valid graph."""
        graph = build_default_graph(token_budget=100_000)
        assert graph._token_budget == 100_000
        # Should have conditional edges registered
        assert len(graph._edges) > 0


# ---------------------------------------------------------------------------
# Harness with FakeModelProvider
# ---------------------------------------------------------------------------


class TestHarnessWithFakeProvider:
    """Test AgentHarness using FakeModelProvider."""

    def _make_harness(self, provider=None, registry=None, **kwargs):
        if provider is None:
            provider = FakeModelProvider(default_response="Final answer.")
        if registry is None:
            registry = ToolRegistry()
            registry.register(FinancialCalculatorTool())
        return AgentHarness(
            gateway=provider,
            tool_registry=registry,
            **kwargs,
        )

    @pytest.mark.asyncio
    async def test_normal_tool_call_flow(self):
        """Model returns tool_call, then final answer."""
        provider = FakeModelProvider(responses=[
            ScriptedResponse(tool_calls=[
                ToolCallRequest(id="tc1", name="financial_calculator", arguments={
                    "operation": "yoy_growth",
                    "params": {"current": 150, "previous": 100},
                })
            ]),
            ScriptedResponse(text="同比增长率为50%。"),
        ])
        harness = self._make_harness(provider=provider)
        state = AgentState(workspace_id="ws1", user_query="计算增长率")

        # Simulate tool call
        result = await harness.call_tool(
            state, "financial_calculator",
            {"operation": "yoy_growth", "params": {"current": 150, "previous": 100}},
        )
        assert result["status"] == "ok"
        assert len(state.tool_calls) == 1

    @pytest.mark.asyncio
    async def test_multiple_consecutive_tool_calls(self):
        """Multiple tool calls should all be recorded."""
        harness = self._make_harness()
        state = AgentState(workspace_id="ws1")

        await harness.call_tool(state, "financial_calculator", {
            "operation": "yoy_growth", "params": {"current": 150, "previous": 100}
        })
        await harness.call_tool(state, "financial_calculator", {
            "operation": "cagr", "params": {"start_value": 100, "end_value": 200, "years": 3}
        })
        assert len(state.tool_calls) == 2

    @pytest.mark.asyncio
    async def test_duplicate_tool_call_detection(self):
        """Same tool+args in recent calls should be detected as duplicate."""
        harness = self._make_harness()
        state = AgentState(workspace_id="ws1")

        args = {"operation": "yoy_growth", "params": {"current": 150, "previous": 100}}
        await harness.call_tool(state, "financial_calculator", args)
        # Call again with same args
        result = await harness.call_tool(state, "financial_calculator", args)
        assert result["status"] == "skipped"
        assert "Duplicate" in result.get("warning", "")

    @pytest.mark.asyncio
    async def test_empty_tool_result_recovery(self):
        """Empty results should trigger recovery attempts."""
        from pydantic import BaseModel as BM
        from pydantic import Field as F

        from app.tools.registry import BaseTool as BT

        class EmptyInput(BM):
            query: str = F(default="test")

        class EmptyTool(BT):
            name = "empty_search"
            description = "Returns empty results"
            parameters = EmptyInput

            async def execute(self, params, workspace_id, **kwargs):
                return []

        registry = ToolRegistry()
        registry.register(EmptyTool())
        harness = self._make_harness(registry=registry)
        state = AgentState(workspace_id="ws1")

        result = await harness.call_tool(state, "empty_search", {"query": "test search query here"})
        # Should still return (possibly after recovery attempts)
        assert "status" in result

    @pytest.mark.asyncio
    async def test_token_budget_exhaustion(self):
        """Harness should detect budget exhaustion via state."""
        harness = self._make_harness(token_budget=100)
        state = AgentState(workspace_id="ws1")
        state.increment_tokens(input_tokens=60, output_tokens=50)
        assert state.is_budget_exceeded(token_budget=100) is True

    @pytest.mark.asyncio
    async def test_event_emission(self):
        """Events should be emitted via callback."""
        events = []

        async def event_callback(payload):
            events.append(payload)

        harness = self._make_harness(event_callback=event_callback)
        state = AgentState(workspace_id="ws1")

        await harness.call_tool(state, "financial_calculator", {
            "operation": "yoy_growth", "params": {"current": 150, "previous": 100}
        })

        # Should have tool.started and tool.completed events
        event_types = [e["event"] for e in events]
        assert "tool.started" in event_types
        assert "tool.completed" in event_types

    @pytest.mark.asyncio
    async def test_checkpoint_save_and_load(self):
        """Checkpoints should be saveable and loadable."""
        harness = self._make_harness()
        state = AgentState(workspace_id="ws1", user_query="test", step_count=5)
        state.add_evidence({"text": "evidence1"})

        harness.save_checkpoint(state)
        loaded = harness.load_checkpoint(state.run_id)
        assert loaded is not None
        assert loaded.workspace_id == "ws1"
        assert loaded.step_count == 5
        assert len(loaded.evidence) == 1

    @pytest.mark.asyncio
    async def test_checkpoint_nonexistent_returns_none(self):
        harness = self._make_harness()
        assert harness.load_checkpoint("nonexistent-run-id") is None

    @pytest.mark.asyncio
    async def test_follow_up_query_is_contextualized(self):
        provider = FakeModelProvider(responses=[
            ScriptedResponse(
                text=(
                    '{"task_type":"research","complexity":"moderate",'
                    '"standalone_query":"对比比亚迪2023年与2022年的毛利率"}'
                )
            )
        ])
        harness = self._make_harness(provider=provider)
        state = AgentState(
            workspace_id="ws1",
            user_query="那上一年呢？",
            conversation_history=[
                {"role": "user", "content": "比亚迪2023年的毛利率是多少？"},
                {"role": "assistant", "content": "2023年毛利率为20.2%。"},
            ],
        )

        next_node, result = await classify_node(state, harness)

        assert next_node == PLAN
        assert result.contextualized_query == "对比比亚迪2023年与2022年的毛利率"
        prompt = provider.last_call.messages[-1]["content"]
        assert "比亚迪2023年的毛利率" in prompt
        assert "那上一年呢" in prompt

    @pytest.mark.asyncio
    async def test_run_preserves_supplied_run_and_conversation_context(self):
        provider = FakeModelProvider(default_response="{}")
        harness = self._make_harness(provider=provider, max_steps=20)

        result = await harness.run(
            workspace_id="ws1",
            user_query="那上一年呢？",
            run_id="existing-run-id",
            conversation_id="conversation-id",
            conversation_history=[{"role": "user", "content": "2023年收入是多少？"}],
        )

        assert result.run_id == "existing-run-id"
        assert result.conversation_id == "conversation-id"
        assert result.conversation_history[0]["content"] == "2023年收入是多少？"
        assert result.status == "completed"

    @pytest.mark.asyncio
    async def test_verification_drafts_after_single_citation_retry(self):
        registry = ToolRegistry()
        registry.register(VerifyCitationsTool())
        provider = FakeModelProvider(
            responses=[ScriptedResponse(
                text='{"citations_ok": false, "calculations_ok": true, "issues": ["weak"]}'
            )]
        )
        harness = self._make_harness(provider=provider, registry=registry)
        state = AgentState(workspace_id="ws1", user_query="test")
        state.citations = [{
            "claim": "A claim",
            "document_id": "doc1",
            "page": 0,
            "quote": "quote",
            "verified": None,
        }]
        state.add_tool_call({
            "tool": "_citation_retry",
            "arguments": {},
            "result": {},
        })

        next_node, result = await verify_node(state, harness)

        assert next_node == DRAFT
        assert result.citations[0]["verified"] is None

    @pytest.mark.asyncio
    async def test_intent_classifier_inherits_conversation_topic(self, monkeypatch):
        from app.services import llm_service

        captured = {}

        async def fake_chat(messages, **kwargs):
            captured["prompt"] = messages[0]["content"]
            return {"content": "domain", "model": "fake", "tokens": 1}

        monkeypatch.setattr(llm_service, "llm_chat", fake_chat)

        intent = await llm_service.classify_intent(
            "那上一年呢？",
            has_documents=True,
            history=[
                {"role": "user", "content": "比亚迪2023年的营业收入是多少？"},
                {"role": "assistant", "content": "营业收入为6023.15亿元。"},
            ],
        )

        assert intent == "domain"
        assert "比亚迪2023年的营业收入" in captured["prompt"]
        assert "那上一年呢" in captured["prompt"]


# ---------------------------------------------------------------------------
# FakeModelProvider unit tests
# ---------------------------------------------------------------------------


class TestFakeModelProvider:
    """Test FakeModelProvider behavior."""

    @pytest.mark.asyncio
    async def test_default_response(self):
        provider = FakeModelProvider(default_response="Hello!")
        result = await provider.complete([{"role": "user", "content": "Hi"}])
        assert result.text == "Hello!"

    @pytest.mark.asyncio
    async def test_scripted_responses(self):
        provider = FakeModelProvider(responses=[
            ScriptedResponse(text="First"),
            ScriptedResponse(text="Second"),
        ])
        r1 = await provider.complete([{"role": "user", "content": "1"}])
        r2 = await provider.complete([{"role": "user", "content": "2"}])
        assert r1.text == "First"
        assert r2.text == "Second"

    @pytest.mark.asyncio
    async def test_falls_back_to_default(self):
        provider = FakeModelProvider(
            default_response="Default",
            responses=[ScriptedResponse(text="Scripted")],
        )
        r1 = await provider.complete([{"role": "user", "content": "1"}])
        r2 = await provider.complete([{"role": "user", "content": "2"}])
        assert r1.text == "Scripted"
        assert r2.text == "Default"

    @pytest.mark.asyncio
    async def test_tool_calls_response(self):
        provider = FakeModelProvider(responses=[
            ScriptedResponse(tool_calls=[
                ToolCallRequest(id="1", name="search", arguments={"q": "test"})
            ]),
        ])
        result = await provider.complete_with_tools(
            [{"role": "user", "content": "search"}],
            tools=[{"type": "function", "function": {"name": "search"}}],
        )
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].name == "search"
        assert result.finish_reason == "tool_calls"

    @pytest.mark.asyncio
    async def test_error_simulation(self):
        provider = FakeModelProvider(responses=[
            ScriptedResponse(error=RuntimeError("Simulated failure")),
        ])
        with pytest.raises(RuntimeError, match="Simulated failure"):
            await provider.complete([{"role": "user", "content": "fail"}])

    @pytest.mark.asyncio
    async def test_call_tracking(self):
        provider = FakeModelProvider()
        await provider.complete([{"role": "user", "content": "test"}])
        assert provider.call_count == 1
        assert provider.last_call.method == "complete"

    @pytest.mark.asyncio
    async def test_token_counting(self):
        provider = FakeModelProvider()
        # len("hello world") // 4 = 2
        assert provider.count_tokens("hello world") == 2

    @pytest.mark.asyncio
    async def test_reset(self):
        provider = FakeModelProvider(responses=[ScriptedResponse(text="A")])
        await provider.complete([{"role": "user", "content": "1"}])
        provider.reset()
        assert provider.call_count == 0
        # After reset, should replay from beginning
        r = await provider.complete([{"role": "user", "content": "2"}])
        assert r.text == "A"
