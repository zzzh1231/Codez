from pico import FakeModelClient, Pico, SessionStore, WorkspaceContext
from pico.agent_loop import AgentLoop


def build_agent(tmp_path, outputs):
    (tmp_path / "README.md").write_text("demo\n", encoding="utf-8")
    workspace = WorkspaceContext.build(tmp_path)
    store = SessionStore(tmp_path / ".pico" / "sessions")
    return Pico(
        model_client=FakeModelClient(outputs),
        workspace=workspace,
        session_store=store,
        approval_policy="auto",
    )


def test_agent_loop_runs_same_control_flow_as_pico_ask(tmp_path):
    (tmp_path / "hello.txt").write_text("alpha\n", encoding="utf-8")
    agent = build_agent(
        tmp_path,
        [
            '<tool>{"name":"read_file","args":{"path":"hello.txt","start":1,"end":1}}</tool>',
            "<final>Done.</final>",
        ],
    )

    answer = AgentLoop(agent).run("Inspect hello.txt")

    assert answer == "Done."
    assert agent.current_task_state.status == "completed"
    assert agent.run_store.report_path(agent.current_task_state.run_id).exists()


def test_agent_loop_streams_final_answer_without_protocol_tags(tmp_path):
    class ChunkedModelClient:
        supports_prompt_cache = False
        last_completion_metadata = {}

        def complete(self, prompt, max_new_tokens, **kwargs):
            del prompt, max_new_tokens
            stream_callback = kwargs.get("stream_callback")
            for chunk in ("<final>Hel", "lo</final>"):
                stream_callback(chunk)
            return "<final>Hello</final>"

    agent = build_agent(tmp_path, [])
    agent.model_client = ChunkedModelClient()
    streamed = []

    answer = AgentLoop(agent, stream_callback=streamed.append).run("Say hello")

    assert answer == "Hello"
    assert "".join(streamed) == "Hello"
    assert agent.last_answer_streamed is True


def test_agent_loop_does_not_stream_tool_protocol(tmp_path):
    class ChunkedModelClient:
        supports_prompt_cache = False
        last_completion_metadata = {}

        def __init__(self):
            self.outputs = [
                (
                    ["<tool>{\"name\":\"list_files\",", "\"args\":{\"path\":\".\"}}</tool>"],
                    '<tool>{"name":"list_files","args":{"path":"."}}</tool>',
                ),
                (
                    ["<final>Done", ".</final>"],
                    "<final>Done.</final>",
                ),
            ]

        def complete(self, prompt, max_new_tokens, **kwargs):
            del prompt, max_new_tokens
            chunks, raw = self.outputs.pop(0)
            stream_callback = kwargs.get("stream_callback")
            for chunk in chunks:
                stream_callback(chunk)
            return raw

    agent = build_agent(tmp_path, [])
    agent.model_client = ChunkedModelClient()
    streamed = []

    answer = AgentLoop(agent, stream_callback=streamed.append).run("Inspect files")

    assert answer == "Done."
    assert "".join(streamed) == "Done."
    assert "<tool>" not in "".join(streamed)
    assert agent.last_answer_streamed is True


def test_pico_ask_delegates_to_agent_loop(tmp_path):
    agent = build_agent(tmp_path, ["<final>Facade works.</final>"])

    assert agent.ask("Use facade") == "Facade works."
