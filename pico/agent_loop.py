"""Agent control loop extracted from the runtime facade."""

import time

from .checkpoint import CHECKPOINT_NONE_STATUS, CHECKPOINT_PARTIAL_STALE_STATUS, CHECKPOINT_WORKSPACE_MISMATCH_STATUS
from .task_state import TaskState
from .workspace import clip, now


class FinalAnswerStream:
    CLOSING_TAG = "</final>"
    PLAIN_DECISION_CHARS = 32

    def __init__(self, emit):
        self.emit = emit
        self.mode = "undecided"
        self.buffer = ""
        self.pending = ""
        self.emitted = False

    def feed(self, chunk):
        if self.emit is None or not chunk or self.mode in {"tool", "done"}:
            return
        text = str(chunk)
        if self.mode == "plain":
            self._emit(text)
            return
        if self.mode == "final":
            self.pending += text
            self._flush_final_pending()
            return

        self.buffer += text
        final_index = self.buffer.find("<final>")
        tool_index = self._first_tool_index(self.buffer)
        if tool_index != -1 and (final_index == -1 or tool_index < final_index):
            self.mode = "tool"
            return
        if final_index != -1:
            self.mode = "final"
            self.pending = self.buffer[final_index + len("<final>"):]
            self.buffer = ""
            self._flush_final_pending()
            return
        if self._looks_like_possible_protocol_prefix(self.buffer):
            return
        if len(self.buffer.lstrip()) >= self.PLAIN_DECISION_CHARS or not self.buffer.lstrip().startswith("<"):
            self.mode = "plain"
            buffered = self.buffer
            self.buffer = ""
            self._emit(buffered)

    def finish(self):
        if self.emit is None:
            return
        if self.mode == "final":
            self._flush_final_pending(final=True)
        elif self.mode == "undecided" and self.buffer and not self._first_tool_index(self.buffer) == 0:
            self._emit(self.buffer)
        self.buffer = ""
        self.pending = ""

    def _flush_final_pending(self, final=False):
        closing_index = self.pending.find(self.CLOSING_TAG)
        if closing_index != -1:
            self._emit(self.pending[:closing_index])
            self.pending = ""
            self.mode = "done"
            return
        if final:
            self._emit(self.pending)
            self.pending = ""
            return
        keep = len(self.CLOSING_TAG) - 1
        if len(self.pending) > keep:
            self._emit(self.pending[:-keep])
            self.pending = self.pending[-keep:]

    def _emit(self, text):
        if text:
            self.emit(text)
            self.emitted = True

    @staticmethod
    def _first_tool_index(text):
        indexes = [index for index in (text.find("<tool>"), text.find("<tool ")) if index != -1]
        return min(indexes) if indexes else -1

    @staticmethod
    def _looks_like_possible_protocol_prefix(text):
        stripped = text.lstrip()
        if not stripped:
            return True
        return any(tag.startswith(stripped) for tag in ("<final>", "<tool>", "<tool "))


class AgentLoop:
    def __init__(self, agent, stream_callback=None):
        self.agent = agent
        self.stream_callback = stream_callback

    def run(self, user_message):
        """
        第一阶段：记录用户请求。这一步做两件事：
        """
        agent = self.agent
        run_started_at = time.monotonic()
        agent.memory.set_task_summary(user_message) #1.把用户请求写进memory的任务摘要
        agent.record({"role": "user", "content": user_message, "created_at": now()})#2.把用户消息写入session history
        """
        第二阶段：创建Taskstate和run目录。这里创建的是“当前这次任务”的状态对象
        """

        task_state = TaskState.create(
            run_id=agent.new_run_id(), 
            task_id=agent.new_task_id(), 
            user_request=user_message
            )
        task_state.resume_status = agent.resume_state.get("status", CHECKPOINT_NONE_STATUS)
        agent.current_task_state = task_state
        agent.current_run_dir = agent.run_store.start_run(task_state)
        agent.emit_trace(
            task_state,
            "run_started",
            {
                "task_id": task_state.task_id,
                "user_request": clip(user_message, 300),
            },
        )

        tool_steps = 0 #统计成功进入工具调用分支的次数
        attempts = 0#统计模型尝试次数，包括tool\final\retry
        max_attempts = max(agent.max_steps * 3, agent.max_steps + 4)

        # 第三阶段：这是 agent 的主循环，可以按“感知 -> 决策 -> 行动 -> 记录”来理解：
        # 1. 感知：重新组 prompt，把当前状态整理给模型看
        # 2. 决策：让模型返回一个工具调用，或一个最终答案
        # 3. 行动：如果是工具调用，就执行工具
        # 4. 记录：把结果写回 history / task_state / trace / memory
        # 然后进入下一轮，直到停机条件满足
        while tool_steps < agent.max_steps and attempts < max_attempts:
            attempts += 1
            task_state.record_attempt()
            agent.run_store.write_task_state(task_state)
            prompt_started_at = time.monotonic()
            """
            第四阶段：每轮先构造prompt
            """
            prompt, prompt_metadata = agent._build_prompt_and_metadata(user_message)
            agent.emit_trace(
                task_state,
                "prompt_built",
                {
                    "prompt_metadata": prompt_metadata,
                    "duration_ms": int((time.monotonic() - prompt_started_at) * 1000),
                },
            )
            #第五阶段：处理checkpoint/上下文异常。构造prompt后，代码会检查几种特殊情况。
            #这是面试里可以讲的一个亮点：Pico 不只是“调模型”，还考虑了长任务恢复、上下文漂移和可观测性。
            if prompt_metadata.get("resume_status") == CHECKPOINT_PARTIAL_STALE_STATUS:
                checkpoint = agent.create_checkpoint(task_state, user_message, trigger="freshness_mismatch")
                agent.run_store.write_task_state(task_state)
                agent.emit_trace(
                    task_state,
                    "checkpoint_created",
                    {
                        "checkpoint_id": checkpoint["checkpoint_id"],
                        "trigger": "freshness_mismatch",
                    },
                )
            elif prompt_metadata.get("resume_status") == CHECKPOINT_WORKSPACE_MISMATCH_STATUS:
                agent.emit_trace(
                    task_state,
                    "runtime_identity_mismatch",
                    {
                        "fields": list(prompt_metadata.get("runtime_identity_mismatch_fields", [])),
                    },
                )
                checkpoint = agent.create_checkpoint(task_state, user_message, trigger="workspace_mismatch")
                agent.run_store.write_task_state(task_state)
                agent.emit_trace(
                    task_state,
                    "checkpoint_created",
                    {
                        "checkpoint_id": checkpoint["checkpoint_id"],
                        "trigger": "workspace_mismatch",
                    },
                )
            if prompt_metadata.get("budget_reductions"):
                checkpoint = agent.create_checkpoint(task_state, user_message, trigger="context_reduction")
                agent.run_store.write_task_state(task_state)
                agent.emit_trace(
                    task_state,
                    "checkpoint_created",
                    {
                        "checkpoint_id": checkpoint["checkpoint_id"],
                        "trigger": "context_reduction",
                    },
                )
                #第六阶段：调用模型
            agent.emit_trace(
                task_state,
                "model_requested",
                {
                    "attempts": task_state.attempts,
                    "tool_steps": task_state.tool_steps,
                    "prompt_cache_key": prompt_metadata.get("prompt_cache_key"),
                },
            )
            prompt_cache_key = None
            prompt_cache_retention = None
            if getattr(agent.model_client, "supports_prompt_cache", False):
                # 只有后端明确支持时，才把稳定前缀的 hash 作为 cache key 发出去。
                prompt_cache_key = prompt_metadata.get("prompt_cache_key")
                prompt_cache_retention = "in_memory"
            model_started_at = time.monotonic()
            answer_stream = FinalAnswerStream(self.stream_callback) if self.stream_callback is not None else None
            raw = agent.model_client.complete(
                prompt,
                agent.max_new_tokens,
                prompt_cache_key=prompt_cache_key,
                prompt_cache_retention=prompt_cache_retention,
                stream_callback=answer_stream.feed if answer_stream is not None else None,
            )
            if answer_stream is not None:
                answer_stream.finish()
            completion_metadata = dict(getattr(agent.model_client, "last_completion_metadata", {}) or {})
            if completion_metadata:
                # 把后端返回的 usage/cache 统计并回 prompt_metadata，
                # 方便统一写入 report 和 trace。
                prompt_metadata.update(completion_metadata)
            agent.last_completion_metadata = completion_metadata
            agent.last_prompt_metadata = prompt_metadata
            kind, payload = agent.parse(raw)
            agent.emit_trace(
                task_state,
                "model_parsed",
                {
                    "kind": kind,
                    "completion_metadata": completion_metadata,
                    "duration_ms": int((time.monotonic() - model_started_at) * 1000),
                },
            )
            #模型想调用工具

            if kind == "tool":
                agent.last_answer_streamed = False
                tool_steps += 1
                name = payload.get("name", "")
                args = payload.get("args", {})
                task_state.record_tool(name)
                tool_started_at = time.monotonic()
                tool_result = agent.execute_tool(name, args)
                result = tool_result.content
                agent.record(
                    {
                        "role": "tool",
                        "name": name,
                        "args": args,
                        "content": result,
                        "created_at": now(),
                    }
                )
                agent.run_store.write_task_state(task_state)
                agent.emit_trace(
                    task_state,
                    "tool_executed",
                    {
                        "name": name,
                        "args": args,
                        "result": clip(result, 500),
                        "duration_ms": int((time.monotonic() - tool_started_at) * 1000),
                        **dict(tool_result.metadata or {}),
                    },
                )
                checkpoint = agent.create_checkpoint(task_state, user_message, trigger="tool_executed")
                agent.run_store.write_task_state(task_state)
                agent.emit_trace(
                    task_state,
                    "checkpoint_created",
                    {
                        "checkpoint_id": checkpoint["checkpoint_id"],
                        "trigger": "tool_executed",
                    },
                )
                continue
            #模型输出格式不合格，这体现了agent harness的容错设计：模型输出不稳定时，runtime不直接失败，而是把错误反馈给模型，让他自我修正
            if kind == "retry":
                agent.last_answer_streamed = False
                agent.record({"role": "assistant", "content": payload, "created_at": now()})
                agent.run_store.write_task_state(task_state)
                continue

            final = (payload or raw).strip()
            agent.last_answer_streamed = bool(answer_stream and answer_stream.emitted)
            agent.record({"role": "assistant", "content": final, "created_at": now()})
            task_state.finish_success(final)
            agent.promote_durable_memory(user_message, final)
            checkpoint = agent.create_checkpoint(task_state, user_message, trigger="run_finished")
            agent.run_store.write_task_state(task_state)
            agent.emit_trace(
                task_state,
                "checkpoint_created",
                {
                    "checkpoint_id": checkpoint["checkpoint_id"],
                    "trigger": "run_finished",
                },
            )
            agent.emit_trace(
                task_state,
                "run_finished",
                {
                    "status": task_state.status,
                    "stop_reason": task_state.stop_reason,
                    "final_answer": final,
                    "run_duration_ms": int((time.monotonic() - run_started_at) * 1000),
                },
            )
            agent.run_store.write_report(task_state, agent.redact_artifact(agent.build_report(task_state)))
            return final

        if attempts >= max_attempts and tool_steps < agent.max_steps:
            final = "已停止：模型连续返回过多格式错误的响应，没有给出有效工具调用或最终回答。"
            task_state.stop_retry_limit(final)
        else:
            final = "已停止：达到步骤上限，但没有得到最终回答。"
            task_state.stop_step_limit(final)
        agent.last_answer_streamed = False
        agent.record({"role": "assistant", "content": final, "created_at": now()})
        agent.promote_durable_memory(user_message, final)#把某些明确要求”记住“的内容提升为长期记忆
        agent.run_store.write_task_state(task_state)
        checkpoint = agent.create_checkpoint(task_state, user_message, trigger=task_state.stop_reason or "run_stopped")
        agent.emit_trace(
            task_state,
            "checkpoint_created",
            {
                "checkpoint_id": checkpoint["checkpoint_id"],
                "trigger": task_state.stop_reason or "run_stopped",
            },
        )
        agent.emit_trace(
            task_state,
            "run_finished",
            {
                "status": task_state.status,
                "stop_reason": task_state.stop_reason,
                "final_answer": final,
                "run_duration_ms": int((time.monotonic() - run_started_at) * 1000),
            },
        )
        agent.run_store.write_report(task_state, agent.redact_artifact(agent.build_report(task_state)))
        return final
