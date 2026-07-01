"""Stable prompt prefix construction."""

import hashlib
import json
import textwrap
from dataclasses import dataclass

from .workspace import now


@dataclass
class PromptPrefix:
    # prefix 除了文本本身，还带一小份元数据，
    # 这样 runtime 才能明确判断 prefix 是否可以复用。
    text: str #真正会进入 prompt 的稳定前缀文本。
    hash: str #对 text 算出来的 sha256 指纹。它用来表示“这份前缀文本是不是变了”。
    workspace_fingerprint: str #当前仓库基础信息的指纹。它用来判断仓库上下文有没有变化，比如分支、git status、README 等。
    tool_signature: str #工具说明的指纹。它用来表示工具集合、工具参数、风险标记、工具描述有没有变化。
    built_at: str #这个prefix是什么时候构建的，


#给当前工具集合生成一个稳定指纹
def tool_signature(tools):
    payload = []
    for name in sorted(tools):
        tool = tools[name]
        payload.append(
            {
                "name": name,
                "schema": tool["schema"],
                "risky": tool["risky"],
                "description": tool["description"],
            }
        )
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def build_prompt_prefix(workspace, tools, built_at=None):
    tool_lines = []
    for name, tool in tools.items():
        fields = ", ".join(f"{key}: {value}" for key, value in tool["schema"].items())
        risk = "需要审批" if tool["risky"] else "安全"
        tool_lines.append(f"- {name}({fields}) [{risk}] {tool['description']}")
    tool_text = "\n".join(tool_lines)
    examples = "\n".join(
        [
            '<tool>{"name":"list_files","args":{"path":"."}}</tool>',
            '<tool>{"name":"read_file","args":{"path":"README.md","start":1,"end":80}}</tool>',
            '<tool name="write_file" path="binary_search.py"><content>def binary_search(nums, target):\n    return -1\n</content></tool>',
            '<tool name="patch_file" path="binary_search.py"><old_text>return -1</old_text><new_text>return mid</new_text></tool>',
            '<tool>{"name":"run_shell","args":{"command":"uv run --with pytest python -m pytest -q","timeout":20}}</tool>',
            "<final>完成。</final>",
        ]
    )
    # prefix 可以理解成 agent 的“工作手册”：
    # 它是谁、工具怎么调用、当前仓库是什么状态，都写在这里。
    text = textwrap.dedent(
        f"""\
        你是 pico，一个在本地代码仓库中工作的轻量级 coding agent。

        规则：
        - 需要了解工作区时，使用工具，不要凭空猜测。
        - 每次只返回一个 <tool>...</tool> 或一个 <final>...</final>。
        - 工具调用必须采用这种格式：
          <tool>{{"name":"tool_name","args":{{...}}}}</tool>
        - 对于包含多行文本的 write_file 和 patch_file，优先使用 XML 风格：
          <tool name="write_file" path="file.py"><content>...</content></tool>
        - 最终回答必须采用这种格式：
          <final>你的回答</final>
        - 不要编造工具结果。
        - 回答要简洁、具体。
        - 如果用户要求创建或更新明确路径的文件，请使用 write_file 或 patch_file，不要反复列目录。
        - 为已有代码编写测试之前，先阅读实现。
        - 编写测试时，除非用户明确要求修改代码，否则要匹配当前实现。
        - 新文件应该完整且可运行，包括明显需要的 import。
        - 如果同一个工具调用和同一组参数没有带来帮助，不要重复调用。请选择其他工具，或者返回最终回答。
        - 必填工具参数不能为空。不要用 args={{}} 调用 read_file、write_file、patch_file、run_shell 或 delegate。

        工具：
        {tool_text}

        有效响应示例：
        {examples}

        {workspace.text()}
        """
    ).strip()
    signature = tool_signature(tools)
    return PromptPrefix(
        text=text,
        hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        workspace_fingerprint=workspace.fingerprint(),
        tool_signature=signature,
        built_at=built_at or now(),
    )
