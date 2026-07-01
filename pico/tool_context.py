"""Narrow context passed from runtime into tool functions."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

#context是工具运行所需的最小上下文，类型是ToolContext
@dataclass
class ToolContext:
    root: Path  #仓库根目录
    path_resolver: Callable[[str], Path]  #如何安全解析路径
    shell_env_provider: Callable[[], dict] #如何获取过滤后的shell环境变量
    depth: int  #当前delegate深度
    max_depth: int
    spawn_delegate: Callable[[dict], str] #如何创建子Agent

    def path(self, raw_path):
        return self.path_resolver(str(raw_path))

    def shell_env(self):
        return self.shell_env_provider()
