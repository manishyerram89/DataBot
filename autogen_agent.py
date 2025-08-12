from typing import Any, Dict, Callable
from autogen import AssistantAgent, UserProxyAgent

# We *register* python callables as tools the Assistant can call.
class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, Callable[..., Any]] = {}

    def register(self, name: str, fn: Callable[..., Any]):
        self._tools[name] = fn

    def call(self, name: str, **kwargs):
        if name not in self._tools:
            return {"error": f"unknown tool {name}"}
        return self._tools[name](**kwargs)

def build_agents(tool_registry: ToolRegistry):
    # For this minimal demo we won't enable remote LLM chats.
    # We just simulate a coordinator that calls tools directly.
    assistant = AssistantAgent("assistant", llm_config=False)
    user = UserProxyAgent("user", code_execution_config=False)
    return assistant, user, tool_registry
