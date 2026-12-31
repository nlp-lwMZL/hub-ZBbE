"""calculator：一个用有限状态机驱动的极简 Agent，内置计算器与联网搜索工具。

    from calculator import Agent, OpenAIConfig, OpenAIPolicy, build_default_registry

    registry = build_default_registry()
    agent = Agent(registry, OpenAIPolicy(OpenAIConfig(api_key="..."), registry))
    print(agent.run("帮我算一下 (12+8)*3/4 等于多少").answer)
"""

from .agent import (
    TRANSITIONS,
    Agent,
    AgentEvent,
    AgentState,
    Context,
    Decision,
    Observation,
    Policy,
    RunResult,
    ToolCall,
)
from .llm import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    ChatClient,
    LLMError,
    OpenAIConfig,
    OpenAIPolicy,
    build_client,
)
from .subagent import build_subagent_tool
from .state_machine import (
    InvalidTransition,
    StateMachine,
    StateMachineError,
    Transition,
    TransitionStep,
)
from .tools import (
    CALCULATOR,
    Tool,
    ToolAlreadyRegistered,
    ToolError,
    ToolNotFound,
    ToolRegistry,
    ToolResult,
    build_default_registry,
    calculate,
    format_number,
)
from .web_search import (
    DEFAULT_SEARCH_ENDPOINT,
    WEB_SEARCH,
    web_search,
)

__version__ = "1.2.0"

__all__ = [
    "Agent",
    "AgentEvent",
    "AgentState",
    "CALCULATOR",
    "ChatClient",
    "Context",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DEFAULT_SEARCH_ENDPOINT",
    "Decision",
    "InvalidTransition",
    "LLMError",
    "Observation",
    "OpenAIConfig",
    "OpenAIPolicy",
    "Policy",
    "RunResult",
    "StateMachine",
    "StateMachineError",
    "TRANSITIONS",
    "Tool",
    "ToolAlreadyRegistered",
    "ToolCall",
    "ToolError",
    "ToolNotFound",
    "ToolRegistry",
    "ToolResult",
    "Transition",
    "TransitionStep",
    "WEB_SEARCH",
    "build_client",
    "build_default_registry",
    "build_subagent_tool",
    "calculate",
    "format_number",
    "web_search",
    "__version__",
]
