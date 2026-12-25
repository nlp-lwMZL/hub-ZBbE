"""calculator：一个用有限状态机驱动的极简 Agent，内置计算器工具。

    from calculator import Agent, build_default_registry

    agent = Agent(build_default_registry())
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
    RuleBasedPolicy,
    RunResult,
    ToolCall,
    extract_expression,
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

__version__ = "1.0.0"

__all__ = [
    "Agent",
    "AgentEvent",
    "AgentState",
    "CALCULATOR",
    "ChatClient",
    "Context",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "Decision",
    "InvalidTransition",
    "LLMError",
    "Observation",
    "OpenAIConfig",
    "OpenAIPolicy",
    "Policy",
    "RuleBasedPolicy",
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
    "build_client",
    "build_default_registry",
    "calculate",
    "extract_expression",
    "format_number",
    "__version__",
]
