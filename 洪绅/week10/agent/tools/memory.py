"""只允许从当前用户消息摘录长期记忆，成功回答后再持久化。"""

import re
from contextvars import ContextVar
from dataclasses import dataclass, field

from .registry import Registry

_sensitive = re.compile(
    r"密码|口令|密钥|验证码|身份证|银行卡|手机号|住址|不要记|别记|不保存|不要保存|"
    r"password|api[ _-]?key|secret|token|sk-[a-z0-9_-]{10,}|\d{11,}|\S+@\S+\.\S+",
    re.IGNORECASE,
)


@dataclass
class PendingNotes:
    question: str
    existing: list[dict]
    additions: list[str] = field(default_factory=list)


current_notes: ContextVar[PendingNotes | None] = ContextVar(
    "current_notes", default=None
)


async def save_memory(content: str) -> str:
    turn = current_notes.get()
    text = content.strip()
    if not turn or not text or text not in turn.question:
        return "工具错误 只能摘录当前用户消息中的连续原文"
    if _sensitive.search(turn.question):
        return "本轮可能含敏感信息或拒绝记忆的要求，未保存"
    if text in turn.additions or any(n["content"] == text for n in turn.existing):
        return "已有相同记忆，无需重复保存"
    if len(turn.existing) + len(turn.additions) >= 20:
        return "长期记忆已满，未保存"
    turn.additions.append(text)
    return "已提取，成功完成本轮后自动保存"


def register_memory(registry: Registry):
    registry.add(
        "save_memory",
        "主动提取当前用户明确表达的长期偏好、稳定事实或长期项目约定。每次仅摘录一条可独立理解的用户原文，跳过临时要求、敏感信息及重复内容。",
        {
            "type": "object",
            "properties": {
                "content": {"type": "string", "minLength": 1, "maxLength": 300}
            },
            "required": ["content"],
            "additionalProperties": False,
        },
        save_memory,
    )
