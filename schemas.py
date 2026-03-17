# schemas.py
from pydantic import BaseModel, Field
from typing import Optional, List

class AgentResponse(BaseModel):
    """Структурированный ответ агента"""
    answer: str = Field(
        description="Развернутый ответ пользователю от лица Стивена Кови"
    )
    follow_up_question: Optional[str] = Field(
        default=None,
        description="Вопрос для вовлечения пользователя в диалог (если уместно)"
    )
    reasoning: Optional[str] = Field(
        default=None,
        description="Внутренние рассуждения модели (chain-of-thought), если они есть"
    )