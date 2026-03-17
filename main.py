# main.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uuid
import json
import logging

from agent_chat import agent
from schemas import AgentResponse

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="7 Habits RAG Agent API")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Модели запросов/ответов
class ChatRequest(BaseModel):
    message: str
    thread_id: Optional[str] = None

class ChatResponse(BaseModel):
    answer: str
    thread_id: str
    follow_up_question: Optional[str] = None
    reasoning: Optional[str] = None

@app.get("/")
async def root():
    return {
        "message": "7 Habits RAG Agent API",
        "docs": "/docs",
        "endpoints": [
            "/chat - POST (отправить сообщение)",
            "/threads/{thread_id}/history - GET (история)"
        ]
    }

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Отправка сообщения в чат"""
    try:
        thread_id = request.thread_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}
        
        logger.info(f"Processing message for thread {thread_id}: {request.message[:50]}...")
        
        # Отправляем запрос агенту
        response = await agent.ainvoke(
            {"messages": [{"role": "user", "content": request.message}]},
            config
        )
        
        # Получаем последнее сообщение
        last_message = response['messages'][-1]
        
        # Пытаемся распарсить как JSON (результат format_response)
        try:
            data = json.loads(last_message.content)
            structured = AgentResponse(**data)
            
            result = ChatResponse(
                answer=structured.answer,
                thread_id=thread_id,
                follow_up_question=structured.follow_up_question,
                reasoning=structured.reasoning
            )
            logger.info(f"Structured response parsed successfully for thread {thread_id}")
            
        except json.JSONDecodeError:
            # Если не JSON - просто текст
            logger.warning(f"Response is not JSON, using raw text for thread {thread_id}")
            result = ChatResponse(
                answer=last_message.content,
                thread_id=thread_id
            )
        except Exception as e:
            logger.error(f"Error parsing response: {e}")
            result = ChatResponse(
                answer=str(last_message.content),
                thread_id=thread_id
            )
        
        return result
        
    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/threads/{thread_id}/history")
async def get_thread_history(thread_id: str):
    """Получить историю диалога"""
    try:
        state = await agent.checkpointer.aget(thread_id)
        if state and "messages" in state:
            messages = []
            for msg in state["messages"]:
                messages.append({
                    "role": msg.type,
                    "content": msg.content
                })
            return {"thread_id": thread_id, "messages": messages}
        return {"thread_id": thread_id, "messages": []}
    except Exception as e:
        logger.error(f"Error getting history: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)