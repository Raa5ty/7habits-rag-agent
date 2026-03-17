
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import SummarizationMiddleware
from tools import ALL_TOOLS
from prompt_template import UNIVERSAL_SYSTEM_PROMPT
from dotenv import load_dotenv
import os


load_dotenv()

# Токен (НЕОБЯЗАТЕЛЬНО)
HF_TOKEN = os.environ.get("HF_TOKEN")


# Инициализация модели HF
llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V3",
    task="text-generation",
    max_new_tokens=512,
    do_sample=False,
    temperature=0.3,
    repetition_penalty=1.03,
    huggingfacehub_api_token=HF_TOKEN,
)

# llm = ChatOpenAI(
#     base_url='http://127.0.0.1:1234/v1',
#     api_key="lm-studio",
#     model="qwen/qwen3-4b-2507",
#     temperature=0.2,
#     max_tokens=512,
#     max_retries=2,
# )

# Оборачивание модели в чат-формат
chat_model = ChatHuggingFace(llm=llm) 

# Чекпоинтер для сохранения состояния агента между сессиями
checkpointer = InMemorySaver()

# Middleware для суммаризации диалогов и управления контекстом
summarization = SummarizationMiddleware(
    model=chat_model, # Model to use for summarization
    trigger=[("messages", 10), ("tokens", 2000)],
    keep=("messages", 5)
)

agent = create_agent(
    model=chat_model,
    tools=ALL_TOOLS,
    system_prompt=UNIVERSAL_SYSTEM_PROMPT,
    checkpointer=checkpointer, 
    middleware=[summarization]
)
# Экспортируем агента для использования в main.py
__all__ = ['agent']