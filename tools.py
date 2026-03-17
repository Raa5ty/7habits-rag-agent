# tools.py
from langchain_chroma import Chroma
from langchain.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from schemas import AgentResponse


class RetrieverTools:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",  # или другую модель
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        self.personal_retriever = Chroma(
            persist_directory="Chroma_db/7_habits",
            embedding_function=self.embeddings
        ).as_retriever(search_kwargs={"k": 5})
        
        self.leader_retriever = Chroma(
            persist_directory="Chroma_db/leader_for_7habits",
            embedding_function=self.embeddings
        ).as_retriever(search_kwargs={"k": 5})
    
    def _search_personal(self, query: str) -> str:
        """Внутренний метод для поиска по личному развитию"""
        docs = self.personal_retriever.invoke(query)
        return "\n\n".join([doc.page_content for doc in docs])
    
    def _search_leader(self, query: str) -> str:
        """Внутренний метод для поиска по лидерству"""
        docs = self.leader_retriever.invoke(query)
        return "\n\n".join([doc.page_content for doc in docs])
    
    def _format_response(self, answer: str, reasoning: str = None, 
                        primary_habit: str = None, follow_up_question: str = None) -> str:
        """Внутренний метод для форматирования ответа"""
        response = AgentResponse(
            answer=answer,
            follow_up_question=follow_up_question,
            reasoning=reasoning,
        )
        return response.model_dump_json(indent=2, exclude_none=True)
    
    def get_tools(self):
        """Возвращает список инструментов, созданных через замыкания"""
        
        @tool
        def search_personal(query: str) -> str:
            """Ищи информацию в книгах Стивена Кови о личном развитии.
            Используй этот инструмент когда вопрос касается личного роста, 
            самосовершенствования, применения 7 навыков в личной жизни."""
            return self._search_personal(query)
        
        @tool
        def search_leader(query: str) -> str:
            """Ищи информацию в книгах Стивена Кови о лидерстве.
            Используй этот инструмент когда вопрос касается управления командой,
            развития сотрудников, организационных изменений."""
            return self._search_leader(query)
        
        @tool
        def format_response(answer: str, primary_habit: str = None,
                           follow_up_question: str = None, reasoning: str = None) -> str:
            """Форматирует ответ в структурированный JSON.
            ВСЕГДА используй этот инструмент ПОСЛЕ того, как собрал всю информацию!"""
            return self._format_response(answer, primary_habit, follow_up_question, reasoning)
        
        return [search_personal, search_leader, format_response]

# Создаем экземпляр и экспортируем инструменты
retriever_tools = RetrieverTools()
ALL_TOOLS = retriever_tools.get_tools()