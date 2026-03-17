# main.py
from agent_chat import agent
from schemas import AgentResponse
import asyncio
import uuid
import json


# Функция использования
async def chat():
    # Генерируем уникальный ID для этой сессии
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    print(f"🆔 ID сессии: {thread_id}")
    print("Это чат со Стивеном Кови!")
    print("Спрашивайте всё что вы хотите знать о 7 навыках для личного роста или лидерства в команде.")
    print("Введите 'exit' для выхода\n")
    
    while True:
        try:
            user_input = input("Вы: ")
            if user_input.lower() == "exit":
                print("До свидания!")
                break

            # Агент автоматически использует конфиг для управления памятью
            response = await agent.ainvoke(
                {"messages": [{"role": "user", "content": user_input}]},
                config)

            last_message = response['messages'][-1]

            # Пытаемся распарсить как JSON (результат format_response)
            try:
                data = json.loads(last_message.content)
                structured = AgentResponse(**data)

                print(f"\n🤵 Стивен Кови: {structured.answer}")
                
                if structured.follow_up_question:
                    print(f"💭 {structured.follow_up_question}")
            except:
                # Если не JSON - просто выводим текст
                print(f"\n🤵 Стивен Кови: {last_message.content}")
            print()

            print('************************************\n')
            
        except KeyboardInterrupt:
            print("\nДо свидания!")
            break
        except Exception as e:
            print(f"\n❌ Ошибка: {e}")
            print("Продолжаем...\n")

if __name__ == "__main__":
    asyncio.run(chat())