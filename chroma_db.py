from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_text_splitters import MarkdownTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_chroma import Chroma
from cleaner_md import clean_markdown_text
import re
import os

# Конфигурация
PDF_PATHS = [
    "Books/7_habits.pdf",
    "Books/leader_for_7habits.pdf"
]

BOOK_NAMES = [
    "7_habits",
    "leader_for_7habits"
]

# Папки для сохранения
MD_FOLDER = "Books/markdown"
CHROMA_FOLDER = "Сhroma_db"

# Создаем папки, если их нет
os.makedirs(MD_FOLDER, exist_ok=True)
os.makedirs(CHROMA_FOLDER, exist_ok=True)

def load_and_save_markdown_cleaned(pdf_path, book_name):
    """Загружает PDF, очищает и сохраняет как Markdown"""
    
    print(f"\n{'='*50}")
    print(f"Обработка: {book_name}")
    print(f"{'='*50}")
    
    # 1. Загружаем PDF через PyMuPDF4LLMLoader
    loader = PyMuPDF4LLMLoader(pdf_path)
    documents = loader.load()
    print(f"✓ Загружено {len(documents)} страниц")
    
    # 2. Очищаем каждую страницу
    print("🧹 Очистка текста от артефактов...")
    cleaned_documents = []
    total_chars_before = 0
    total_chars_after = 0
    
    for i, doc in enumerate(documents):
        original_len = len(doc.page_content)
        total_chars_before += original_len
        
        # Очищаем содержимое страницы
        cleaned_text = clean_markdown_text(doc.page_content)
        cleaned_len = len(cleaned_text)
        total_chars_after += cleaned_len
        
        # Создаем новый документ с очищенным текстом и копируем метаданные
        cleaned_doc = Document(
            page_content=cleaned_text,
            metadata=doc.metadata.copy()  # копируем метаданные
        )
        cleaned_documents.append(cleaned_doc)
        
        # Логируем прогресс для первых страниц
        if i < 3:
            print(f"  Страница {doc.metadata.get('page', i+1)}: {original_len} -> {cleaned_len} символов")
    
    print(f"  Всего: {total_chars_before} -> {total_chars_after} символов")
    print(f"  Сжатие: {(1 - total_chars_after/total_chars_before)*100:.1f}%")
    
    # 3. Сохраняем очищенный Markdown файл
    md_file_path = os.path.join(MD_FOLDER, f"{book_name}.md")
    
    full_markdown = ""
    for doc in cleaned_documents:
        page_num = doc.metadata.get('page', 'unknown')
        full_markdown += f"\n\n<!-- Page {page_num} -->\n\n"
        full_markdown += doc.page_content
    
    with open(md_file_path, 'w', encoding='utf-8') as f:
        f.write(full_markdown)
    
    print(f"✓ Очищенный Markdown сохранен: {md_file_path}")
    print(f"  Размер файла: {len(full_markdown) / 1024:.1f} KB")
    
    return cleaned_documents

def split_into_chunks(documents, book_name):
    """Разбивает документы на чанки с обрезкой обрывков"""
    
    print(f"\n--- Разбиение на чанки: {book_name} ---")
    
    # Создаем сплиттер
    text_splitter = MarkdownTextSplitter(
        chunk_size=3000,
        chunk_overlap=300,
        length_function=len,
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"✓ Создано {len(chunks)} чанков")
    
    # Обрабатываем каждый чанк
    processed_chunks = []
    
    for i, chunk in enumerate(chunks):
        text = chunk.page_content
        
        # Обрезаем начало до целого предложения
        start_match = re.search(r'[.!?]\s+[А-ЯA-Z]', text[:500])
        if start_match and start_match.start() > 100:
            text = text[start_match.start()+1:].lstrip()
        
        # Обрезаем конец до целого предложения
        if not text.rstrip().endswith(('.', '!', '?')):
            # Ищем последний знак препинания
            for match in re.finditer(r'[.!?](?:\s|$)', text[-500:]):
                last_match = match
            if 'last_match' in locals():
                text = text[:len(text)-500+last_match.end()].rstrip()
        
        # Проверяем, не слишком ли маленький чанк
        if len(text) < 500 and i < len(chunks) - 1:
            # Добавляем к следующему чанку
            chunks[i+1].page_content = text + " " + chunks[i+1].page_content
            continue
        
        # Создаем новый документ
        processed = Document(
            page_content=text.strip(),
            metadata=chunk.metadata.copy()
        )
        processed_chunks.append(processed)
    
    # Статистика
    sizes = [len(c.page_content) for c in processed_chunks]
    print(f"  После обработки: {len(processed_chunks)} чанков")
    print(f"  Размеры: мин={min(sizes)}, макс={max(sizes)}, ср={sum(sizes)/len(sizes):.0f}")
    
    return processed_chunks

def create_vector_database(chunks, book_name):
    """Создает и сохраняет векторную базу данных"""
    
    print(f"\n--- Создание векторной БД: {book_name} ---")
    
    # Инициализируем русскоязычную эмбеддинг модель
    print("Загрузка эмбеддинг модели...")
    embeddings = HuggingFaceEmbeddings(   
        # Альтернативы для русского языка:
        model_name="intfloat/multilingual-e5-small",  # легкая и быстрая, поддерживает русский
        # model_name="intfloat/multilingual-e5-large"  # более мощная, но тяжелее
        # model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",  # Поддерживает русский!
        model_kwargs={'device': 'cpu'},  # или 'cuda' если есть GPU
        encode_kwargs={'normalize_embeddings': True}  # для cosine similarity
    )
    
    # Создаем векторное хранилище
    persist_directory = os.path.join(CHROMA_FOLDER, book_name)
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}  # используем косинусное расстояние
    )
    
    # Сохраняем на диск
    # vectorstore.persist()
    print(f"✓ Векторная БД сохранена: {persist_directory}")
    print(f"  Количество чанков в БД: {vectorstore._collection.count()}")
    
    return vectorstore

def test_vector_database(vectorstore, book_name):
    """Тестирует созданную БД простым запросом"""
    
    print(f"\n--- Тестирование БД: {book_name} ---")
    
    # Тестовые запросы на русском
    test_queries = [
        "Что такое эффективность?",
        "Какие основные принципы описаны в книге?",
        "Что такое 7 навыков?",
    ]
    
    for query in test_queries:
        print(f"\nЗапрос: '{query}'")
        results = vectorstore.similarity_search(query, k=2)
        
        for i, doc in enumerate(results):
            print(f"  Результат {i+1}:")
            print(f"    Страница: {doc.metadata.get('page', 'unknown')}")
            print(f"    Текст: {doc.page_content[:150]}...")
            print()

# ГЛАВНЫЙ ПАЙПЛАЙН
def main():
    """Основная функция для обработки всех книг"""
    
    print("🚀 НАЧАЛО ОБРАБОТКИ КНИГ")
    print("="*60)
    
    vector_stores = {}
    
    for pdf_path, book_name in zip(PDF_PATHS, BOOK_NAMES):
        try:
            # ШАГ 1: Загрузка и сохранение в Markdown
            documents = load_and_save_markdown_cleaned(pdf_path, book_name)
            
            # ШАГ 2: Разбиение на чанки
            chunks = split_into_chunks(documents, book_name)
            
            # ШАГ 3: Создание векторной БД
            vectorstore = create_vector_database(chunks, book_name)
            
            # Сохраняем для последующего использования
            vector_stores[book_name] = vectorstore
            
            # ШАГ 4: Тестирование
            test_vector_database(vectorstore, book_name)
            
            print(f"\n✅ Книга '{book_name}' успешно обработана!\n")
            
        except Exception as e:
            print(f"❌ Ошибка при обработке {book_name}: {e}")
            continue
    
    print("="*60)
    print("🎉 ВСЕ КНИГИ ОБРАБОТАНЫ!")
    print(f"Созданы БД для книг: {list(vector_stores.keys())}")
    
    return vector_stores

# Функция для загрузки существующих БД (для использования в других модулях)
def load_vector_databases():
    """Загружает существующие векторные БД"""
    
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    vector_stores = {}
    
    for book_name in BOOK_NAMES:
        persist_dir = os.path.join(CHROMA_FOLDER, book_name)
        if os.path.exists(persist_dir):
            vector_stores[book_name] = Chroma(
                persist_directory=persist_dir,
                embedding_function=embeddings
            )
            print(f"✓ Загружена БД: {book_name}")
    
    return vector_stores

if __name__ == "__main__":
    # Запускаем полный пайплайн
    vector_stores = main()
    
    # Пример использования для агента (комментарий)
    """
    # В другом модуле для агента:
    
    from your_agent_module import create_agent
    
    # Загружаем БД
    vector_stores = load_vector_databases()
    
    # Создаем ретриверы
    retrievers = {}
    for name, vstore in vector_stores.items():
        retrievers[name] = vstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}  # количество результатов
        )
    
    # Создаем агента с двумя ретриверами
    agent = create_agent(retrievers)
    """