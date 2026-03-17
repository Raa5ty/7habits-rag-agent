import re

def clean_markdown_text(text):
    """Очищает Markdown текст от артефактов PDF конвертации"""
    
    # Константы
    END_CHARS = {'.', '!', '?', ':', ';', ',', '—', '-', '»', '"', "'"}
    START_CHARS = {'#', '-', '*'}
    NUM_LIST = re.compile(r'^\d+\.')
    
    lines = text.split('\n')
    cleaned_lines = []
    
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        
        # Пропускаем пустые строки
        if not line:
            if cleaned_lines and cleaned_lines[-1] != '':
                cleaned_lines.append('')
            i += 1
            continue
        
        # Проверка на висячую строку
        is_hanging = (
            len(line) < 100 and
            line[0] not in START_CHARS and
            not NUM_LIST.match(line) and
            line[-1] not in END_CHARS
        )
        
        if is_hanging and i < len(lines) - 1:
            next_line = lines[i + 1].strip()
            
            # Если следующая строка - разделитель страницы
            if next_line.startswith('<!-- Page'):
                # Ищем текст после разделителя
                if i < len(lines) - 2:
                    text_after = lines[i + 2].strip()
                    if text_after and text_after[0].islower():
                        # СОХРАНЯЕМ висячую строку
                        cleaned_lines.append(line)
                        # СОХРАНЯЕМ разделитель
                        cleaned_lines.append(lines[i + 1])
                        # Соединяем с текстом после разделителя
                        lines[i + 2] = text_after  # без line, потому что line уже сохранена
                        i += 2  # переходим к тексту после разделителя
                        continue
                    else:
                        # Если после разделителя не текст, сохраняем всё как есть
                        cleaned_lines.append(line)
                        cleaned_lines.append(lines[i + 1])
                        i += 2
                        continue
            elif next_line and next_line[0].islower():
                # Обычное соединение - ТОЖЕ СОХРАНЯЕМ
                cleaned_lines.append(line + ' ' + next_line)
                i += 2
                continue
            else:
                cleaned_lines.append(line)
                i += 1
        else:
            cleaned_lines.append(line)
            i += 1
    
    # Собираем текст
    text = '\n'.join(cleaned_lines)
    
    # Убираем подчеркивания и лишние пробелы
    text = re.sub(r'_', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' +', ' ', text)
    
    return text.strip()

def clean_markdown_file(md_file_path):
    """Очищает уже сохраненный Markdown файл"""
    
    with open(md_file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    cleaned = clean_markdown_text(content)
    
    # Сохраняем очищенную версию
    cleaned_path = md_file_path.replace('.md', '_cleaned.md')
    with open(cleaned_path, 'w', encoding='utf-8') as f:
        f.write(cleaned)
    
    print(f"✓ Очищенный Markdown сохранен: {cleaned_path}")
    return cleaned

if __name__ == "__main__":
    # Пути к уже сохраненным Markdown файлам
    MD_PATHS = [
        "Books/markdown/7_habits.md",
        "Books/markdown/leader_for_7habits.md"
    ]

    # Загружаем и очищаем Markdown файлы
    for md_path in MD_PATHS:
        clean_markdown_file(md_path)    