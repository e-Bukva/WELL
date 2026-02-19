import os
import io
import csv
import tempfile
import re
from typing import List, Dict, Any
import pypdf
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables from the project root .env file
# Get the path to the project root (4_Pydantic_AI_Agent directory)
project_root = Path(__file__).resolve().parent.parent.parent
dotenv_path = project_root / '.env'

# Force override of existing environment variables
load_dotenv(dotenv_path, override=True)

# Initialize OpenAI client
api_key = os.getenv("EMBEDDING_API_KEY", "") or "ollama"
openai_client = OpenAI(api_key=api_key, base_url=os.getenv("EMBEDDING_BASE_URL"))

def _split_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences using regex pattern.
    Handles common sentence endings: . ! ? followed by space or end of text.
    Учитывает русский и английский языки, а также сокращения.
    
    Args:
        text: Text to split into sentences
        
    Returns:
        List of sentences
    """
    # Паттерн для разбиения на предложения:
    # Ищем . ! ? которые НЕ являются частью сокращений или чисел
    # Сокращения обычно заканчиваются на маленькую букву перед точкой (например, "т.е.", "др.", "Mr.")
    # Числа с точками (например, "1.5", "2024.") тоже не должны разбиваться
    
    # Более простой подход: ищем . ! ? за которыми идет пробел и заглавная буква (русская или английская)
    # или конец строки/текста
    sentence_pattern = r'(?<=[.!?])\s+(?=[А-ЯЁA-Z])|(?<=[.!?])(?=\n)|(?<=[.!?])(?=\Z)'
    sentences = re.split(sentence_pattern, text)
    # Filter out empty strings and strip whitespace
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences


def _get_overlap_text(prev_chunk: str, overlap_size: int) -> str:
    """
    Получить текст для overlap из предыдущего chunk.
    Берет последние предложения, которые в сумме дают примерно overlap_size символов,
    но всегда начинается с начала предложения.
    
    Args:
        prev_chunk: Предыдущий chunk
        overlap_size: Желаемый размер overlap в символах
        
    Returns:
        Текст для overlap (начинается с начала предложения)
    """
    if not prev_chunk or overlap_size <= 0:
        return ""
    
    # Разбиваем предыдущий chunk на предложения
    sentences = _split_into_sentences(prev_chunk)
    if not sentences:
        return ""
    
    # Берем последние предложения, пока не наберем примерно overlap_size символов
    overlap_sentences = []
    total_length = 0
    
    # Идем с конца и собираем предложения
    for sentence in reversed(sentences):
        sentence_length = len(sentence)
        if total_length + sentence_length <= overlap_size or not overlap_sentences:
            # Добавляем предложение, если оно помещается или это первое предложение
            overlap_sentences.insert(0, sentence)
            total_length += sentence_length
        else:
            # Если добавление следующего предложения превысит overlap_size, останавливаемся
            break
    
    return " ".join(overlap_sentences)


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 0) -> List[str]:
    """
    Split text into chunks respecting paragraph and sentence boundaries.
    
    НОВАЯ ЛОГИКА:
    1. Split текст по параграфам (двойной перенос строки "\n\n")
    2. Chunk size: 1500-2000 символов (используется chunk_size как максимальный размер)
    3. Если параграф больше максимального размера - split по предложениям
    4. Overlap: 200 символов между chunks (используется overlap параметр)
    5. НИКОГДА не обрезает в середине предложения
    
    Args:
        text: The text to chunk
        chunk_size: Maximum size of each chunk in characters (default: 400 for backward compatibility,
                   но рекомендуется использовать 2000)
        overlap: Number of overlapping characters between chunks (default: 0, рекомендуется 200)
        
    Returns:
        List of text chunks
    """
    if not text:
        return []
    
    # Clean the text
    text = text.replace('\r', '')
    text = text.strip()
    
    # Если текст меньше chunk_size, возвращаем его целиком
    if len(text) <= chunk_size:
        return [text] if text else []
    
    # Используем новые параметры по умолчанию, если используются старые значения
    max_chunk_size = chunk_size if chunk_size >= 1500 else 2000
    overlap_size = overlap if overlap > 0 else 200
    
    # 1. Split по параграфам (двойной перенос строки)
    paragraphs = re.split(r'\n\n+', text)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    
    chunks = []
    current_chunk = ""
    
    for paragraph in paragraphs:
        # Если параграф пустой, пропускаем
        if not paragraph:
            continue
        
        # Если параграф больше максимального размера - разбиваем по предложениям
        if len(paragraph) > max_chunk_size:
            sentences = _split_into_sentences(paragraph)
            
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                
                # Если одно предложение больше максимального размера, добавляем как есть
                # (это крайний случай, но лучше не обрезать предложение)
                if len(sentence) > max_chunk_size:
                    # Сохраняем текущий chunk если он есть
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                        current_chunk = ""
                    chunks.append(sentence)
                    continue
                
                # Проверяем, поместится ли предложение в текущий chunk
                separator = " " if current_chunk else ""
                potential_chunk = current_chunk + separator + sentence
                
                if len(potential_chunk) <= max_chunk_size:
                    # Добавляем предложение к текущему chunk
                    current_chunk = potential_chunk
                else:
                    # Текущий chunk заполнен, сохраняем его
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    
                    # Начинаем новый chunk с overlap
                    if overlap_size > 0 and chunks:
                        overlap_text = _get_overlap_text(chunks[-1], overlap_size)
                        if overlap_text:
                            current_chunk = overlap_text + " " + sentence
                        else:
                            current_chunk = sentence
                    else:
                        current_chunk = sentence
        
        else:
            # Параграф помещается в chunk
            separator = "\n\n" if current_chunk else ""
            potential_chunk = current_chunk + separator + paragraph
            
            if len(potential_chunk) <= max_chunk_size:
                # Добавляем параграф к текущему chunk
                current_chunk = potential_chunk
            else:
                # Текущий chunk заполнен, сохраняем его
                if current_chunk:
                    chunks.append(current_chunk.strip())
                
                # Начинаем новый chunk с overlap
                if overlap_size > 0 and chunks:
                    overlap_text = _get_overlap_text(chunks[-1], overlap_size)
                    if overlap_text:
                        # Если overlap содержит параграфы, используем их
                        if "\n\n" in overlap_text:
                            current_chunk = overlap_text + "\n\n" + paragraph
                        else:
                            # Иначе добавляем как обычный текст
                            current_chunk = overlap_text + "\n\n" + paragraph
                    else:
                        current_chunk = paragraph
                else:
                    current_chunk = paragraph
    
    # Добавляем последний chunk если он есть
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    # Фильтруем пустые chunks
    chunks = [chunk for chunk in chunks if chunk]
    
    return chunks

def extract_text_from_pdf(file_content: bytes) -> str:
    """
    Extract text from a PDF file.
    
    Args:
        file_content: Binary content of the PDF file
        
    Returns:
        Extracted text from the PDF
    """
    # Create a temporary file to store the PDF content
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
        temp_file.write(file_content)
        temp_file_path = temp_file.name
    
    try:
        # Open the PDF file
        with open(temp_file_path, 'rb') as file:
            pdf_reader = pypdf.PdfReader(file)
            text = ""
            
            # Extract text from each page
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n\n"
        
        return text
    finally:
        # Clean up the temporary file
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

def extract_text_from_file(file_content: bytes, mime_type: str, file_name: str, config: Dict[str, Any] = None) -> str:
    """
    Extract text from a file based on its MIME type.
    
    Args:
        file_content: Binary content of the file
        mime_type: MIME type of the file
        config: Configuration dictionary with supported_mime_types
        
    Returns:
        Extracted text from the file
    """
    supported_mime_types = []
    if config and 'supported_mime_types' in config:
        supported_mime_types = config['supported_mime_types']
    
    if 'application/pdf' in mime_type:
        return extract_text_from_pdf(file_content)
    elif mime_type.startswith('image'):
        return file_name
    elif config and any(mime_type.startswith(t) for t in supported_mime_types):
        return file_content.decode('utf-8', errors='replace')
    else:
        # For unsupported file types, just try to extract the text
        return file_content.decode('utf-8', errors='replace')

# Model context limit 8192 tokens; API uses ~3.5 chars/token for English -> safe limits
_EMBEDDING_MAX_CHARS_PER_REQUEST = 24_000   # ~6800 tokens per request
_EMBEDDING_MAX_CHARS_PER_CHUNK = 24_000


def create_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Create embeddings for a list of text chunks using OpenAI, with batching.
    Batches are limited by total character count per request (model context limit 8192 tokens).
    
    Args:
        texts: List of text chunks to embed
        
    Returns:
        List of embedding vectors (same order/length as input)
    """
    if not texts:
        return []
    
    try:
        max_chunks_per_batch = int(os.getenv("EMBEDDING_BATCH_SIZE", "10"))
    except ValueError:
        max_chunks_per_batch = 10
    max_chunks_per_batch = max(1, min(max_chunks_per_batch, 100))
    
    model = os.getenv("EMBEDDING_MODEL_CHOICE")
    all_embeddings: List[List[float]] = []
    i = 0
    
    while i < len(texts):
        # Build batch: add chunks until we hit max count or max total chars (stay under 8192 tokens)
        batch = []
        batch_chars = 0
        while i < len(texts) and len(batch) < max_chunks_per_batch:
            chunk = texts[i]
            # Truncate any single chunk that exceeds model limit
            if len(chunk) > _EMBEDDING_MAX_CHARS_PER_CHUNK:
                chunk = chunk[:_EMBEDDING_MAX_CHARS_PER_CHUNK]
            if batch_chars + len(chunk) > _EMBEDDING_MAX_CHARS_PER_REQUEST:
                if not batch:
                    batch.append(chunk)
                    batch_chars += len(chunk)
                    i += 1
                break
            batch.append(chunk)
            batch_chars += len(chunk)
            i += 1
        
        try:
            response = openai_client.embeddings.create(
                model=model,
                input=batch
            )
            embeddings = [item.embedding for item in response.data]
            if len(embeddings) != len(batch):
                raise RuntimeError("Embeddings count mismatch vs input batch")
            all_embeddings.extend(embeddings)
        except Exception as e:
            if max_chunks_per_batch > 1:
                max_chunks_per_batch = max(1, max_chunks_per_batch // 2)
                i -= len(batch)
                continue
            raise
    
    return all_embeddings

def is_tabular_file(mime_type: str, config: Dict[str, Any] = None) -> bool:
    """
    Check if a file is tabular based on its MIME type.
    
    Args:
        mime_type: The MIME type of the file
        config: Optional configuration dictionary
        
    Returns:
        bool: True if the file is tabular (CSV or Excel), False otherwise
    """
    # Default tabular MIME types if config is not provided
    tabular_mime_types = [
        'csv',
        'xlsx',
        'text/csv',
        'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        'application/vnd.google-apps.spreadsheet'
    ]
    
    # Use tabular_mime_types from config if available
    if config and 'tabular_mime_types' in config:
        tabular_mime_types = config['tabular_mime_types']
    
    return any(mime_type.startswith(t) for t in tabular_mime_types)

def extract_schema_from_csv(file_content: bytes) -> List[str]:
    """
    Extract column names from a CSV file.
    
    Args:
        file_content: The binary content of the CSV file
        
    Returns:
        List[str]: List of column names
    """
    try:
        # Decode the CSV content
        text_content = file_content.decode('utf-8', errors='replace')
        csv_reader = csv.reader(io.StringIO(text_content))
        # Get the header row (first row)
        header = next(csv_reader)
        return header
    except Exception as e:
        print(f"Error extracting schema from CSV: {e}")
        return []

def extract_rows_from_csv(file_content: bytes) -> List[Dict[str, Any]]:
    """
    Extract rows from a CSV file as a list of dictionaries.
    
    Args:
        file_content: The binary content of the CSV file
        
    Returns:
        List[Dict[str, Any]]: List of row data as dictionaries
    """
    try:
        # Decode the CSV content
        text_content = file_content.decode('utf-8', errors='replace')
        csv_reader = csv.DictReader(io.StringIO(text_content))
        return list(csv_reader)
    except Exception as e:
        print(f"Error extracting rows from CSV: {e}")
        return []    
