import os
import time
import numpy as np
import pymupdf 
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from models import Problem, engine, init_db
from tokenizer import LatexTokenizer
from vocabulary import Vocabulary
from word2vec import Word2Vec

client = genai.Client()

class ExtractedProblem(BaseModel):
    problem_number: str = Field(description="Номер на задачата, напр. 'Зад. 1' или '15.'")
    difficulty: str = Field(description="'easy', 'medium' или 'hard' според сложността и групата (А, Б, В)")
    statement_latex: str = Field(description="Пълното условие на задачата с подточките, като всички формули са в LaTeX ($...$)")
    has_diagram: bool = Field(description="True ако задачата изисква чертеж, графика или таблица от страницата, за да се реши")

class PageResult(BaseModel):
    new_topic_started: bool = Field(description="True ако на тази страница започва НОВ урок със заглавие")
    topic_title: str | None = Field(description="Заглавието на новия урок, ако започва такъв, иначе None")
    problems: list[ExtractedProblem] = Field(description="Списък с всички задачи за решаване на тази страница (без теоретичните примери)")

def extract_from_page(img_path: str, current_topic: str) -> PageResult:
    uploaded_file = client.files.upload(file=img_path)
    
    prompt = f"""
    Анализирай тази страница от български учебник по математика за 11. клас.
    Текущият урок от предишната страница е: "{current_topic}".

    Инструкции:
    1. Провери дали на страницата започва НОВ урок (ново голямо заглавие на тема). Ако да, попълни new_topic_started=True и topic_title.
    2. Извлечи всички ЗАДАЧИ за самостоятелна работа / упражнения (обикновено номерирани Зад. 1, 2, 3... или в секция Упражнения). Не извличай самата теория или решените примери в урока.
    3. Използвай валиден LaTeX ($...$) за ВСИЧКИ математически символи, дроби, корени, степени и тригонометрични функции.
    4. Запази оригиналния български текст.
    """

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[uploaded_file, prompt],
            config={
                "response_mime_type": "application/json",
                "response_schema": PageResult,
                "temperature": 0.1, 
            },
        )
        return PageResult.model_validate_json(response.text)
    finally:
        client.files.delete(name=uploaded_file.name)

def load_embedding_resources():
    with Session(engine) as session:
        vocabulary = Vocabulary()
        vocabulary.initialize(session)

    model = Word2Vec.load("models/word2vec.npz")

    vocabulary = Vocabulary()
    vocabulary.load(session)

    print("Vocabulary:", len(vocabulary))
    print("Model:", model.vocabulary_size)

    print("PAD:", vocabulary.token_to_id.get("<PAD>"))
    print("UNK:", vocabulary.token_to_id.get("<UNK>"))

    text = "Намерете производната на функцията x^2"

    tokens = vocabulary.tokenizer.tokenize(text)
    ids = vocabulary.encode(text)

    print("Tokens:", tokens)
    print("IDs:", ids)

    print("Unknown:", ids.count(1))

    print("W_in std:", model.W_in.std())
    print("W_out std:", model.W_out.std())

    embedding = model.get_sentence_embedding(ids)

    print("Embedding:", embedding)
    print("Embedding norm:", np.linalg.norm(embedding))

    return vocabulary, model

def get_embedding(topic: str, statement: str):

    vocabulary, model = load_embedding_resources()
    text_to_embed = f"Тема: {topic}. Задача: {statement}"

    return model.get_sentence_embedding(vocabulary.encode(text_to_embed))

def ingest_book(pdf_path: str, start_page: int = 1, end_page: int | None = None):
    init_db() 
    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    
    if end_page is None or end_page > total_pages:
        end_page = total_pages

    current_topic = "Общ преговор" # Начална тема преди първия урок
    temp_img = "temp_page.png"

    print(f"Започва обработка на {pdf_path} (страници от {start_page} до {end_page})...")

    with Session(engine) as session:
        for page_idx in range(start_page - 1, end_page):
            human_page = page_idx + 1
            print(f"\n--- Обработка на страница {human_page}/{end_page} (Текуща тема: {current_topic}) ---")

            pix = doc[page_idx].get_pixmap(dpi=200)
            pix.save(temp_img)

            try:
                page_data = extract_from_page(temp_img, current_topic)

                if page_data.new_topic_started and page_data.topic_title:
                    current_topic = page_data.topic_title.strip()
                    print(f" -> Открит нов урок: {current_topic}")

                print(f" -> Намерени задачи: {len(page_data.problems)}")

                for prob in page_data.problems:
                    vector = get_embedding(current_topic, prob.statement_latex)
                    
                    db_problem = Problem(
                        grade=11,
                        book_name="Архимед",
                        topic=current_topic,
                        problem_number=prob.problem_number,
                        difficulty=prob.difficulty,
                        statement_latex=prob.statement_latex,
                        has_diagram=prob.has_diagram,
                        embedding=vector,
                    )
                    session.add(db_problem)

                session.commit()
                print(f" -> Страница {human_page} е записана успешно в БД.")

            except Exception as e:
                session.rollback()
                print(f" [ГРЕШКА] на страница {human_page}: {e}")

            time.sleep(2)

    if os.path.exists(temp_img):
        os.remove(temp_img)
    print("\nГотово! Учебникът е качен успешно.")

if __name__ == "__main__":
    ingest_book("./books/11_arhimed.pdf", start_page=13, end_page=15)
