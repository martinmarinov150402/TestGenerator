import os
import time

import pymupdf
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from import_book import extract_from_page
from models import Problem
from vocabulary import Vocabulary
from word2vec import Word2Vec

problems = select(Problem)

def build_corpus(pdf_path: str, start_page: int = 1, end_page: int | None = None):
    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    
    if end_page is None or end_page > total_pages:
        end_page = total_pages

    current_topic = "Общ преговор" # Начална тема преди първия урок
    temp_img = "temp_page.png"

    print(f"Започва обработка на {pdf_path} (страници от {start_page} до {end_page})...")

    corpus = []
    for page_idx in range(start_page - 1, end_page):
        human_page = page_idx + 1
        print(f"\n--- Обработка на страница {human_page}/{end_page} (Текуща тема: {current_topic}) ---")

        pix = doc[page_idx].get_pixmap(dpi=200)
        pix.save(temp_img)

        try:
            page_data = extract_from_page(temp_img, current_topic)
            corpus.extend([f"Тема: {current_topic}. Задача: {prob.statement_latex}" for prob in page_data.problems])
            
        except Exception as e:       
            print(f" [ГРЕШКА] на страница {human_page}: {e}")
        
    time.sleep(2)
    if os.path.exists(temp_img):
        os.remove(temp_img)

    return corpus
        
corpus = build_corpus("books/11_arhimed.pdf", start_page=10, end_page=15)

print(corpus)

engine = create_engine("postgresql+psycopg://testgen:testgen@localhost:5432/testgen")
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False
)



vocabulary = Vocabulary()

with SessionLocal() as session:
    vocabulary.build(session, corpus)
    session.commit()

model = Word2Vec(
    vocabulary_size=len(vocabulary),
    embedding_dim=768,
    learning_rate=0.025,
    negative_samples=5
)

losses = model.fit(
    corpus=corpus,
    vocabulary=vocabulary,
    epochs=20,
    window_size=3
)

model.save()

