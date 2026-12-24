from datetime import datetime
from sqlalchemy import String, Integer, Text, Boolean, DateTime, Index, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, Session, sessionmaker
from pgvector.sqlalchemy import Vector

class Base(DeclarativeBase):
    pass

class Problem(Base):
    __tablename__ = "problems"

    id: Mapped[int] = mapped_column(primary_key=True)
    grade: Mapped[int] = mapped_column(Integer, default=11, nullable=False)
    book_name: Mapped[str] = mapped_column(String(100), default="Архимед")
    topic: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    problem_number: Mapped[str | None] = mapped_column(String(50))
    difficulty: Mapped[str | None] = mapped_column(String(20))  # 'easy', 'medium', 'hard'
    statement_latex: Mapped[str] = mapped_column(Text, nullable=False)
    solution_latex: Mapped[str | None] = mapped_column(Text)
    has_diagram: Mapped[bool] = mapped_column(Boolean, default=False)
    
    embedding: Mapped[list[float] | None] = mapped_column(Vector(768))
    
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index(
            "ix_textbook_problems_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

class VocabularyToken(Base):
    __tablename__ = "vocabulary"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True
    )

    token: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        nullable=False,
        index=True
    )

    frequency: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False
    )

engine = create_engine("postgresql+psycopg://testgen:testgen@localhost:5432/testgen")

def init_db():
    Base.metadata.create_all(engine)

init_db()

