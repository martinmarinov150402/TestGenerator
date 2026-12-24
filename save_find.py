from sqlalchemy import select
from sqlalchemy.orm import Session
from models import Problem, engine

def save_problem(session: Session, prob_data, vector: list[float]):
    new_problem = Problem(
        grade=11,
        topic=prob_data.topic,
        problem_number=prob_data.problem_number,
        difficulty=prob_data.difficulty,
        statement_latex=prob_data.statement_latex,
        has_diagram=prob_data.has_diagram,
        embedding=vector, 
    )
    session.add(new_problem)
    session.commit()


def find_similar_problems(
    session: Session, 
    query_vector: list[float], 
    difficulty: str | None = None,
    limit: int = 4
) -> list[Problem]:
    
    stmt = (
        select(Problem)
        .where(Problem.has_diagram == False)  # Изключваме задачите с чертежи
    )

    if difficulty:
        stmt = stmt.where(Problem.difficulty == difficulty)

    stmt = stmt.order_by(Problem.embedding.cosine_distance(query_vector)).limit(limit)

    return list(session.scalars(stmt).all())
