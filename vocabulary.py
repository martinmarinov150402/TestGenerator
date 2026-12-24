from collections import Counter

from sqlalchemy import select
from sqlalchemy.orm import Session

from models import VocabularyToken
from tokenizer import LatexTokenizer


class Vocabulary:

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"

    def __init__(self):
        self.tokenizer = LatexTokenizer()

        self.token_to_id = {}
        self.id_to_token = {}
        self.frequencies = {}

    def initialize(self, session: Session):
        tokens = session.scalars(
            select(VocabularyToken)
        ).all()

        existing = {token.token for token in tokens}

        if self.PAD_TOKEN not in existing:
            session.add(
                VocabularyToken(
                    id=0,
                    token=self.PAD_TOKEN,
                    frequency=0
                )
            )

        if self.UNK_TOKEN not in existing:
            session.add(
                VocabularyToken(
                    id=1,
                    token=self.UNK_TOKEN,
                    frequency=0
                )
            )

        session.flush()
        self.load(session)

    def load(self, session: Session):
        tokens = session.scalars(
            select(VocabularyToken).order_by(VocabularyToken.id)
        ).all()

        self.token_to_id = {
            token.token: token.id for token in tokens
        }

        self.id_to_token = {
            token.id: token.token for token in tokens
        }

        self.frequencies = {
            token.id: token.frequency for token in tokens
        }

    def build(
        self,
        session: Session,
        corpus: list[str],
        min_frequency: int = 1
    ):
        self.initialize(session)

        counter = Counter()

        for text in corpus:
            counter.update(self.tokenizer.tokenize(text))

        existing_tokens = session.scalars(
            select(VocabularyToken.token)
        ).all()

        existing = set(existing_tokens)

        next_id = max(self.id_to_token.keys(), default=-1) + 1

        new_tokens = []

        for token, frequency in counter.items():
            if token not in existing and frequency >= min_frequency:

                new_tokens.append(
                    VocabularyToken(
                        id=next_id,
                        token=token,
                        frequency=frequency
                    )
                )

                next_id += 1

        session.add_all(new_tokens)
        session.flush()

        self.load(session)

    def encode(self, text: str) -> list[int]:
        unk_id = self.token_to_id[self.UNK_TOKEN]

        return [
            self.token_to_id.get(token, unk_id)
            for token in self.tokenizer.tokenize(text)
        ]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(
            self.id_to_token.get(token_id, self.UNK_TOKEN)
            for token_id in token_ids
        )

    def __len__(self):
        return len(self.token_to_id)