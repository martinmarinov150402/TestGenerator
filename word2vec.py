from pathlib import Path

import numpy as np

from dataset import SkipGramDataset


class Word2Vec:

    def __init__(
        self,
        vocabulary_size: int,
        embedding_dim: int = 128,
        learning_rate: float = 0.025,
        negative_samples: int = 5,
        seed: int = 42
    ):
        self.vocabulary_size = vocabulary_size
        self.embedding_dim = embedding_dim
        self.learning_rate = learning_rate
        self.negative_samples = negative_samples

        rng = np.random.default_rng(seed)
        self.rng = rng

   
        self.W_in = rng.uniform(
            -0.5 / embedding_dim,
            0.5 / embedding_dim,
            (vocabulary_size, embedding_dim)
        )

        self.W_out = np.zeros(
            (vocabulary_size, embedding_dim)
        )

        self.W_in[0] = 0.0

    @staticmethod
    def sigmoid(x):
        x = np.clip(x, -15, 15)
        return 1.0 / (1.0 + np.exp(-x))

    def train_pair(
        self,
        target_id: int,
        context_id: int,
        negative_ids: np.ndarray
    ) -> float:

        v = self.W_in[target_id].copy()

        u_positive = self.W_out[context_id].copy()

        u_negative = self.W_out[negative_ids].copy()

        positive_score = np.dot(v, u_positive)

        negative_scores = u_negative @ v

        positive_loss = np.logaddexp(0, -positive_score)

        negative_loss = np.logaddexp(
            0, negative_scores
        ).sum()

        loss = positive_loss + negative_loss

        positive_gradient = self.sigmoid(positive_score) - 1

        negative_gradient = self.sigmoid(negative_scores)

        grad_v = positive_gradient * u_positive

        grad_v += negative_gradient @ u_negative

        grad_u_positive = positive_gradient * v

        grad_u_negative = negative_gradient[:, None] * v

        self.W_in[target_id] -= (
            self.learning_rate * grad_v
        )

        self.W_out[context_id] -= (
            self.learning_rate * grad_u_positive
        )

        np.add.at(
            self.W_out,
            negative_ids,
            -self.learning_rate * grad_u_negative
        )

        return float(loss)

    def fit(
        self,
        corpus: list[str],
        vocabulary,
        epochs: int = 10,
        window_size: int = 2
    ):

        dataset = SkipGramDataset(
            corpus,
            vocabulary,
            window_size
        )

        if len(dataset) == 0:
            raise ValueError("No training pairs generated.")

        frequencies = np.zeros(self.vocabulary_size)

        for text in corpus:
            token_ids = vocabulary.encode(text)

            frequencies += np.bincount(
                token_ids,
                minlength=self.vocabulary_size
            )

        frequencies[0:2] = 0

        distribution = frequencies ** 0.75

        if distribution.sum() == 0:
            raise ValueError("No valid tokens for negative sampling.")

        distribution /= distribution.sum()

        losses = []

        for epoch in range(epochs):

            pairs = list(dataset)
            self.rng.shuffle(pairs)

            total_loss = 0.0

            for target_id, context_id in pairs:

                negative_ids = self.rng.choice(
                    self.vocabulary_size,
                    size=self.negative_samples,
                    p=distribution
                )

                while np.any(negative_ids == context_id):
                    mask = negative_ids == context_id

                    negative_ids[mask] = self.rng.choice(
                        self.vocabulary_size,
                        size=mask.sum(),
                        p=distribution
                    )

                loss = self.train_pair(
                    target_id,
                    context_id,
                    negative_ids
                )

                total_loss += loss

            average_loss = total_loss / len(pairs)
            losses.append(average_loss)

            print(
                f"Epoch {epoch + 1}/{epochs} "
                f"- Loss: {average_loss:.6f}"
            )

        return losses

    def save(self, path = "models/word2vec.npz"):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        np.savez(
            path,
            W_in=self.W_in,
            W_out=self.W_out,
            vocabulary_size=self.vocabulary_size,
            embedding_dim=self.embedding_dim,
            learning_rate=self.learning_rate,
            negative_samples=self.negative_samples
        )


    @classmethod
    def load(cls, path: str = "models/word2vec.npz"):
        data = np.load(path)

        model = cls(
            vocabulary_size=int(data["vocabulary_size"]),
            embedding_dim=int(data["embedding_dim"]),
            learning_rate=float(data["learning_rate"]),
            negative_samples=int(data["negative_samples"])
        )

        model.W_in = data["W_in"]
        model.W_out = data["W_out"]

        return model

    def get_embedding(self, token_id: int) -> np.ndarray:
        return self.W_in[token_id]

    def get_sentence_embedding(
        self,
        token_ids: list[int]
    ) -> np.ndarray:

        token_ids = [
            token_id for token_id in token_ids
            if token_id not in (0, 1)
        ]

        if not token_ids:
            return np.zeros(self.embedding_dim)

        return np.mean(
            self.W_in[token_ids],
            axis=0
        )