import numpy as np

class Embedding:

    def __init__(
        self,
        vocabulary_size: int,
        embedding_dim: int = 128,
        seed: int = 42
    ):
        self.vocabulary_size = vocabulary_size
        self.embedding_dim = embedding_dim

        rng = np.random.default_rng(seed)

        self.weights = rng.normal(
            0.0,
            0.01,
            (vocabulary_size, embedding_dim)
        )

        self.weights[0] = 0.0

    def forward(self, token_ids: list[int]) -> np.ndarray:
        return self.weights[token_ids]

    def get_embedding(self, token_id: int) -> np.ndarray:
        return self.weights[token_id]

    def __call__(self, token_ids: list[int]) -> np.ndarray:
        return self.forward(token_ids)