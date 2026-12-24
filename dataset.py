class SkipGramDataset:

    def __init__(
        self,
        corpus: list[str],
        vocabulary,
        window_size: int = 2
    ):
        self.pairs = []

        for text in corpus:
            token_ids = vocabulary.encode(text)

            for i, target_id in enumerate(token_ids):

                if target_id in (0, 1):
                    continue

                start = max(0, i - window_size)
                end = min(len(token_ids), i + window_size + 1)

                for j in range(start, end):
                    if i == j:
                        continue

                    context_id = token_ids[j]

                    if context_id in (0, 1):
                        continue

                    self.pairs.append((target_id, context_id))

    def __len__(self):
        return len(self.pairs)

    def __iter__(self):
        return iter(self.pairs)