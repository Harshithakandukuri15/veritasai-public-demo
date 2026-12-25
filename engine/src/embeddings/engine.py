import numpy as np


class EmbeddingEngine:
    def __init__(
        self,
        model_name,
        device="cpu",
        batch_size=16,
        cpu_threads=2,
        max_sequence_length=256,
    ):
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(cpu_threads)

        self.model_name = model_name
        self.batch_size = batch_size

        self.model = SentenceTransformer(
            model_name,
            device=device,
        )

        self.model.max_seq_length = max_sequence_length

        self.dimensions = (
            self.model.get_sentence_embedding_dimension()
        )

    def encode(self, texts, show_progress=False):
        if not texts:
            return np.empty(
                (0, self.dimensions),
                dtype=np.float32,
            )

        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )

        return np.asarray(
            vectors,
            dtype=np.float32,
        )

    def token_length(self, text):
        return len(
            self.model.tokenizer.encode(
                text,
                add_special_tokens=True,
                truncation=False,
                verbose=False,
            )
        )
