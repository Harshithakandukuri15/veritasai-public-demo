import numpy as np


LABELS = (
    "contradiction",
    "entailment",
    "neutral",
)


class NLIEngine:
    def __init__(self, config):
        import torch
        from sentence_transformers import CrossEncoder

        self.config = config

        torch.set_num_threads(
            config["torch_threads"]
        )

        self.model = CrossEncoder(
            config["model_name"],
            device=config["device"],
            max_length=config["maximum_tokens"],
            trust_remote_code=False,
        )

        self.model.model.eval()

        label_map = (
            self.model.model.config.id2label
        )

        self.labels = [
            str(label_map[index]).lower()
            for index in range(3)
        ]

        if set(self.labels) != set(LABELS):
            raise ValueError(
                f"Unexpected NLI label mapping: {label_map}"
            )

    def predict(self, pairs):
        import torch

        if not pairs:
            return []

        for premise, hypothesis in pairs:
            if not premise.strip():
                raise ValueError("Empty evidence premise")

            if not hypothesis.strip():
                raise ValueError("Empty research claim")

        with torch.inference_mode():
            raw = self.model.predict(
                pairs,
                batch_size=self.config["batch_size"],
                show_progress_bar=False,
                activation_fn=torch.nn.Identity(),
                apply_softmax=False,
                convert_to_numpy=True,
            )

        logits = np.asarray(
            raw,
            dtype=np.float64,
        )

        if logits.shape != (len(pairs), 3):
            raise ValueError("Invalid NLI output shape")

        if not np.isfinite(logits).all():
            raise ValueError("Non-finite model outputs")

        logits -= logits.max(
            axis=1,
            keepdims=True,
        )

        probabilities = np.exp(logits)

        probabilities /= probabilities.sum(
            axis=1,
            keepdims=True,
        )

        return [
            {
                label: float(row[index])
                for index, label in enumerate(self.labels)
            }
            for row in probabilities
        ]
