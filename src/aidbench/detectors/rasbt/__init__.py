"""rasbt's AI text detector: ModernBERT-base fine-tuned on rasbt/human-vs-ai-50k, P(AI)."""

from aidbench.classifier import Classifier, ClassifierMeta


class ModernBert(Classifier):
    def meta(self) -> ClassifierMeta:
        return ClassifierMeta(
            variant="modernbert",
            version=1,
            repo="rasbt/ai-text-detector-modernbert",
            revision="a6efd4bf6ecd852f332b2569ae0f98cae13b7985",
            reference="https://huggingface.co/rasbt/ai-text-detector-modernbert",
            license="Apache-2.0",
            batch_size=16,  # 16 x 8,192 tokens fits
            mixed=False,
            ai_index=1,
            temperature=1.566228609277514,  # its detector-config.json
            dtype="bfloat16",  # as trained and shipped
            autocast=None,
            max_length=8192,
            cut=0.5,  # decision_threshold of detector-config.json
        )
