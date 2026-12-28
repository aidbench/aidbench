"""rasbt's AI text detector: ModernBERT-base fine-tuned on rasbt/human-vs-ai-50k, P(AI)."""

from datetime import date

from aidbench.classifier import Classifier, ClassifierDesc
from aidbench.detector import Link


class ModernBert(Classifier):
    def desc(self) -> ClassifierDesc:
        return ClassifierDesc(
            variant="modernbert",
            version=1,
            name="rasbt ModernBERT",
            size="149M",
            repo="rasbt/ai-text-detector-modernbert",
            revision="a6efd4bf6ecd852f332b2569ae0f98cae13b7985",
            base="answerdotai/ModernBERT-base",
            released=date(2026, 8, 11),
            links=[
                Link(
                    kind="blog",
                    url="https://magazine.sebastianraschka.com/p/ai-detector-from-scratch",
                ),
                Link(kind="code", url="https://github.com/rasbt/ai-detector-from-scratch"),
            ],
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
