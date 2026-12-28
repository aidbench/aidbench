"""ModernBERT-Detect (Drayson et al.): ModernBERT-base trained on MAGE and RAID, P(AI)."""

from datetime import date

from aidbench.classifier import Classifier, ClassifierDesc
from aidbench.detector import Link


class ModernBertDetect(Classifier):
    def desc(self) -> ClassifierDesc:
        return ClassifierDesc(
            variant="raid-mage",
            version=1,
            name="ModernBERT-Detect",
            size="149M",
            repo="GeorgeDrayson/modernbert-ai-detection-raid-mage",
            revision="e047d9c56f51a7e5c5ef5b0dd556f519bb9dd624",
            base="answerdotai/ModernBERT-base",
            released=date(2025, 5, 19),
            links=[
                Link(
                    kind="paper",
                    url="https://aclanthology.org/2025.emnlp-main.1506/",
                    title="Drayson et al., EMNLP 2025",
                ),
                Link(kind="code", url="https://github.com/GeorgeDrayson/model_collapse"),
            ],
            license="Apache-2.0",
            batch_size=16,  # 16 x 8,192 tokens fits
            mixed=False,
            ai_index=1,
            # config/detector/modernbert_mage_raid.yaml of the authors' model_collapse repo
            temperature=1.3017339706420898,
            dtype="float32",
            autocast=None,
            max_length=8192,  # its card truncates nothing
            cut=0.7493773102760315,  # ai_confidence_threshold of the same yaml
        )
