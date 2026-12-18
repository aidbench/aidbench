"""ModernBERT-Detect (Drayson et al.): ModernBERT-base trained on MAGE and RAID, P(AI)."""

from aidbench.classifier import Classifier, ClassifierMeta


class ModernBertDetect(Classifier):
    def meta(self) -> ClassifierMeta:
        return ClassifierMeta(
            variant="raid-mage",
            version=1,
            repo="GeorgeDrayson/modernbert-ai-detection-raid-mage",
            revision="e047d9c56f51a7e5c5ef5b0dd556f519bb9dd624",
            reference="https://huggingface.co/GeorgeDrayson/modernbert-ai-detection-raid-mage",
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
