from __future__ import annotations
from typing import List, Dict, Any
import numpy as np
import torch
import open_clip
from PIL import Image

# PoC용: 검사/부위/뷰를 “추정”하는 텍스트 라벨 세트
LABELS = [
    "CT axial pelvis",
    "CT axial abdomen",
    "CT axial chest",
    "CT brain",
    "MRI brain",
    "MRI knee",
    "Chest X-ray",
    "Abdominal X-ray",
    "Ultrasound image",
    "PET scan",
]

QUALITY_FLAGS = [
    "motion artifact",
    "low contrast",
    "very noisy image",
    "good quality medical image",
]

class ClipVisionJudge:
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )
        self.tokenizer = open_clip.get_tokenizer("ViT-B-32")
        self.model.to(self.device)
        self.model.eval()

        self.labels = LABELS
        self.quality = QUALITY_FLAGS

        with torch.no_grad():
            self.text_features_labels = self._encode_text(self.labels)
            self.text_features_quality = self._encode_text(self.quality)

    @torch.no_grad()
    def _encode_text(self, texts: List[str]) -> torch.Tensor:
        tokens = self.tokenizer(texts).to(self.device)
        feats = self.model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats

    @torch.no_grad()
    def judge(self, rgb_images: List[np.ndarray]) -> Dict[str, Any]:
        """
        rgb_images: list of HxWx3 uint8
        반환: top label / quality flag / confidence
        """
        pil_imgs = [Image.fromarray(x) for x in rgb_images]
        img_t = torch.stack([self.preprocess(p) for p in pil_imgs]).to(self.device)

        img_feats = self.model.encode_image(img_t)
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
        img_feat = img_feats.mean(dim=0, keepdim=True)  # 여러 장 평균

        # label 분류
        sims_label = (img_feat @ self.text_features_labels.T).squeeze(0)
        top_i = int(torch.argmax(sims_label).item())
        top_label = self.labels[top_i]
        top_conf = float(torch.softmax(sims_label, dim=-1)[top_i].item())

        # quality 추정
        sims_q = (img_feat @ self.text_features_quality.T).squeeze(0)
        q_i = int(torch.argmax(sims_q).item())
        q_label = self.quality[q_i]
        q_conf = float(torch.softmax(sims_q, dim=-1)[q_i].item())

        return {
            "vision_top_label": top_label,
            "vision_label_conf": round(top_conf, 4),
            "vision_quality_hint": q_label,
            "vision_quality_conf": round(q_conf, 4),
            "note": "PoC용 약한 신호입니다. 진단이 아닌 워크플로우 보조용 힌트로만 사용하세요."
        }
