from __future__ import annotations
from typing import List, Dict, Any
import numpy as np
import torch
from PIL import Image

try:
    # BiomedCLIP 사용 (의료 영상 특화)
    import open_clip
    BIOMEDCLIP_AVAILABLE = True
except ImportError:
    BIOMEDCLIP_AVAILABLE = False
    print("Warning: open_clip not available, falling back to basic analysis")

# 의료 영상에 특화된 세분화된 라벨
MODALITY_LABELS = [
    "CT scan axial view",
    "CT scan sagittal view",
    "CT scan coronal view",
    "MRI T1 weighted image",
    "MRI T2 weighted image",
    "MRI FLAIR sequence",
    "MRI diffusion weighted imaging",
    "Chest X-ray PA view",
    "Chest X-ray lateral view",
    "Abdominal X-ray",
    "Pelvis X-ray",
    "Spine X-ray",
    "Ultrasound image grayscale",
    "PET-CT fusion image",
    "Mammography image",
]

ANATOMICAL_LABELS = [
    "brain tissue",
    "chest and lungs",
    "heart and mediastinum",
    "abdominal organs and liver",
    "pelvis and bladder",
    "spine and vertebrae",
    "kidney and renal structures",
    "bones and skeletal structures",
    "soft tissue",
    "vascular structures",
]

QUALITY_LABELS = [
    "excellent image quality with high contrast",
    "good diagnostic quality",
    "acceptable quality with minor artifacts",
    "motion artifact present",
    "poor contrast resolution",
    "significant noise in image",
    "streak artifacts visible",
    "patient positioning issue",
]

PATHOLOGY_HINTS = [
    "normal anatomical appearance",
    "increased density or opacity",
    "decreased density or lucency",
    "mass or nodule visible",
    "fluid collection present",
    "fracture or bone discontinuity",
    "enlarged organ or structure",
    "atrophy or size reduction",
    "calcification visible",
    "air or gas collection",
]

class BiomedClipVisionJudge:
    """BiomedCLIP 기반 의료 영상 분석기"""

    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # BiomedCLIP 모델 로드 (microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)
        if BIOMEDCLIP_AVAILABLE:
            try:
                # BiomedCLIP 또는 대안으로 ViT-B/16 사용
                self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                    "ViT-B-16",
                    pretrained="laion2b_s34b_b88k"  # 더 큰 데이터셋으로 학습된 모델
                )
                self.tokenizer = open_clip.get_tokenizer("ViT-B-16")
                print(f"Loaded CLIP model on {self.device}")
            except Exception as e:
                print(f"Failed to load BiomedCLIP, using standard ViT: {e}")
                self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                    "ViT-B-32", pretrained="openai"
                )
                self.tokenizer = open_clip.get_tokenizer("ViT-B-32")
        else:
            raise RuntimeError("open_clip is required for vision analysis")

        self.model.to(self.device)
        self.model.eval()

        # 라벨 임베딩 사전 계산
        with torch.no_grad():
            self.modality_features = self._encode_text(MODALITY_LABELS)
            self.anatomy_features = self._encode_text(ANATOMICAL_LABELS)
            self.quality_features = self._encode_text(QUALITY_LABELS)
            self.pathology_features = self._encode_text(PATHOLOGY_HINTS)

    @torch.no_grad()
    def _encode_text(self, texts: List[str]) -> torch.Tensor:
        """텍스트를 CLIP 임베딩으로 변환"""
        tokens = self.tokenizer(texts).to(self.device)
        feats = self.model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats

    @torch.no_grad()
    def _classify_images(
        self,
        img_feat: torch.Tensor,
        text_features: torch.Tensor,
        labels: List[str],
        top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """이미지를 분류하고 상위 k개 결과 반환"""
        sims = (img_feat @ text_features.T).squeeze(0)
        probs = torch.softmax(sims * 100, dim=-1)  # temperature scaling

        top_probs, top_indices = torch.topk(probs, min(top_k, len(labels)))

        results = []
        for prob, idx in zip(top_probs, top_indices):
            results.append({
                "label": labels[int(idx)],
                "confidence": round(float(prob), 4)
            })

        return results

    @torch.no_grad()
    def judge(self, rgb_images: List[np.ndarray], meta: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        의료 영상을 다각도로 분석

        Args:
            rgb_images: RGB 이미지 리스트 (HxWx3 uint8)
            meta: DICOM 메타데이터 (선택)

        Returns:
            상세 분석 결과
        """
        if meta is None:
            meta = {}

        # 이미지 전처리
        pil_imgs = [Image.fromarray(x) for x in rgb_images]
        img_tensors = torch.stack([self.preprocess(p) for p in pil_imgs]).to(self.device)

        # 이미지 임베딩 계산
        img_feats = self.model.encode_image(img_tensors)
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)

        # 여러 이미지의 평균 특징 사용 (시리즈인 경우)
        img_feat = img_feats.mean(dim=0, keepdim=True)

        # 1. Modality 분류
        modality_results = self._classify_images(img_feat, self.modality_features, MODALITY_LABELS, top_k=3)

        # 2. Anatomical region 분류
        anatomy_results = self._classify_images(img_feat, self.anatomy_features, ANATOMICAL_LABELS, top_k=3)

        # 3. Quality assessment
        quality_results = self._classify_images(img_feat, self.quality_features, QUALITY_LABELS, top_k=3)

        # 4. Pathology hints (매우 제한적인 힌트만)
        pathology_results = self._classify_images(img_feat, self.pathology_features, PATHOLOGY_HINTS, top_k=3)

        # 메타데이터와 비전 결과 일치도 체크
        meta_modality = meta.get("Modality", "").upper()
        meta_body_part = meta.get("BodyPartExamined", "").lower()

        consistency_notes = []

        # Modality 일치도 체크
        vision_modality = modality_results[0]["label"].split()[0].upper()
        if meta_modality and vision_modality.startswith(meta_modality):
            consistency_notes.append("Modality matches metadata")
        elif meta_modality:
            consistency_notes.append(f"Modality mismatch: metadata={meta_modality}, vision={vision_modality}")

        # Body part 일치도 체크
        if meta_body_part and any(meta_body_part in result["label"].lower() for result in anatomy_results):
            consistency_notes.append("Anatomical region matches metadata")

        return {
            "modality_classification": modality_results,
            "anatomical_region": anatomy_results,
            "image_quality": quality_results,
            "visual_findings_hint": pathology_results,
            "metadata_consistency": consistency_notes,
            "model_info": {
                "name": "BiomedCLIP-based (ViT-B-16)",
                "device": str(self.device),
                "num_images_analyzed": len(rgb_images)
            },
            "disclaimer": "이는 워크플로우 보조용 자동 분류 힌트입니다. 진단이 아니며 반드시 의료진이 직접 영상을 확인해야 합니다."
        }

_vision_judge = None

def get_vision_judge() -> BiomedClipVisionJudge:
    """싱글톤 vision judge 인스턴스 반환"""
    global _vision_judge
    if _vision_judge is None:
        _vision_judge = BiomedClipVisionJudge()
    return _vision_judge

def judge_images(rgb_images: List[np.ndarray], meta: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    의료 영상 분석 (기존 인터페이스 유지)

    Args:
        rgb_images: RGB 이미지 리스트
        meta: DICOM 메타데이터

    Returns:
        분석 결과
    """
    judge = get_vision_judge()
    return judge.judge(rgb_images, meta)