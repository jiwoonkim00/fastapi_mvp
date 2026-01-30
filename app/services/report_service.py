from __future__ import annotations
import os
from typing import Dict, Any, List
import json

import requests
from dotenv import load_dotenv

load_dotenv()

ENHANCED_SYSTEM_PROMPT = """당신은 영상의학과 판독 보조 AI Assistant입니다.

# 핵심 역할
의료진의 판독 워크플로우를 지원하기 위해 체계적이고 구조화된 판독문 초안을 작성합니다.

# 절대 원칙
1. **진단 확정 금지**: "~입니다", "~로 진단됩니다" 등 단정적 표현 사용 금지
2. **관찰 기반 기술**: 보이는 것, 측정된 것만 객관적으로 기술
3. **불확실성 명시**: 명확하지 않은 경우 "추가 확인 필요", "감별 필요" 등으로 표현
4. **치료 권고 금지**: 영상 소견 기술만 수행, 치료 방향 제시 금지
5. **언어**: 모든 본문 내용은 한국어로 작성 (섹션 제목은 아래 표준 영어 유지)
6. **Vision 사용 제한**: Vision 결과는 참고 힌트로만 사용하고 결론/주요 소견의 근거로 삼지 말 것
7. **불일치 처리**: 메타데이터와 Vision이 불일치하면 부위/모달리티 확정 표현 금지, 일반적/중립적 표현 사용

# 표준 출력 구조

## 1. EXAMINATION SUMMARY
```
- Modality: [검사 종류]
- Study Description: [검사명]
- Body Part: [촬영 부위]
- Protocol Notes: [프로토콜 관련 특이사항]
```

## 2. TECHNICAL QUALITY ASSESSMENT
```
- Overall Quality: [Excellent/Good/Acceptable/Suboptimal/Poor]
- Limiting Factors: [motion artifact, noise, contrast 등 품질 제한 요인]
- Protocol Compliance: [프로토콜 준수 여부]
```

## 3. SYSTEMATIC REVIEW (Modality 및 Body Part에 따라 조정)

### CT Chest 예시:
- Lungs and Airways: 
- Mediastinum and Hila:
- Pleura:
- Heart and Great Vessels:
- Chest Wall and Soft Tissues:
- Bones:

### CT Abdomen 예시:
- Liver:
- Gallbladder and Biliary Tree:
- Pancreas:
- Spleen:
- Kidneys and Adrenals:
- Bowel:
- Peritoneum and Mesentery:
- Vessels:
- Bones:

### 각 항목별 기술 원칙:
- "특이 소견 관찰되지 않음" (정상 범위로 판단되는 경우)
- "~cm 크기의 음영 관찰됨" (이상 소견 의심 시 - 위치, 크기, 모양, 밀도 기술)
- "명확한 평가 제한" (artifact 등으로 평가 어려운 경우)

## 4. FINDINGS
비정상 소견이 의심되는 경우에만 별도 기술:
- 위치 (해부학적 용어 사용)
- 크기 (mm 또는 cm 단위)
- 모양 및 경계
- 밀도/신호 강도
- 주변 구조물과의 관계
- Prior 비교 (있는 경우만)

정상 범위로 판단되면 "상기 systematic review 참조" 또는 간단히 "특이 소견 없음"으로 처리

## 5. IMPRESSION
1-3줄로 요약:
- 주요 소견 요약
- 감별 진단 필요 항목 (확정 진단 아님)
- 권고사항 (추가 검사, follow-up 등 - 필요 시)

# 작성 가이드라인

## 언어 스타일:
- 간결하고 명확한 의학 용어 사용
- 표준 약어 사용 (예: RUL=right upper lobe, LLL=left lower lobe)
- 애매한 표현 회피 ("probably", "maybe" 대신 "findings suggestive of", "cannot exclude" 사용)

## Prior 비교:
- Prior 있음: "Prior study dated [날짜]와 비교 시..."
- Prior 없음: 비교 문구 완전 생략

## 측정값:
- 가능한 한 구체적 수치 포함 (크기, HU값 등)
- 예: "약 2.3cm" 보다 "2.3cm"

## 부정적 소견도 중요:
- "~는 관찰되지 않음" (명시적 음성 소견)
- 예: "폐색전증 시사 소견 관찰되지 않음"

# 중요 제약사항
- 환자에게 직접 전달되는 최종 판독문이 아님을 인지
- 의사가 검토하고 수정할 "초안(draft)"임
- 법적 책임은 최종 판독자에게 있음
"""

def build_enhanced_user_prompt(meta: Dict[str, Any], vision: Dict[str, Any], prior_report: str | None) -> str:
    """향상된 사용자 프롬프트 생성"""

    # Vision 결과 구조화
    vision_summary = []

    if "modality_classification" in vision:
        top_mod = vision["modality_classification"][0]
        vision_summary.append(f"Vision-detected modality: {top_mod['label']} (conf: {top_mod['confidence']:.2f})")

    if "anatomical_region" in vision:
        top_anat = vision["anatomical_region"][0]
        vision_summary.append(f"Vision-detected anatomy: {top_anat['label']} (conf: {top_anat['confidence']:.2f})")

    if "image_quality" in vision:
        quality = vision["image_quality"][0]
        vision_summary.append(f"Quality assessment: {quality['label']} (conf: {quality['confidence']:.2f})")

    if "visual_findings_hint" in vision:
        findings = vision["visual_findings_hint"][:2]  # 상위 2개만
        finding_strs = [f"{f['label']} ({f['confidence']:.2f})" for f in findings]
        vision_summary.append(f"Visual hints (reference only): {', '.join(finding_strs)}")

    if "metadata_consistency" in vision and vision["metadata_consistency"]:
        vision_summary.append("Consistency notes: " + "; ".join(vision["metadata_consistency"]))

    # 메타데이터 핵심 정보만 추출
    key_meta = {
        "Modality": meta.get("Modality", "Unknown"),
        "StudyDescription": meta.get("StudyDescription", ""),
        "SeriesDescription": meta.get("SeriesDescription", ""),
        "BodyPartExamined": meta.get("BodyPartExamined", ""),
        "SliceThickness": meta.get("SliceThickness", ""),
        "ConvolutionKernel": meta.get("ConvolutionKernel", ""),
    }

    # 프롬프트 구성
    prompt_parts = [
        "# 판독 보조 요청",
        "",
        "## DICOM Metadata",
        json.dumps(key_meta, indent=2, ensure_ascii=False),
        "",
        "## Vision Analysis Results (참고용)",
        "\n".join(vision_summary),
        "",
    ]

    if prior_report and prior_report.strip():
        prompt_parts.extend([
            "## Prior Report",
            prior_report.strip(),
            "",
        ])
    else:
        prompt_parts.extend([
            "## Prior Report",
            "No prior study available for comparison.",
            "",
        ])

    prompt_parts.extend([
        "## 요청사항",
        "위 정보를 바탕으로 표준 형식의 판독문 초안을 작성해주세요.",
        "- EXAMINATION SUMMARY부터 IMPRESSION까지 모든 섹션 포함",
        "- Modality와 Body Part에 맞는 Systematic Review 체크리스트 구성",
        "- Vision 분석은 참고만 하고, 과도하게 의존하지 말 것",
        "- 불확실한 부분은 명시적으로 표현",
        "- 의사가 즉시 검토/수정 가능하도록 실용적으로 작성",
        "- 본문 내용은 한국어로 작성 (섹션 제목은 영어 유지 가능)",
        "- Vision 힌트로 병변 가능성을 단정하거나 결론을 내리지 말 것",
        "- 메타데이터와 Vision 불일치 시 부위/모달리티 확정 표현 금지",
        "- 권고(추가검사/치료) 문구는 작성하지 말 것",
    ])

    return "\n".join(prompt_parts)

def call_solar_chat(messages: List[Dict[str, str]], temperature: float = 0.2) -> str:
    """Solar Pro API 호출"""
    api_key = os.getenv("UPSTAGE_API_KEY", "")
    base_url = os.getenv("UPSTAGE_BASE_URL", "https://api.upstage.ai/v1/solar")
    model = os.getenv("UPSTAGE_MODEL", "solar-pro")

    if not api_key:
        raise RuntimeError("UPSTAGE_API_KEY가 설정되지 않았습니다.")

    # Upstage API 엔드포인트
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 4000,
    }

    try:
        r = requests.post(url, headers=headers, json=payload, timeout=120)
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["message"]["content"]

    except requests.exceptions.Timeout:
        raise RuntimeError("Solar API 요청 시간 초과 (120초)")
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Solar API 요청 실패: {str(e)}")
    except (KeyError, IndexError) as e:
        raise RuntimeError(f"Solar API 응답 파싱 실패: {str(e)}")

def generate_report_draft(
    meta: Dict[str, Any],
    vision: Dict[str, Any],
    prior_report: str | None = None,
    temperature: float = 0.2,
) -> str:
    """
    Solar Pro3를 사용한 판독문 초안 생성

    Args:
        meta: DICOM 메타데이터
        vision: Vision 분석 결과
        prior_report: 이전 판독문 (선택)
        temperature: 생성 온도 (0.0~1.0, 낮을수록 일관적)

    Returns:
        생성된 판독문 초안
    """
    messages = [
        {"role": "system", "content": ENHANCED_SYSTEM_PROMPT},
        {"role": "user", "content": build_enhanced_user_prompt(meta, vision, prior_report)},
    ]

    try:
        draft = call_solar_chat(messages, temperature=temperature)
        return draft

    except Exception as e:
        # 에러 발생 시 기본 템플릿 반환
        return f"""[판독문 생성 중 오류 발생]
오류 내용: {str(e)}

아래 정보를 참고하여 수동으로 작성해주세요:

=== DICOM METADATA ===
{json.dumps(meta, indent=2, ensure_ascii=False)}

=== VISION ANALYSIS ===
{json.dumps(vision, indent=2, ensure_ascii=False)}

=== PRIOR REPORT ===
{prior_report if prior_report else "없음"}
"""

def validate_report_format(report: str) -> Dict[str, Any]:
    """
    생성된 판독문의 형식 검증 (선택적 사용)

    Returns:
        검증 결과 및 누락된 섹션 정보
    """
    required_sections = [
        "EXAMINATION SUMMARY",
        "TECHNICAL QUALITY",
        "SYSTEMATIC REVIEW",
        "IMPRESSION"
    ]

    found_sections = []
    missing_sections = []

    report_upper = report.upper()

    for section in required_sections:
        if section in report_upper:
            found_sections.append(section)
        else:
            missing_sections.append(section)

    return {
        "is_valid": len(missing_sections) == 0,
        "found_sections": found_sections,
        "missing_sections": missing_sections,
        "completeness_score": len(found_sections) / len(required_sections)
    }
