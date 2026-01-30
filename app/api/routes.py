from __future__ import annotations
import logging
import time
from typing import Optional

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.services.dicom_service import extract_from_file
from app.services.vision_service import judge_images
from app.services.report_service import generate_report_draft, validate_report_format

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

router = APIRouter()

class AnalysisResponse(BaseModel):
    """분석 결과 응답 모델"""
    meta: dict
    vision: dict
    draft: str
    preview_png_base64: str
    disclaimer: str
    processing_time_ms: Optional[float] = None
    quality_check: Optional[dict] = None

@router.post("/analyze/dicom")
async def analyze_dicom(
    dicom_file: UploadFile = File(...),
    prior_report: str = Form(None),
    validate_format: bool = Form(False),
):
    """
    DICOM 파일 분석 및 판독문 초안 생성

    Args:
        dicom_file: DICOM 파일 (필수)
        prior_report: 이전 판독문 (선택)
        validate_format: 판독문 형식 검증 여부 (선택, default=False)

    Returns:
        분석 결과 (메타데이터, 비전 분석, 판독문 초안 등)
    """
    start_time = time.time()

    logger.info(f"=== 분석 요청 시작 ===")
    logger.info(f"파일명: {dicom_file.filename}")
    logger.info(f"Prior 있음: {bool(prior_report and prior_report.strip())}")

    # 파일 확장자 체크 (경고만)
    if dicom_file.filename and not dicom_file.filename.lower().endswith('.dcm'):
        logger.warning(f"비표준 확장자 감지: {dicom_file.filename}")

    try:
        # Step 1: DICOM 파일 읽기 및 전처리
        logger.info("Step 1: DICOM 파일 읽기...")
        dbytes = await dicom_file.read()

        if len(dbytes) == 0:
            raise HTTPException(status_code=400, detail="빈 파일이 업로드되었습니다.")

        logger.info(f"파일 크기: {len(dbytes) / 1024:.2f} KB")

        rgb_imgs, meta, preview_b64 = extract_from_file(dbytes)

        logger.info(f"DICOM 추출 완료:")
        logger.info(f"  - Modality: {meta.get('Modality', 'Unknown')}")
        logger.info(f"  - Body Part: {meta.get('BodyPartExamined', 'Unknown')}")
        logger.info(f"  - Series: {meta.get('SeriesDescription', 'N/A')}")
        logger.info(f"  - 이미지 수: {len(rgb_imgs)}")

        # Step 2: Vision 분석 (메타데이터 전달)
        logger.info("Step 2: Vision 분석 시작...")
        vision_start = time.time()

        vision = judge_images(rgb_imgs, meta)  # meta 전달!

        vision_time = (time.time() - vision_start) * 1000
        logger.info(f"Vision 분석 완료 ({vision_time:.0f}ms)")

        if "modality_classification" in vision:
            top_pred = vision["modality_classification"][0]
            logger.info(f"  - Predicted: {top_pred['label']} (conf: {top_pred['confidence']:.3f})")

        if "metadata_consistency" in vision:
            logger.info(f"  - Consistency: {vision['metadata_consistency']}")

        # Step 3: 판독문 초안 생성
        logger.info("Step 3: 판독문 생성 시작...")
        report_start = time.time()

        draft = generate_report_draft(
            meta=meta,
            vision=vision,
            prior_report=prior_report,
            temperature=0.2
        )

        report_time = (time.time() - report_start) * 1000
        logger.info(f"판독문 생성 완료 ({report_time:.0f}ms, {len(draft)} chars)")

        # Step 4: 판독문 형식 검증 (선택)
        quality_check = None
        if validate_format:
            quality_check = validate_report_format(draft)
            logger.info(f"판독문 검증: {quality_check}")

        total_time = (time.time() - start_time) * 1000
        logger.info(f"=== 분석 완료 (총 {total_time:.0f}ms) ===")

        return AnalysisResponse(
            meta=meta,
            vision=vision,
            draft=draft,
            preview_png_base64=preview_b64,
            disclaimer=(
                "⚠️ 중요 고지사항\n\n"
                "본 결과는 의료진의 판독을 보조하기 위한 참고용 초안입니다.\n"
                "- AI가 생성한 내용은 오류를 포함할 수 있습니다\n"
                "- 최종 판단 및 확정은 반드시 전문 의료진의 책임 하에 이루어져야 합니다\n"
                "- 본 시스템은 진단 장비가 아니며 임상적 판단을 대체할 수 없습니다\n"
                "- 반드시 원본 DICOM 영상을 직접 확인하시기 바랍니다"
            ),
            processing_time_ms=round(total_time, 2),
            quality_check=quality_check
        )

    except HTTPException:
        raise

    except ValueError as e:
        logger.error(f"데이터 검증 오류: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail=f"데이터 오류: {str(e)}")

    except RuntimeError as e:
        logger.error(f"런타임 오류: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"서버 설정 오류: {str(e)}")

    except Exception as e:
        logger.exception("예상치 못한 오류 발생")
        raise HTTPException(
            status_code=500,
            detail=f"분석 중 오류가 발생했습니다: {str(e)}"
        )

@router.get("/health")
async def health_check():
    """서비스 헬스 체크"""
    import os

    upstage_configured = bool(os.getenv("UPSTAGE_API_KEY"))

    health_status = {
        "status": "healthy",
        "services": {
            "dicom_processing": "ok",
            "vision_model": "biomedclip (ViT-B-16)",
            "report_model": "solar-pro" if upstage_configured else "not_configured",
        },
        "warnings": []
    }

    if not upstage_configured:
        health_status["warnings"].append("UPSTAGE_API_KEY not configured - report generation will fail")

    return health_status

@router.post("/analyze/batch")
async def analyze_batch(
    dicom_files: list[UploadFile] = File(...),
    prior_report: str = Form(None),
):
    """
    여러 DICOM 파일 배치 분석

    각 파일을 독립적으로 처리하여 결과 반환
    실패한 파일은 에러 메시지와 함께 반환
    """
    logger.info(f"배치 분석 요청: {len(dicom_files)} 파일")

    results = []

    for idx, dicom_file in enumerate(dicom_files):
        logger.info(f"배치 {idx+1}/{len(dicom_files)}: {dicom_file.filename}")

        try:
            result = await analyze_dicom(dicom_file, prior_report, validate_format=False)
            results.append({
                "filename": dicom_file.filename,
                "status": "success",
                "result": result.dict()
            })
        except HTTPException as e:
            logger.error(f"배치 {idx+1} 실패: {e.detail}")
            results.append({
                "filename": dicom_file.filename,
                "status": "error",
                "error": e.detail
            })
        except Exception as e:
            logger.exception(f"배치 {idx+1} 예외 발생")
            results.append({
                "filename": dicom_file.filename,
                "status": "error",
                "error": str(e)
            })

    success_count = sum(1 for r in results if r["status"] == "success")
    logger.info(f"배치 분석 완료: {success_count}/{len(dicom_files)} 성공")

    return {
        "total": len(dicom_files),
        "success": success_count,
        "failed": len(dicom_files) - success_count,
        "batch_results": results
    }

@router.get("/stats")
async def get_stats():
    """
    시스템 통계 (향후 확장 가능)

    현재는 기본 정보만 반환
    """
    import torch

    return {
        "system": {
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "models": {
            "vision": "BiomedCLIP (ViT-B-16)",
            "report": "Solar Pro3",
        }
    }
