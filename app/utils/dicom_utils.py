from __future__ import annotations
import io, zipfile, os, tempfile
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import pydicom
from pydicom.dataset import FileDataset
import cv2

def _to_hu(ds: FileDataset, pixel: np.ndarray) -> np.ndarray:
    """픽셀값을 Hounsfield Unit으로 변환 (CT의 경우)"""
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    return pixel.astype(np.float32) * slope + intercept

def window_image(hu: np.ndarray, wc: float, ww: float) -> np.ndarray:
    """
    Window/Level 적용하여 uint8로 변환

    Args:
        hu: HU 값 배열
        wc: Window Center
        ww: Window Width
    """
    low = wc - ww / 2.0
    high = wc + ww / 2.0
    x = np.clip(hu, low, high)
    x = (x - low) / (high - low + 1e-9)
    x = (x * 255.0).astype(np.uint8)
    return x

def get_optimal_window(modality: str, body_part: str, series_desc: str = "") -> Tuple[float, float]:
    """
    Modality와 부위에 따른 최적 윈도우 설정 반환

    Returns:
        (window_center, window_width)
    """
    modality = modality.upper()
    body_part = body_part.lower()
    series_desc = series_desc.lower()

    if modality == "CT":
        # Brain
        if "brain" in body_part or "head" in body_part:
            if "bone" in series_desc:
                return 700, 3000  # Bone window
            else:
                return 40, 80  # Brain tissue

        # Chest
        elif "chest" in body_part or "thorax" in body_part or "lung" in body_part:
            if "bone" in series_desc:
                return 400, 1500  # Bone window
            elif "mediastin" in series_desc:
                return 50, 350  # Mediastinum
            else:
                return -600, 1500  # Lung window (default)

        # Abdomen/Pelvis
        elif "abdomen" in body_part or "pelvis" in body_part or "liver" in body_part:
            if "bone" in series_desc:
                return 400, 1500  # Bone window
            else:
                return 40, 400  # Soft tissue

        # Spine
        elif "spine" in body_part or "cervical" in body_part or "lumbar" in body_part:
            if "bone" in series_desc:
                return 400, 1800  # Bone window
            else:
                return 50, 250  # Soft tissue

        # Default CT
        else:
            return 40, 400  # Soft tissue default

    # MRI는 normalize만 수행 (window 없음)
    return 0, 0

def dicom_to_uint8(ds: FileDataset) -> np.ndarray:
    """
    DICOM을 uint8 그레이스케일 이미지로 변환

    개선사항:
    - Modality별 최적 윈도우 자동 선택
    - 멀티프레임 처리 개선
    - MRI 정규화 개선
    """
    pixel = ds.pixel_array

    # 멀티프레임 처리 (중간 프레임 선택)
    if pixel.ndim == 3:
        pixel = pixel[pixel.shape[0] // 2]
    elif pixel.ndim == 4:  # 일부 특수한 경우
        pixel = pixel[pixel.shape[0] // 2, 0]

    modality = str(getattr(ds, "Modality", "")).upper()
    body_part = str(getattr(ds, "BodyPartExamined", ""))
    series_desc = str(getattr(ds, "SeriesDescription", ""))

    # CT 처리
    if modality == "CT":
        hu = _to_hu(ds, pixel)

        # DICOM 태그에 window 정보가 있으면 우선 사용
        dicom_wc = getattr(ds, "WindowCenter", None)
        dicom_ww = getattr(ds, "WindowWidth", None)

        if dicom_wc is not None and dicom_ww is not None:
            # WindowCenter/Width가 리스트인 경우 첫 번째 값 사용
            if isinstance(dicom_wc, (list, pydicom.multival.MultiValue)):
                wc = float(dicom_wc[0])
            else:
                wc = float(dicom_wc)

            if isinstance(dicom_ww, (list, pydicom.multival.MultiValue)):
                ww = float(dicom_ww[0])
            else:
                ww = float(dicom_ww)
        else:
            # 메타데이터 기반 최적 윈도우 선택
            wc, ww = get_optimal_window(modality, body_part, series_desc)

        img = window_image(hu, wc, ww)

    # MRI 처리
    elif modality == "MR":
        # MRI는 절대값이 의미 없으므로 percentile 기반 정규화
        p2, p98 = np.percentile(pixel, [2, 98])
        pixel_normalized = np.clip(pixel, p2, p98)
        pixel_normalized = (pixel_normalized - p2) / (p98 - p2 + 1e-9)
        img = (pixel_normalized * 255.0).astype(np.uint8)

    # X-ray, CR, DX 등
    elif modality in ["CR", "DX", "XA"]:
        # Photometric Interpretation 확인
        photo_interp = str(getattr(ds, "PhotometricInterpretation", ""))

        # 일반적인 정규화
        pixel_float = pixel.astype(np.float32)
        p_min, p_max = np.percentile(pixel_float, [1, 99])
        pixel_normalized = np.clip(pixel_float, p_min, p_max)
        pixel_normalized = (pixel_normalized - p_min) / (p_max - p_min + 1e-9)

        # MONOCHROME1인 경우 반전
        if "MONOCHROME1" in photo_interp:
            pixel_normalized = 1.0 - pixel_normalized

        img = (pixel_normalized * 255.0).astype(np.uint8)

    # 기타 Modality (US, NM, PT 등)
    else:
        # 단순 min-max 정규화
        pixel_float = pixel.astype(np.float32)
        p_min = np.min(pixel_float)
        p_max = np.max(pixel_float)

        if p_max > p_min:
            pixel_normalized = (pixel_float - p_min) / (p_max - p_min)
        else:
            pixel_normalized = np.zeros_like(pixel_float)

        img = (pixel_normalized * 255.0).astype(np.uint8)

    return img

def extract_meta(ds: FileDataset) -> Dict[str, Any]:
    """
    DICOM에서 핵심 메타데이터 추출

    개선사항:
    - 더 많은 태그 추출
    - 에러 핸들링 강화
    """
    def safe_get(tag: str, default: Any = "") -> Any:
        """안전하게 DICOM 태그 추출"""
        try:
            value = getattr(ds, tag, default)
            if value is None:
                return default
            # MultiValue 처리
            if isinstance(value, (list, pydicom.multival.MultiValue)):
                return str(value[0]) if len(value) > 0 else default
            return str(value)
        except Exception:
            return default

    meta = {
        # 기본 정보
        "Modality": safe_get("Modality"),
        "StudyDescription": safe_get("StudyDescription"),
        "SeriesDescription": safe_get("SeriesDescription"),
        "BodyPartExamined": safe_get("BodyPartExamined"),

        # 환자 정보 (개인정보는 제외)
        "PatientAge": safe_get("PatientAge"),
        "PatientSex": safe_get("PatientSex"),

        # 장비 정보
        "Manufacturer": safe_get("Manufacturer"),
        "ManufacturerModelName": safe_get("ManufacturerModelName"),
        "StationName": safe_get("StationName"),

        # 프로토콜 정보
        "ProtocolName": safe_get("ProtocolName"),
        "ScanOptions": safe_get("ScanOptions"),

        # CT 관련
        "KVP": safe_get("KVP"),
        "XRayTubeCurrent": safe_get("XRayTubeCurrent"),
        "SliceThickness": safe_get("SliceThickness"),
        "ConvolutionKernel": safe_get("ConvolutionKernel"),
        "WindowCenter": safe_get("WindowCenter"),
        "WindowWidth": safe_get("WindowWidth"),

        # MRI 관련
        "MagneticFieldStrength": safe_get("MagneticFieldStrength"),
        "SequenceName": safe_get("SequenceName"),
        "EchoTime": safe_get("EchoTime"),
        "RepetitionTime": safe_get("RepetitionTime"),

        # 기타
        "ImageOrientationPatient": safe_get("ImageOrientationPatient"),
        "PhotometricInterpretation": safe_get("PhotometricInterpretation"),
        "PixelSpacing": safe_get("PixelSpacing"),
        "Rows": safe_get("Rows"),
        "Columns": safe_get("Columns"),
    }

    # 빈 값 제거
    meta = {k: v for k, v in meta.items() if v and v != ""}

    return meta

def load_dicom_bytes(data: bytes) -> FileDataset:
    """바이트 데이터에서 DICOM 로드"""
    fp = io.BytesIO(data)
    ds = pydicom.dcmread(fp, force=True)
    return ds

def load_dicom_series_from_zip(zip_bytes: bytes) -> Tuple[List[FileDataset], Dict[str, Any]]:
    """
    ZIP 파일에서 DICOM 시리즈 로드

    개선사항:
    - 더 나은 정렬 (InstanceNumber, ImagePositionPatient 고려)
    - 에러 핸들링 강화
    """
    with tempfile.TemporaryDirectory() as td:
        zpath = os.path.join(td, "series.zip")
        with open(zpath, "wb") as f:
            f.write(zip_bytes)

        with zipfile.ZipFile(zpath, "r") as z:
            z.extractall(td)

        dss: List[FileDataset] = []

        for root, _, files in os.walk(td):
            for fn in files:
                # .dcm 확장자 또는 확장자 없는 파일 시도
                if fn.lower().endswith(".dcm") or "." not in fn:
                    fpath = os.path.join(root, fn)
                    try:
                        ds = pydicom.dcmread(fpath, force=True)
                        # pixel_array가 있는지 확인
                        _ = ds.pixel_array
                        dss.append(ds)
                    except Exception:
                        continue

        if not dss:
            raise ValueError("ZIP에서 유효한 DICOM 파일을 찾을 수 없습니다.")

        # 정렬: InstanceNumber 우선, 없으면 ImagePositionPatient의 z좌표
        def sort_key(ds: FileDataset) -> float:
            inst = getattr(ds, "InstanceNumber", None)
            if inst is not None:
                return float(inst)

            # ImagePositionPatient로 정렬 시도
            pos = getattr(ds, "ImagePositionPatient", None)
            if pos is not None and len(pos) >= 3:
                return float(pos[2])  # Z 좌표

            return 0.0

        dss.sort(key=sort_key)

        # 중간 슬라이스의 메타데이터 반환
        meta = extract_meta(dss[len(dss) // 2])

        return dss, meta

def pick_representative_slices(dss: List[FileDataset], k: int = 3) -> List[np.ndarray]:
    """
    시리즈에서 대표 슬라이스 k장 선택

    Args:
        dss: DICOM 데이터셋 리스트
        k: 선택할 슬라이스 수

    Returns:
        uint8 이미지 리스트
    """
    n = len(dss)

    if n <= k:
        # 전부 사용
        imgs = [dicom_to_uint8(ds) for ds in dss]
    else:
        # 균등 간격으로 k장 선택
        indices = [int(n * (i + 1) / (k + 1)) for i in range(k)]
        imgs = [dicom_to_uint8(dss[i]) for i in indices]

    return imgs

def to_rgb(img_u8: np.ndarray) -> np.ndarray:
    """그레이스케일을 RGB 3채널로 변환"""
    if len(img_u8.shape) == 2:
        return cv2.cvtColor(img_u8, cv2.COLOR_GRAY2RGB)
    else:
        return img_u8
