from __future__ import annotations
from typing import Dict, Any, List, Tuple

import base64
import io
import numpy as np
from PIL import Image

from app.utils.dicom_utils import (
    load_dicom_bytes,
    dicom_to_uint8,
    to_rgb,
    extract_meta,
)

def _encode_png_base64(rgb_img: np.ndarray) -> str:
    img = Image.fromarray(rgb_img)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")

def extract_from_file(dicom_bytes: bytes) -> Tuple[List[np.ndarray], Dict[str, Any], str]:
    ds = load_dicom_bytes(dicom_bytes)
    meta = extract_meta(ds)
    img_u8 = dicom_to_uint8(ds)
    rgb_imgs = [to_rgb(img_u8)]
    preview_b64 = _encode_png_base64(rgb_imgs[0])
    return rgb_imgs, meta, preview_b64
