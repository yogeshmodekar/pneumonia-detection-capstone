
# ============================================================
# PNEUMONIA DETECTION - IMAGE PREPROCESSING UTILITIES
# Great Learning Capstone Project
# ============================================================

import numpy as np
import cv2
import pydicom

# ------------------------------------------------------------
# 1. Image Processing Configuration
# ------------------------------------------------------------

IMG_SIZE = 224


# ------------------------------------------------------------
# 2. Convert DICOM Image to 8-bit Grayscale
# ------------------------------------------------------------

def dicom_to_uint8(uploaded_file):
    """
    Read a DICOM image, apply modality rescaling,
    percentile normalization and MONOCHROME1 inversion.

    Returns:
        8-bit grayscale image (0-255).
    """

    ds = pydicom.dcmread(uploaded_file)

    image = ds.pixel_array.astype(np.float32)

    # Apply modality rescaling
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))

    image = image * slope + intercept

    # Calculate 1st and 99th percentiles
    lo, hi = np.percentile(image, [1, 99])

    if hi <= lo:
        lo = float(np.min(image))
        hi = float(np.max(image))

    # Handle constant intensity images
    if hi <= lo:
        return np.zeros(image.shape, dtype=np.uint8)

    # Normalize pixel intensity
    image = np.clip(
        (image - lo) / (hi - lo),
        0,
        1
    )

    image = (image * 255).astype(np.uint8)

    # Invert MONOCHROME1 images
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        image = 255 - image

    return image


# ------------------------------------------------------------
# 3. Resize and Normalize Grayscale Image
# ------------------------------------------------------------

def load_resized_gray(uploaded_file, size=IMG_SIZE):
    """
    Resize DICOM image to 224 x 224,
    convert to float32 and normalize to 0-1.
    """

    gray = dicom_to_uint8(uploaded_file)

    resized = cv2.resize(
        gray,
        (size, size),
        interpolation=cv2.INTER_AREA
    )

    return resized.astype(np.float32) / 255.0


# ------------------------------------------------------------
# 4. Convert Grayscale to RGB
# ------------------------------------------------------------

def prepare_vgg16_input(uploaded_file):
    """
    Prepare DICOM image for VGG16 transfer learning.

    Expected output:
        (1, 224, 224, 3)
    """

    gray = load_resized_gray(uploaded_file)

    # Add grayscale channel
    gray = np.expand_dims(gray, axis=-1)

    # Repeat grayscale values across three channels
    rgb = np.repeat(gray, 3, axis=-1)

    # Add batch dimension
    batch = np.expand_dims(rgb, axis=0)

    return batch, (gray.squeeze() * 255).astype(np.uint8)
