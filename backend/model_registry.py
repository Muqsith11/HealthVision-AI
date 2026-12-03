from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DISCLAIMER = (
    "Research prototype for decision support only. This is not a medical "
    "diagnosis and must not replace review by a qualified clinician."
)

MODULES = {
    "brain_mri": {
        "title": "Brain MRI tumor classification",
        "image_type": "Brain MRI slice",
        "checkpoint": ROOT / "ml" / "brain_mri" / "weights" / "best.pt",
        "resize": "square",
        "enabled": True,
    },
    "pneumonia": {
        "title": "Pneumonia detection",
        "image_type": "Chest X-ray",
        "checkpoint": ROOT / "ml" / "pneumonia" / "weights" / "best.pt",
        "resize": "square",
        "enabled": True,
    },
    "skin": {
        "title": "Skin lesion classification",
        "image_type": "Dermatoscope image of a pigmented skin lesion",
        "checkpoint": ROOT / "ml" / "skin" / "weights" / "best.pt",
        "resize": "center_crop",
        "enabled": True,
    },
    "ultrasound": {
        "title": "Breast ultrasound classification",
        "image_type": "Breast ultrasound image",
        "checkpoint": ROOT / "ml" / "ultrasound" / "weights" / "best.pt",
        "resize": "square",
        "enabled": True,
    },
}