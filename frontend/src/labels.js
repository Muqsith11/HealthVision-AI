// Readable names for the class codes the models return.
const LABELS = {
  // Brain MRI
  glioma: "Glioma",
  meningioma: "Meningioma",
  notumor: "No tumor",
  pituitary: "Pituitary tumor",
  // Chest X-ray
  NORMAL: "Normal",
  PNEUMONIA: "Pneumonia",
  // Skin lesions (HAM10000 categories)
  akiec: "Actinic keratosis / intraepithelial carcinoma",
  bcc: "Basal cell carcinoma",
  bkl: "Benign keratosis",
  df: "Dermatofibroma",
  mel: "Melanoma",
  nv: "Melanocytic nevus (mole)",
  vasc: "Vascular lesion",
  // Breast ultrasound
  benign: "Benign lesion",
  malignant: "Malignant lesion",
  normal: "Normal breast tissue",
};

export const pretty = (code) => LABELS[code] || code;