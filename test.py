import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# --- Load the trained model ---
model = load_model('best_skinsense_model.h5')

# --- Define class names (must match training) ---
class_names = ['Acne and Rosacea Photos', 'Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions', 'Atopic Dermatitis Photos', 
               'Bullous Disease Photos', 'Cellulitis Impetigo and other Bacterial Infections', 'Eczema Photos', 
               'Exanthems and Drug Eruptions', 'Hair Loss Photos Alopecia and other Hair Diseases', 'Herpes HPV and other STDs Photos',
               'Light Diseases and Disorders of Pigmentation', 'Lupus and other Connective Tissue diseases', 
               'Melanoma Skin Cancer Nevi and Moles', 'Nail Fungus and other Nail Disease', 
               'Poison Ivy Photos and other Contact Dermatitis', 'Psoriasis pictures Lichen Planus and related diseases', 
               'Scabies Lyme Disease and other Infestations and Bites', 'Seborrheic Keratoses and other Benign Tumors', 
               'Systemic Disease', 'Tinea Ringworm Candidiasis and other Fungal Infections', 'Urticaria Hives', 
               'Vascular Tumors', 'Vasculitis Photos', 'Warts Molluscum and other Viral Infections']

# --- Load and preprocess an image ---
img_path = "C:/Users/dnitr/SkinC_AI/dataset/Bullous Disease Photos/benign-familial-chronic-pemphigus-28.jpg"
if not os.path.exists(img_path):
    raise FileNotFoundError(f"Image not found at path: {img_path}")
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
img_array = img_array / 255.0  # Rescale

# --- Make prediction ---
pred = model.predict(img_array)
pred_class = class_names[np.argmax(pred)]

print(f"The predicted class is: {pred_class}")
