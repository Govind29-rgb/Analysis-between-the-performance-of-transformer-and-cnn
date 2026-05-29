import os
import torch
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor

# 1. Paths
MODEL_PATH = "./final_grocery_model"
# Adjust this path based on where your test image is sitting!
IMAGE_PATH = "raw_data/test_image.jpg" 
DATA_DIR = "data_split/train"

# 2. Automatically recreate the alphabetical label map
if os.path.exists(DATA_DIR):
    labels = sorted(os.listdir(DATA_DIR))
else:
    # Fallback to raw_data if data_split isn't found
    labels = sorted([f for f in os.listdir("raw_data") if os.path.isdir(os.path.join("raw_data", f))])

print("🔄 Loading your custom Vision Transformer...")
processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
model = ViTForImageClassification.from_pretrained(MODEL_PATH)

# 3. Open and preprocess the image
try:
    image = Image.open(IMAGE_PATH).convert("RGB")
except FileNotFoundError:
    print(f"❌ Error: Could not find '{IMAGE_PATH}'")
    exit()

inputs = processor(images=image, return_tensors="pt")

# 4. Prediction
print("🧠 Analyzing image features...")
with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits
    predicted_class_idx = logits.argmax(-1).item()

# 5. Output human-readable result
if predicted_class_idx < len(labels):
    readable_label = labels[predicted_class_idx]
    print(f"\n🎯 PREDICTION: This item is classified as: **{readable_label}**")
else:
    print(f"\n🎯 PREDICTION: Predicted Class ID: {predicted_class_idx} (Label mapping missing)")