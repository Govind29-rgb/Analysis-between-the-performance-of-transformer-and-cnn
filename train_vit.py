import os
import torch
from datasets import load_dataset
from transformers import ViTForImageClassification, ViTImageProcessor, TrainingArguments, Trainer

# 1. Setup Data Paths
data_dir = "data_split"
if not os.path.exists(data_dir):
    raise FileNotFoundError(f"Folder '{data_dir}' not found. Did you run split_data.py?")

# 2. Load Dataset
dataset = load_dataset("imagefolder", data_dir=data_dir)
model_name = "google/vit-base-patch16-224"
processor = ViTImageProcessor.from_pretrained(model_name)

# 3. On-the-fly Transformation Function
def transform_fn(examples):
    # This converts PIL images to tensors dynamically
    inputs = processor(images=examples['image'], return_tensors='pt')
    inputs['labels'] = examples['label']
    return inputs

# Set the transform dynamically (this replaces old columns like 'image' during training)
dataset.set_transform(transform_fn)

# 4. Load Model
labels = dataset['train'].features['label'].names
model = ViTForImageClassification.from_pretrained(
    model_name, 
    num_labels=len(labels), 
    ignore_mismatched_sizes=True
)

# 5. Define Training Arguments
training_args = TrainingArguments(
    output_dir="./vit-grocery-results",
    per_device_train_batch_size=4,   # Keeps memory usage low for your CPU
    num_train_epochs=2,              
    save_strategy="epoch",
    eval_strategy="epoch",
    logging_steps=5,
    remove_unused_columns=False,     # CRITICAL: Keeps our dynamic tensors intact
    dataloader_pin_memory=False,     # Prevents Windows device conflicts on CPU
)

# 6. Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset['train'],
    eval_dataset=dataset['validation'], 
)

# 7. Start Training
if __name__ == "__main__":
    print("Starting training... (This will take a long time on CPU)")
    trainer.train()
    model.save_pretrained("./final_grocery_model")
    print("Training complete! Model saved to './final_grocery_model'")