import os
import torch
from datasets import load_dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification, TrainingArguments, Trainer

print("🧱 Running the CNN Baseline (ResNet-50)...")

data_dir = "data_split"
model_name = "microsoft/resnet-50"  # A classic, powerful CNN architecture

# 1. Load Dataset
dataset = load_dataset("imagefolder", data_dir=data_dir)
processor = AutoImageProcessor.from_pretrained(model_name)

# 2. Dynamic Transformation
def transform_fn(examples):
    inputs = processor(images=examples['image'], return_tensors='pt')
    inputs['labels'] = examples['label']
    return inputs

dataset.set_transform(transform_fn)

# 3. Load CNN Model
labels = dataset['train'].features['label'].names
model = AutoModelForImageClassification.from_pretrained(
    model_name, 
    num_labels=len(labels), 
    ignore_mismatched_sizes=True
)

# 4. Same exact Training Arguments as your ViT
training_args = TrainingArguments(
    output_dir="./cnn-grocery-results",
    per_device_train_batch_size=4,   
    num_train_epochs=2,              
    save_strategy="epoch",
    eval_strategy="epoch",
    logging_steps=5,
    remove_unused_columns=False,     
    dataloader_pin_memory=False,     
)

# 5. Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset['train'],
    eval_dataset=dataset['validation'], 
)

# 6. Start Training
if __name__ == "__main__":
    trainer.train()
    model.save_pretrained("./final_cnn_model")
    print("✅ CNN Baseline training complete! Saved to './final_cnn_model'")