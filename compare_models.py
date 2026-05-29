import os
import torch
import matplotlib.pyplot as plt
from datasets import load_dataset
from transformers import ViTForImageClassification, ViTImageProcessor
from transformers import AutoModelForImageClassification, AutoImageProcessor
from tqdm import tqdm

# 1. Load the validation dataset
print("📦 Loading validation dataset...")
val_dataset = load_dataset("imagefolder", data_dir="data_split", split="validation")

# 2. Evaluation helper function
def calculate_accuracy(model_path, processor_name, is_vit=True):
    print(f"\n🔄 Evaluating {os.path.basename(model_path)}...")
    
    # Load correct processor and model based on type
    if is_vit:
        processor = ViTImageProcessor.from_pretrained(processor_name)
        model = ViTForImageClassification.from_pretrained(model_path)
    else:
        processor = AutoImageProcessor.from_pretrained(processor_name)
        model = AutoModelForImageClassification.from_pretrained(model_path)
        
    model.eval()
    correct = 0
    total = 0
    
    # Run predictions over validation set
    with torch.no_grad():
        for item in tqdm(val_dataset, desc="Processing validation images"):
            image = item['image'].convert("RGB")
            true_label = item['label']
            
            # Preprocess and predict
            inputs = processor(images=image, return_tensors="pt")
            outputs = model(**inputs)
            predicted_label = outputs.logits.argmax(-1).item()
            
            if predicted_label == true_label:
                correct += 1
            total += 1
            
    accuracy = (correct / total) * 100
    return accuracy

if __name__ == "__main__":
    vit_path = "./final_grocery_model"
    cnn_path = "./final_cnn_model"
    
    # Check if both models have been trained
    if not os.path.exists(vit_path) or not os.path.exists(cnn_path):
        print("❌ Error: Missing model folders!")
        print("Make sure both './final_grocery_model' and './final_cnn_model' exist before running.")
        exit()
        
    # Calculate Accuracies
    vit_acc = calculate_accuracy(vit_path, "google/vit-base-patch16-224", is_vit=True)
    cnn_acc = calculate_accuracy(cnn_path, "microsoft/resnet-50", is_vit=False)
    
    print(f"\n📊 Final Results Summary:")
    print(f"🔹 Vision Transformer (ViT) Accuracy: {vit_acc:.2f}%")
    print(f"🔹 CNN (ResNet-50) Accuracy: {cnn_acc:.2f}%")
    
    # 3. Plotting the Comparison Graph
    models = ['Vision Transformer (ViT)', 'CNN (ResNet-50)']
    accuracies = [vit_acc, cnn_acc]
    colors = ['#4CAF50', '#FF5722']  # Elegant Green vs Deep Orange
    
    plt.figure(figsize=(8, 6))
    bars = plt.bar(models, accuracies, color=colors, width=0.4)
    
    # Add values on top of the bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 1.5, f"{yval:.2f}%", 
                 ha='center', va='bottom', fontweight='bold', fontsize=11)
        
    plt.title('Grocery Classification Accuracy: ViT vs CNN', fontsize=14, fontweight='bold', pad=20)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.ylim(0, 110)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    
    # Save the graph image automatically
    graph_filename = "vit_vs_cnn_accuracy.png"
    plt.savefig(graph_filename, dpi=300, bbox_inches='tight')
    print(f"\n🎉 Comparison graph successfully saved as '{graph_filename}'!")
    plt.show()