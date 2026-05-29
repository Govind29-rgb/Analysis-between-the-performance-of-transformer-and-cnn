import splitfolders
import os

# Get the directory where this script is located
base_dir = os.path.dirname(os.path.abspath(__file__))

# Define input and output paths
input_folder = os.path.join(base_dir, "raw_data")
output_folder = os.path.join(base_dir, "data_split")

# Run the split
# 80% training, 20% validation
splitfolders.ratio(input_folder, output=output_folder, seed=42, ratio=(.8, .2))

print(f"Data split completed! Check the 'data_split' folder.")