import os

# Updated paths
train_dir = r"C:\Users\adith\psoriasis_project\phase1\dataset\train"
valid_dir = r"C:\Users\adith\psoriasis_project\phase1\dataset\valid"
test_dir  = r"C:\Users\adith\psoriasis_project\phase1\dataset\test"

def count_images_in_folder(folder_path):
    if not os.path.exists(folder_path):
        return 0
    return sum(len(files) for _, _, files in os.walk(folder_path))

print(f"Train images: {count_images_in_folder(train_dir)}")
print(f"Valid images: {count_images_in_folder(valid_dir)}")
print(f"Test images: {count_images_in_folder(test_dir)}")
