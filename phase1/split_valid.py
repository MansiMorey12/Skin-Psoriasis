import os
import shutil
import random

# Updated paths
train_dir = r"dataset\train"
valid_dir = r"dataset\valid"

def create_valid_set(src_root, dest_root, split_ratio=0.2):
    for class_name in os.listdir(src_root):
        src_folder = os.path.join(src_root, class_name)
        dest_folder = os.path.join(dest_root, class_name)

        os.makedirs(dest_folder, exist_ok=True)

        images = os.listdir(src_folder)
        num_valid = int(len(images) * split_ratio)
        valid_images = random.sample(images, num_valid)

        for img in valid_images:
            shutil.move(os.path.join(src_folder, img), os.path.join(dest_folder, img))

create_valid_set(train_dir, valid_dir)
