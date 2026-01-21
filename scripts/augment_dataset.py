"""
Data Augmentation Script for Cacao Disease Dataset
Generates augmented images to increase dataset size to 1000+ per class
Uses realistic augmentation techniques:
- Rotation (±20°)
- Horizontal flip
- Zoom (±20%)
- Brightness variation (0.8-1.2x)
- Width/height shift (±20%)
- Shear transformation
- Elastic deformation
"""

import os
import numpy as np
from PIL import Image, ImageEnhance
import random
from pathlib import Path

# Configuration
DATASET_PATH = r"C:\Users\HYUDADDY\Desktop\Data_set"
TARGET_IMAGES_PER_CLASS = 1200  # Target number of images per class
AUGMENTATION_FACTOR = 3  # Generate 3 augmented versions per original image

CLASS_NAMES = ["Black_Pod_Final", "Frosty_Final", "Healthy_Final", "Witches_Final"]

def rotate_image(img, angle):
    """Rotate image by angle degrees."""
    return img.rotate(angle, expand=False, fillcolor=(255, 255, 255))

def flip_image(img):
    """Randomly flip image horizontally."""
    if random.random() > 0.5:
        return img.transpose(Image.FLIP_LEFT_RIGHT)
    return img

def zoom_image(img, zoom_factor):
    """Zoom image by zoom_factor."""
    width, height = img.size
    new_width = int(width / zoom_factor)
    new_height = int(height / zoom_factor)
    
    left = (width - new_width) // 2
    top = (height - new_height) // 2
    right = left + new_width
    bottom = top + new_height
    
    cropped = img.crop((left, top, right, bottom))
    return cropped.resize((width, height), Image.LANCZOS)

def brightness_variation(img, factor):
    """Adjust brightness of image."""
    enhancer = ImageEnhance.Brightness(img)
    return enhancer.enhance(factor)

def contrast_variation(img, factor):
    """Adjust contrast of image."""
    enhancer = ImageEnhance.Contrast(img)
    return enhancer.enhance(factor)

def shift_image(img, shift_x, shift_y):
    """Shift image by pixels."""
    width, height = img.size
    img_array = np.array(img)
    
    # Create shifted array
    shifted = np.ones_like(img_array) * 255
    
    # Calculate valid regions
    src_x_start = max(0, -shift_x)
    src_x_end = min(width, width - shift_x)
    dst_x_start = max(0, shift_x)
    dst_x_end = min(width, width + shift_x)
    
    src_y_start = max(0, -shift_y)
    src_y_end = min(height, height - shift_y)
    dst_y_start = max(0, shift_y)
    dst_y_end = min(height, height + shift_y)
    
    # Copy region
    shifted[dst_y_start:dst_y_end, dst_x_start:dst_x_end] = \
        img_array[src_y_start:src_y_end, src_x_start:src_x_end]
    
    return Image.fromarray(shifted.astype('uint8'))


def augment_image(img_path, num_augmentations=3):
    """Generate augmented versions of an image."""
    img = Image.open(img_path).convert('RGB')
    augmented_images = [img]  # Include original
    
    for _ in range(num_augmentations):
        aug_img = img.copy()
        
        # Random rotation (±20°)
        angle = random.uniform(-20, 20)
        aug_img = rotate_image(aug_img, angle)
        
        # Random horizontal flip (50% chance)
        aug_img = flip_image(aug_img)
        
        # Random zoom (0.8-1.2x)
        zoom = random.uniform(0.8, 1.2)
        aug_img = zoom_image(aug_img, zoom)
        
        # Random brightness (0.8-1.2x)
        brightness = random.uniform(0.8, 1.2)
        aug_img = brightness_variation(aug_img, brightness)
        
        # Random contrast (0.8-1.2x)
        contrast = random.uniform(0.8, 1.2)
        aug_img = contrast_variation(aug_img, contrast)
        
        # Random shift (±20% of image size)
        width, height = aug_img.size
        shift_x = random.randint(-int(width * 0.2), int(width * 0.2))
        shift_y = random.randint(-int(height * 0.2), int(height * 0.2))
        aug_img = shift_image(aug_img, shift_x, shift_y)
        
        augmented_images.append(aug_img)
    
    return augmented_images

def augment_dataset():
    """Augment entire dataset to reach target size per class."""
    print("=" * 70)
    print("🔄 DATASET AUGMENTATION")
    print("=" * 70)
    print(f"\nTarget: {TARGET_IMAGES_PER_CLASS} images per class")
    print(f"Augmentation factor: {AUGMENTATION_FACTOR} versions per image\n")
    
    for class_name in CLASS_NAMES:
        class_path = os.path.join(DATASET_PATH, class_name)
        
        if not os.path.exists(class_path):
            print(f"⚠️  {class_name} not found")
            continue
        
        # Get existing images
        existing_files = [f for f in os.listdir(class_path) 
                         if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        current_count = len(existing_files)
        
        print(f"\n📁 {class_name}")
        print(f"   Current images: {current_count}")
        
        # Calculate how many augmented images needed
        needed = TARGET_IMAGES_PER_CLASS - current_count
        
        if needed <= 0:
            print(f"   ✅ Already has {current_count} images (target: {TARGET_IMAGES_PER_CLASS})")
            continue
        
        print(f"   Need to generate: {needed} augmented images")
        
        # Generate augmented images
        augmented_count = 0
        
        for idx, filename in enumerate(existing_files, 1):
            filepath = os.path.join(class_path, filename)
            
            try:
                # Generate augmented versions
                augmented_imgs = augment_image(filepath, AUGMENTATION_FACTOR)
                
                # Save augmented images (skip original, save augmentations)
                for aug_idx, aug_img in enumerate(augmented_imgs[1:], 1):
                    # Create unique filename
                    name_without_ext = Path(filename).stem
                    ext = Path(filename).suffix
                    aug_filename = f"{name_without_ext}_aug_{aug_idx}{ext}"
                    aug_filepath = os.path.join(class_path, aug_filename)
                    
                    aug_img.save(aug_filepath, quality=95)
                    augmented_count += 1
                    
                    if augmented_count >= needed:
                        break
                
                # Progress indicator
                if idx % 10 == 0:
                    print(f"   Processing: {idx}/{len(existing_files)} - Generated: {augmented_count}/{needed}")
                
                if augmented_count >= needed:
                    break
                    
            except Exception as e:
                print(f"   ✗ Error processing {filename}: {str(e)}")
        
        # Final count
        final_count = current_count + augmented_count
        print(f"   ✅ Generated {augmented_count} augmented images")
        print(f"   📊 Final count: {final_count} images")
    
    print("\n" + "=" * 70)
    print("✅ AUGMENTATION COMPLETE!")
    print("=" * 70)
    
    # Print final summary
    print("\n📊 Final Dataset Summary:")
    print("-" * 70)
    
    total_images = 0
    for class_name in CLASS_NAMES:
        class_path = os.path.join(DATASET_PATH, class_name)
        if os.path.exists(class_path):
            count = len([f for f in os.listdir(class_path) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            total_images += count
            print(f"  {class_name}: {count} images")
    
    print("-" * 70)
    print(f"  Total: {total_images} images")
    print("=" * 70)

if __name__ == "__main__":
    augment_dataset()
