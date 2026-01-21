"""
Data Cleanup Script for Cacao Disease Dataset
Removes:
- Invalid files (non-image extensions)
- Duplicate images (keeps first, removes others)
"""

import os
import json
from pathlib import Path

# Configuration
DATASET_PATH = r"C:\Users\HYUDADDY\Desktop\Data_set"
AUDIT_REPORT = r"C:\Users\HYUDADDY\Desktop\Cacao_Disease_detection\data_audit_report.json"

def cleanup_dataset():
    """Remove invalid and duplicate files based on audit report."""
    
    # Load audit report
    with open(AUDIT_REPORT, 'r') as f:
        report = json.load(f)
    
    removed_count = 0
    
    print("🧹 Starting dataset cleanup...\n")
    
    # Remove invalid files
    print("❌ Removing invalid files:")
    for invalid_file in report["invalid_files"]:
        class_name = invalid_file["class"]
        filename = invalid_file["filename"]
        filepath = os.path.join(DATASET_PATH, class_name, filename)
        
        try:
            os.remove(filepath)
            print(f"  ✓ Removed: {class_name}/{filename}")
            removed_count += 1
        except Exception as e:
            print(f"  ✗ Failed to remove {class_name}/{filename}: {str(e)}")
    
    # Remove duplicate files (keep first, remove rest)
    print("\n🔄 Removing duplicate images (keeping first copy):")
    for dup_set in report["duplicates"]:
        files = dup_set["files"]
        # Keep first file, remove others
        for file_info in files[1:]:
            class_name = file_info["class"]
            filename = file_info["filename"]
            filepath = os.path.join(DATASET_PATH, class_name, filename)
            
            try:
                os.remove(filepath)
                print(f"  ✓ Removed: {class_name}/{filename}")
                removed_count += 1
            except Exception as e:
                print(f"  ✗ Failed to remove {class_name}/{filename}: {str(e)}")
    
    print(f"\n✅ Cleanup complete! Removed {removed_count} files.")
    
    # Generate summary
    print("\n📊 Dataset Summary After Cleanup:")
    print("=" * 50)
    
    total_valid = report["valid_images"] - removed_count
    
    for class_name, stats in report["class_stats"].items():
        class_path = os.path.join(DATASET_PATH, class_name)
        remaining = len([f for f in os.listdir(class_path) if os.path.isfile(os.path.join(class_path, f))])
        print(f"  {class_name}: {remaining} images")
    
    print("=" * 50)
    print(f"Total valid images: {total_valid}")

if __name__ == "__main__":
    cleanup_dataset()
