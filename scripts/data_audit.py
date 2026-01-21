"""
Data Audit Script for Cacao Disease Dataset
Checks for:
- Invalid/corrupted image files
- Duplicate images (by hash)
- Image dimensions and file sizes
- Missing or misclassified files
- Non-image files (shortcuts, etc.)
"""

import os
import hashlib
from pathlib import Path
from PIL import Image
import json
from collections import defaultdict

# Configuration
DATASET_PATH = r"C:\Users\HYUDADDY\Desktop\Data_set"
OUTPUT_REPORT = r"C:\Users\HYUDADDY\Desktop\Cacao_Disease_detection\data_audit_report.json"
VALID_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'}
MIN_RESOLUTION = 100  # Minimum width/height in pixels

def get_file_hash(filepath, chunk_size=8192):
    """Compute SHA256 hash of a file."""
    sha256_hash = hashlib.sha256()
    try:
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(chunk_size), b""):
                sha256_hash.update(chunk)
        return sha256_hash.hexdigest()
    except Exception as e:
        return None

def audit_dataset():
    """Audit the entire dataset and generate a report."""
    report = {
        "total_files": 0,
        "valid_images": 0,
        "invalid_files": [],
        "corrupted_images": [],
        "small_images": [],
        "duplicates": [],
        "class_stats": {},
        "file_hashes": {}
    }
    
    hash_to_files = defaultdict(list)
    
    # Iterate through each class folder
    for class_name in os.listdir(DATASET_PATH):
        class_path = os.path.join(DATASET_PATH, class_name)
        
        if not os.path.isdir(class_path):
            continue
        
        report["class_stats"][class_name] = {
            "total": 0,
            "valid": 0,
            "invalid": 0,
            "corrupted": 0,
            "small": 0
        }
        
        print(f"\n📁 Scanning class: {class_name}")
        
        for filename in os.listdir(class_path):
            filepath = os.path.join(class_path, filename)
            report["total_files"] += 1
            report["class_stats"][class_name]["total"] += 1
            
            # Check if it's a file
            if not os.path.isfile(filepath):
                continue
            
            # Check file extension
            file_ext = Path(filename).suffix.lower()
            
            if file_ext not in VALID_EXTENSIONS:
                report["invalid_files"].append({
                    "class": class_name,
                    "filename": filename,
                    "reason": f"Invalid extension: {file_ext}"
                })
                report["class_stats"][class_name]["invalid"] += 1
                print(f"  ❌ {filename} - Invalid extension")
                continue
            
            # Try to open and validate image
            try:
                img = Image.open(filepath)
                width, height = img.size
                file_size = os.path.getsize(filepath)
                
                # Check minimum resolution
                if width < MIN_RESOLUTION or height < MIN_RESOLUTION:
                    report["small_images"].append({
                        "class": class_name,
                        "filename": filename,
                        "dimensions": f"{width}x{height}",
                        "size_kb": round(file_size / 1024, 2)
                    })
                    report["class_stats"][class_name]["small"] += 1
                    print(f"  ⚠️  {filename} - Small image ({width}x{height})")
                    continue
                
                # Compute hash for duplicate detection
                file_hash = get_file_hash(filepath)
                if file_hash:
                    hash_to_files[file_hash].append({
                        "class": class_name,
                        "filename": filename,
                        "dimensions": f"{width}x{height}",
                        "size_kb": round(file_size / 1024, 2)
                    })
                
                report["valid_images"] += 1
                report["class_stats"][class_name]["valid"] += 1
                print(f"  ✅ {filename} - {width}x{height} ({round(file_size/1024, 1)}KB)")
                
            except Exception as e:
                report["corrupted_images"].append({
                    "class": class_name,
                    "filename": filename,
                    "error": str(e)
                })
                report["class_stats"][class_name]["corrupted"] += 1
                print(f"  ❌ {filename} - Corrupted: {str(e)}")
    
    # Find duplicates
    for file_hash, files in hash_to_files.items():
        if len(files) > 1:
            report["duplicates"].append({
                "hash": file_hash,
                "count": len(files),
                "files": files
            })
    
    report["file_hashes"] = {k: v for k, v in hash_to_files.items() if len(v) > 1}
    
    return report

def print_summary(report):
    """Print a summary of the audit report."""
    print("\n" + "="*70)
    print("📊 DATA AUDIT SUMMARY")
    print("="*70)
    
    print(f"\n📈 Overall Statistics:")
    print(f"  Total files scanned: {report['total_files']}")
    print(f"  Valid images: {report['valid_images']}")
    print(f"  Invalid files: {len(report['invalid_files'])}")
    print(f"  Corrupted images: {len(report['corrupted_images'])}")
    print(f"  Small images (<{MIN_RESOLUTION}px): {len(report['small_images'])}")
    print(f"  Duplicate sets found: {len(report['duplicates'])}")
    
    print(f"\n📂 Per-Class Statistics:")
    for class_name, stats in report["class_stats"].items():
        print(f"\n  {class_name}:")
        print(f"    Total: {stats['total']}")
        print(f"    Valid: {stats['valid']}")
        print(f"    Invalid: {stats['invalid']}")
        print(f"    Corrupted: {stats['corrupted']}")
        print(f"    Small: {stats['small']}")
    
    if report["invalid_files"]:
        print(f"\n⚠️  Invalid Files ({len(report['invalid_files'])}):")
        for item in report["invalid_files"][:5]:
            print(f"    {item['class']}/{item['filename']} - {item['reason']}")
        if len(report["invalid_files"]) > 5:
            print(f"    ... and {len(report['invalid_files']) - 5} more")
    
    if report["corrupted_images"]:
        print(f"\n❌ Corrupted Images ({len(report['corrupted_images'])}):")
        for item in report["corrupted_images"][:5]:
            print(f"    {item['class']}/{item['filename']} - {item['error']}")
        if len(report["corrupted_images"]) > 5:
            print(f"    ... and {len(report['corrupted_images']) - 5} more")
    
    if report["small_images"]:
        print(f"\n🔍 Small Images (<{MIN_RESOLUTION}px) ({len(report['small_images'])}):")
        for item in report["small_images"][:5]:
            print(f"    {item['class']}/{item['filename']} - {item['dimensions']}")
        if len(report["small_images"]) > 5:
            print(f"    ... and {len(report['small_images']) - 5} more")
    
    if report["duplicates"]:
        print(f"\n🔄 Duplicate Images ({len(report['duplicates'])} sets):")
        for dup in report["duplicates"][:3]:
            print(f"    Hash {dup['hash'][:8]}... ({dup['count']} copies):")
            for file_info in dup['files'][:2]:
                print(f"      - {file_info['class']}/{file_info['filename']}")
            if len(dup['files']) > 2:
                print(f"      ... and {len(dup['files']) - 2} more")
    
    print("\n" + "="*70)

if __name__ == "__main__":
    print("🔍 Starting data audit...")
    report = audit_dataset()
    
    # Save report to JSON
    with open(OUTPUT_REPORT, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\n✅ Report saved to: {OUTPUT_REPORT}")
    
    # Print summary
    print_summary(report)
