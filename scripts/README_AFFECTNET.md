# AffectNet Integration Scripts

## Quick Start

```bash
# 1. Kiểm tra cấu trúc
python scripts/check_affectnet_structure.py

# 2. Chạy integration
python scripts/quick_add_affectnet.py
# → Chọn option 4 hoặc 5

# 3. Verify
python -c "import pandas as pd; df = pd.read_csv('data/raw/affectnet/affectnet_prepared.csv'); print(f'Samples: {len(df)}')"
```

## Scripts Available

### 1. `check_affectnet_structure.py`
Kiểm tra cấu trúc AffectNet có đúng không.

**Usage:**
```bash
python scripts/check_affectnet_structure.py
python scripts/check_affectnet_structure.py --path "CUSTOM_PATH"
```

### 2. `quick_add_affectnet.py`
Interactive script để integrate AffectNet.

**Usage:**
```bash
python scripts/quick_add_affectnet.py
```

**Options:**
1. Prepare (không copy ảnh)
2. Prepare (copy ảnh)
3. Merge only
4. Prepare + Merge (khuyến nghị)
5. Test mode (1000 samples)

### 3. `prepare_affectnet.py`
Script chi tiết với nhiều options.

**Usage:**
```bash
# Basic
python scripts/prepare_affectnet.py

# Custom source
python scripts/prepare_affectnet.py --source "C:\Custom\Path"

# Copy images
python scripts/prepare_affectnet.py --copy-images

# Test mode
python scripts/prepare_affectnet.py --max-samples 1000

# Merge only
python scripts/prepare_affectnet.py --merge-only
```

## Output Files

### AffectNet Prepared
- **Location:** `data/raw/affectnet/affectnet_prepared.csv`
- **Samples:** ~283,500
- **Columns:** image, expression, emotion_name, image_path, source_dataset, split, original_label, emotion, width, height, file_size

### Merged Datasets
- `data/processed/dataset_small_highest_quality_with_affectnet.csv`
- `data/processed/dataset_high_quality_balanced_with_affectnet.csv`
- `data/processed/dataset_large_diverse_with_affectnet.csv`

## Emotion Mapping

| AffectNet | Standard |
|-----------|----------|
| 0         | Neutral  |
| 1         | Happy    |
| 2         | Sad      |
| 3         | Surprise |
| 4         | Fear     |
| 5         | Disgust  |
| 6         | Angry    |
| 7         | Neutral  |

## Troubleshooting

**Error: Directory not found**
→ Check `C:\Users\admin\Downloads\affectnet` exists

**Error: annotations.csv not found**
→ Check files in `train_set/` and `val_set/`

**Want to test first?**
→ Use option 5 or `--max-samples 1000`

## Full Documentation

See: `scripts/AFFECTNET_INTEGRATION_GUIDE.md`
