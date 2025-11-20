# Hướng Dẫn Tích Hợp AffectNet Dataset

## Tổng Quan

Script này giúp bạn tích hợp AffectNet dataset từ `C:\Users\admin\Downloads\affectnet` vào hệ thống và merge với 3 datasets hiện có.

## Cấu Trúc AffectNet Yêu Cầu

Đảm bảo AffectNet có cấu trúc như sau:

```
C:\Users\admin\Downloads\affectnet\
├── train_set\
│   ├── images\
│   │   ├── 0.jpg
│   │   ├── 1.jpg
│   │   └── ...
│   └── annotations.csv
└── val_set\
    ├── images\
    │   ├── 0.jpg
    │   ├── 1.jpg
    │   └── ...
    └── annotations.csv
```

## Cách Sử Dụng

### Option 1: Script Nhanh (Khuyến Nghị)

```bash
python scripts/quick_add_affectnet.py
```

Chọn một trong các options:
1. **Prepare AffectNet (không copy ảnh)** - Nhanh nhất, giữ ảnh ở vị trí gốc
2. **Prepare AffectNet (copy ảnh)** - Copy ảnh vào project (tốn thời gian và dung lượng)
3. **Merge với datasets hiện có** - Nếu đã prepare rồi
4. **Làm tất cả** - Prepare + Merge (không copy ảnh)
5. **Test mode** - Chỉ lấy 1000 samples để test

### Option 2: Script Chi Tiết

```bash
# Prepare AffectNet (không copy ảnh)
python scripts/prepare_affectnet.py --source "C:\Users\admin\Downloads\affectnet"

# Prepare AffectNet (copy ảnh vào project)
python scripts/prepare_affectnet.py --source "C:\Users\admin\Downloads\affectnet" --copy-images

# Test với 1000 samples
python scripts/prepare_affectnet.py --source "C:\Users\admin\Downloads\affectnet" --max-samples 1000

# Chỉ merge (nếu đã prepare rồi)
python scripts/prepare_affectnet.py --merge-only
```

## Kết Quả

Sau khi chạy, bạn sẽ có:

### 1. AffectNet Prepared CSV
- **Vị trí:** `data/raw/affectnet/affectnet_prepared.csv`
- **Nội dung:** Tất cả samples từ AffectNet với metadata

### 2. Merged Datasets
Trong `data/processed/`, bạn sẽ có các file mới:
- `dataset_small_highest_quality_with_affectnet.csv`
- `dataset_high_quality_balanced_with_affectnet.csv`
- `dataset_large_diverse_with_affectnet.csv`

Mỗi file sẽ chứa:
- Tất cả samples từ dataset gốc
- Tất cả samples từ AffectNet
- Cột `source_dataset` để phân biệt nguồn

## Emotion Mapping

AffectNet sử dụng mapping sau:

| Label | Emotion   | Mapped To |
|-------|-----------|-----------|
| 0     | Neutral   | Neutral   |
| 1     | Happy     | Happy     |
| 2     | Sad       | Sad       |
| 3     | Surprise  | Surprise  |
| 4     | Fear      | Fear      |
| 5     | Disgust   | Disgust   |
| 6     | Angry     | Angry     |
| 7     | Contempt  | Neutral   |

## Lưu Ý Quan Trọng

### 1. Không Copy Ảnh (Khuyến Nghị)
- **Ưu điểm:** Nhanh, không tốn dung lượng
- **Nhược điểm:** Phải giữ ảnh ở vị trí gốc
- **Phù hợp:** Khi bạn có đủ dung lượng ở Downloads và không cần di chuyển

### 2. Copy Ảnh
- **Ưu điểm:** Tất cả ảnh trong project, dễ quản lý
- **Nhược điểm:** Tốn thời gian copy, tốn ~50GB dung lượng
- **Phù hợp:** Khi bạn muốn tổ chức tất cả trong project

### 3. Kích Thước Dataset

AffectNet rất lớn:
- **Train set:** ~280,000 images
- **Val set:** ~3,500 images
- **Total:** ~283,500 images
- **Disk space:** ~30GB compressed, ~50GB extracted

Nếu muốn test trước, dùng `--max-samples 1000` để chỉ lấy 1000 samples mỗi split.

## Kiểm Tra Kết Quả

### 1. Xem AffectNet Prepared
```python
import pandas as pd

df = pd.read_csv('data/raw/affectnet/affectnet_prepared.csv')
print(f"Total samples: {len(df)}")
print("\nEmotion distribution:")
print(df['emotion'].value_counts())
print("\nSplit distribution:")
print(df['split'].value_counts())
```

### 2. Xem Merged Dataset
```python
import pandas as pd

df = pd.read_csv('data/processed/dataset_large_diverse_with_affectnet.csv')
print(f"Total samples: {len(df)}")
print("\nDataset sources:")
print(df['source_dataset'].value_counts())
print("\nEmotion distribution:")
print(df['emotion'].value_counts())
```

## Troubleshooting

### Lỗi: "AffectNet source not found"
- Kiểm tra đường dẫn: `C:\Users\admin\Downloads\affectnet`
- Đảm bảo thư mục tồn tại và có quyền truy cập

### Lỗi: "Annotation file not found"
- Kiểm tra file `annotations.csv` trong `train_set/` và `val_set/`
- Đảm bảo tên file chính xác (không phải `annotation.csv` hay `labels.csv`)

### Lỗi: "Could not identify image and emotion columns"
- Mở file `annotations.csv` để xem tên cột
- Script sẽ tự động tìm cột chứa 'image' và 'emotion'
- Nếu không tìm thấy, có thể cần chỉnh sửa script

### Ảnh không load được
- Kiểm tra đường dẫn trong CSV
- Nếu dùng option "không copy ảnh", đảm bảo ảnh vẫn ở vị trí gốc
- Nếu di chuyển thư mục AffectNet, cần prepare lại

## Bước Tiếp Theo

Sau khi merge thành công:

1. **Kiểm tra merged datasets:**
   ```bash
   python scripts/check_datasets.py
   ```

2. **Generate statistics:**
   ```python
   from src.data.dataset_aggregator import DatasetAggregator
   
   aggregator = DatasetAggregator()
   df = pd.read_csv('data/processed/dataset_large_diverse_with_affectnet.csv')
   report = aggregator.generate_statistics_report(df)
   ```

3. **Tiến hành training:**
   - Sử dụng merged dataset để train models
   - AffectNet sẽ cung cấp thêm ~280K samples
   - Giúp cải thiện độ chính xác đáng kể

## Câu Hỏi Thường Gặp

**Q: Tôi nên dùng option nào?**
A: Dùng option 4 (Làm tất cả, không copy ảnh) nếu bạn có đủ dung lượng ở Downloads.

**Q: Mất bao lâu để prepare?**
A: 
- Không copy ảnh: ~5-10 phút
- Copy ảnh: ~30-60 phút (tùy tốc độ ổ cứng)

**Q: Tôi có thể xóa ảnh gốc sau khi copy không?**
A: Có, nếu bạn đã dùng option `--copy-images`.

**Q: Làm sao để chỉ lấy một phần AffectNet?**
A: Dùng `--max-samples 10000` để lấy 10,000 samples mỗi split.

**Q: Merged dataset có bị duplicate không?**
A: Không, mỗi dataset giữ nguồn riêng trong cột `source_dataset`.

## Liên Hệ

Nếu gặp vấn đề, kiểm tra:
1. Log file: `data/reports/data_pipeline.log`
2. Error messages trong console
3. Cấu trúc thư mục AffectNet
