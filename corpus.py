# corpus.py - 构建 PASS/FAIL 样本的特征索引
import glob, os, json, numpy as np, faiss, torch
from pathlib import Path
from PIL import Image, ImageFile
from data_loader import load_dataset, split_by_label
from index import get_processor_and_model

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ========== 配置区域 ==========
# 数据路径（支持新旧格式自动识别）
DATA_PATH = "/data_all/share/Huawei/qwen_lora_updated_cot_400/train_updated.json"
# PEFT 适配器路径（如果不使用 PEFT，设置为 None）
PEFT_ADAPTER = None  # 例如: "/path/to/lora/adapter"
# DINOv2 模型 ID
MODEL_ID = "facebook/dinov2-large"
# 是否使用半精度
USE_FP16 = True
# ========== 配置区域结束 ==========

# 读取并解析数据（自动适配格式）
print(f"Loading dataset from {DATA_PATH}")
data = load_dataset(DATA_PATH)
pass_paths, fail_paths = split_by_label(data)
print(f"Found {len(pass_paths)} PASS samples and {len(fail_paths)} FAIL samples")

# 初始化模型（支持 PEFT）
processor, model, device = get_processor_and_model(
    model_id=MODEL_ID,
    peft_adapter_path=PEFT_ADAPTER,
    fp16=USE_FP16
)
print(f"Model loaded on {device}")

@torch.no_grad()
def extract_features(image_paths, batch_size=32):
    """提取图像特征"""
    feats = []
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i+batch_size]
        images = [Image.open(p).convert("RGB") for p in batch_paths]
        inputs = processor(images=images, return_tensors="pt").to(device)
        out = model(**inputs).last_hidden_state   # [B, 1+N, D]
        x = out[:, 0, :]                         # 取 CLS token 作为全局表征
        x = torch.nn.functional.normalize(x.float(), dim=-1)
        feats.append(x.cpu())
    return torch.cat(feats, dim=0).numpy()

# 分别提取 PASS 和 FAIL 样本的特征
print(f"Processing {len(pass_paths)} PASS samples and {len(fail_paths)} FAIL samples")
pass_emb = extract_features(pass_paths) if pass_paths else np.array([]).reshape(0, -1)
fail_emb = extract_features(fail_paths) if fail_paths else np.array([]).reshape(0, -1)

# 落盘元数据与向量（使用脚本相对路径）
base_dir = Path(__file__).resolve().parent
artifacts_dir = base_dir / "artifacts"
os.makedirs(artifacts_dir, exist_ok=True)
np.save(str(artifacts_dir / "pass_corpus_emb.npy"), pass_emb)
np.save(str(artifacts_dir / "fail_corpus_emb.npy"), fail_emb)
with open(artifacts_dir / "pass_corpus_paths.json", "w", encoding="utf-8") as f:
    json.dump(pass_paths, f, ensure_ascii=False, indent=2)
with open(artifacts_dir / "fail_corpus_paths.json", "w", encoding="utf-8") as f:
    json.dump(fail_paths, f, ensure_ascii=False, indent=2)

# 建立分别的（余弦≈内积）索引并保存
if len(pass_paths) > 0:
    d = pass_emb.shape[1]
    pass_index = faiss.IndexFlatIP(d)
    pass_index.add(pass_emb.astype("float32"))
    faiss.write_index(pass_index, str(artifacts_dir / "pass_corpus_flatip.faiss"))
    print(f"Indexed {len(pass_paths)} PASS images, dim={d}")

if len(fail_paths) > 0:
    d = fail_emb.shape[1]
    fail_index = faiss.IndexFlatIP(d)
    fail_index.add(fail_emb.astype("float32"))
    faiss.write_index(fail_index, str(artifacts_dir / "fail_corpus_flatip.faiss"))
    print(f"Indexed {len(fail_paths)} FAIL images, dim={d}")

# 保存 corpus 信息，用于后续检查索引是否需要重建
corpus_info = {
    "corpus_data_path": DATA_PATH,
    "num_pass_samples": len(pass_paths),
    "num_fail_samples": len(fail_paths),
    "created_at": str(Path(DATA_PATH).stat().st_mtime)
}
with open(artifacts_dir / "corpus_info.json", "w", encoding="utf-8") as f:
    json.dump(corpus_info, f, ensure_ascii=False, indent=2)
print(f"\nCorpus info saved. Total: {len(pass_paths)} PASS + {len(fail_paths)} FAIL = {len(pass_paths) + len(fail_paths)} samples")