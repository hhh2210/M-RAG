# M-RAG: 基于图像检索的 Few-Shot 质检系统

## 项目概述

M-RAG 是一个基于 DINOv2 图像特征检索和 Qwen2.5-VL 多模态大模型的质检系统

**工作流程：**
1. 使用 DINOv2 提取训练集图像特征，按 PASS/FAIL 分别建立 FAISS 索引
2. 测试时，对查询图像检索最相似的正负样本作为 few-shot examples
3. 将查询图像和检索到的样本一起输入 Qwen2.5-VL，输出 PASS/FAIL 判断

## 模块说明

### 1. `index.py` - DINOv2 特征提取工具
提供统一的 DINOv2 模型加载和图像编码接口，支持：
- 自动 GPU/CPU 选择和半精度推理
- PEFT（LoRA）适配器加载
- 批量图像编码
- 多尺度特征融合（可选）

**核心函数：**
- `get_processor_and_model()`: 加载 DINOv2 模型和处理器
- `encode_paths()`: 批量编码图像路径，返回 L2 归一化特征向量

### 2. `data_loader.py` - 统一数据加载器
自动识别并解析两种数据格式：
- **旧格式** (`qwen_fixed.json`): `{"image_path": "...", "conversations": [...]}`
- **新格式** (`train_updated.json`, `test_updated.json`): `{"images": [...], "messages": [...]}`

**核心函数：**
- `load_dataset(data_path)`: 自动识别格式并返回统一结构
- `split_by_label(data)`: 按 PASS/FAIL 分离图像路径
- `get_label(item)`: 提取样本标签

### 3. `corpus.py` - 构建特征索引
读取训练数据，提取 PASS/FAIL 样本的 DINOv2 特征，构建 FAISS 索引。

**输出文件** (保存在 `artifacts/` 目录)：
- `pass_corpus_emb.npy` / `fail_corpus_emb.npy`: 特征向量
- `pass_corpus_paths.json` / `fail_corpus_paths.json`: 图像路径列表
- `pass_corpus_flatip.faiss` / `fail_corpus_flatip.faiss`: FAISS 索引

**配置项：**
```python
DATA_PATH = "/path/to/train_updated.json"  # 训练数据路径
PEFT_ADAPTER = None                         # DINOv2 LoRA 路径（可选）
MODEL_ID = "facebook/dinov2-large"          # DINOv2 模型
USE_FP16 = True                             # 是否使用半精度
```

### 4. `query.py` - M-RAG 查询与评估
对测试集进行评估：
1. 使用 DINOv2 编码查询图像
2. 从 PASS/FAIL 索引中各检索 top-1（排除自身）
3. 将检索结果作为 few-shot examples，输入 Qwen2.5-VL 进行判断
4. 计算准确率并保存结果

**配置项：**
```python
TEST_DATA_PATH = "/path/to/test_updated.json"
PEFT_ADAPTER = None                                      # DINOv2 LoRA 路径（可选）
QWEN_PEFT_ADAPTER = None                                 # Qwen2.5-VL LoRA 路径（可选）
QWEN_MODEL_PATH = "/path/to/Qwen2.5-VL-7B-Instruct/"    # Qwen2.5-VL 模型路径
```

**运行参数：**
```bash
python query.py                     # 评估全部测试集
python query.py --max-samples 100   # 仅评估前 100 个样本
```

**输出文件：**
- `artifacts/qa_results.json`: 每个样本的预测结果、检索到的 few-shot examples、准确率统计

## 快速开始

### 1. 安装依赖
```bash
pip install torch torchvision transformers faiss-cpu pillow qwen-vl-utils peft tqdm
```

### 2. 构建索引
修改 `corpus.py` 中的 `DATA_PATH`，然后运行：
```bash
python corpus.py
```

### 3. 运行评估
修改 `query.py` 中的 `TEST_DATA_PATH` 和 `QWEN_MODEL_PATH`，然后运行：
```bash
python query.py
```

## 数据格式

### 旧格式 (qwen_fixed.json)
```json
[
  {
    "image_path": "/path/to/image.jpg",
    "conversations": [
      {"from": "user", "value": "请判断该图像..."},
      {"from": "assistant", "value": "PASS"}
    ]
  }
]
```

### 新格式 (train_updated.json / test_updated.json)
```json
[
  {
    "images": ["/path/to/image.jpg"],
    "messages": [
      {"role": "user", "content": "<image>..."},
      {"role": "assistant", "content": "PASS"}
    ]
  }
]
```

**注意：** `data_loader.py` 会自动识别格式，无需手动转换。

## PEFT 支持

如果使用 LoRA 微调过的模型，可以在配置中指定 PEFT 适配器路径：
```python
# corpus.py 和 query.py 中
PEFT_ADAPTER = "/path/to/dinov2-lora"    # DINOv2 LoRA
QWEN_PEFT_ADAPTER = "/path/to/qwen-lora" # Qwen2.5-VL LoRA（仅 query.py）
```