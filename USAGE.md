# M-RAG 使用指南

## 更新说明

M-RAG 现已支持：
- ✅ **Transformers + PEFT** 模型加载（支持 LoRA 等适配器）
- ✅ **多种数据格式**自动识别（旧格式 `qwen_fixed.json` 和新格式 `train_updated.json`）
- ✅ **统一的数据接口**，无需修改现有代码即可切换数据源

## 快速开始

### 1. 构建语料库索引

编辑 `corpus.py` 配置区域：

```python
# 数据路径（支持新旧格式自动识别）
DATA_PATH = "/data_all/share/Huawei/qwen_lora_updated_cot_400/train_updated.json"

# PEFT 适配器路径（如果不使用 PEFT，设置为 None）
PEFT_ADAPTER = None  # 或 "/path/to/lora/adapter"

# DINOv2 模型 ID
MODEL_ID = "facebook/dinov2-large"

# 是否使用半精度
USE_FP16 = True
```

运行：
```bash
python corpus.py
```

### 2. 执行查询与评估

编辑 `query.py` 配置区域：

```python
# 测试数据路径（支持新旧格式自动识别）
TEST_DATA_PATH = "/data_all/share/Huawei/qwen_lora_updated_cot_400/test_updated.json"

# PEFT 适配器路径
PEFT_ADAPTER = None  # 或 "/path/to/lora/adapter"

# DINOv2 模型 ID
DINOV2_MODEL_ID = "facebook/dinov2-large"

# Qwen2.5-VL 模型路径
QWEN_MODEL_PATH = "/data_all/share/models/HuaWei/Qwen2.5/Qwen2.5-VL-7B-Instruct/"
```

运行：
```bash
python query.py [--max-samples N]
```

## 使用 PEFT 适配器

如果你训练了 LoRA 适配器，只需在配置中指定路径：

```python
PEFT_ADAPTER = "/path/to/your/lora/adapter"
```

代码会自动：
1. 加载基础模型
2. 加载 PEFT 适配器
3. 合并权重以提升推理速度

## 数据格式说明

### 新格式 (train_updated.json / test_updated.json)

```json
[
  {
    "messages": [
      {"content": "<image>请判断...", "role": "user"},
      {"content": "PASS", "role": "assistant"}
    ],
    "images": ["/path/to/image.jpg"]
  }
]
```

### 旧格式 (qwen_fixed.json)

```json
[
  {
    "conversations": [
      {"from": "user", "value": "..."},
      {"from": "assistant", "value": "PASS"}
    ],
    "image_path": "/path/to/image.jpg"
  }
]
```

**无需手动转换**，`data_loader.py` 会自动识别并统一处理。

## 核心模块说明

### `data_loader.py`
- `load_dataset(path)` - 自动识别并加载数据
- `split_by_label(data)` - 按 PASS/FAIL 分类
- `get_label(item)` - 获取样本标签

### `index.py`
- `get_processor_and_model()` - 加载模型，支持 PEFT

参数：
- `model_id` - 模型 ID
- `peft_adapter_path` - PEFT 适配器路径（可选）
- `device` - 设备
- `fp16` - 是否使用半精度
- `merge_adapter` - 是否合并适配器（默认 True）

## 依赖安装

如需使用 PEFT：
```bash
pip install peft
```

## 示例：使用自己的 LoRA 模型

```python
# 在 corpus.py 中
DATA_PATH = "/your/train_data.json"
PEFT_ADAPTER = "/your/lora/checkpoint-1000"
MODEL_ID = "facebook/dinov2-large"
USE_FP16 = True

# 在 query.py 中
TEST_DATA_PATH = "/your/test_data.json"
PEFT_ADAPTER = "/your/lora/checkpoint-1000"  # 使用相同的适配器
```

## 注意事项

1. **数据格式兼容**：代码会自动识别数据格式，无需手动指定
2. **PEFT 可选**：如果不使用 PEFT，将 `PEFT_ADAPTER` 设为 `None`
3. **标签提取**：支持从 JSON 字符串或纯文本中提取 PASS/FAIL 标签
4. **向后兼容**：修改后的代码完全兼容旧版数据格式