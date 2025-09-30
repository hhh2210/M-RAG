# data_loader.py - 统一数据加载器
import json
from typing import List, Dict, Tuple

def load_dataset(data_path: str) -> List[Dict]:
    """自动识别并加载两种格式的数据。

    Args:
        data_path: JSON 数据文件路径

    Returns:
        统一格式的数据列表，每项包含:
        - image_path: 图片路径
        - label: 标签（PASS/FAIL）
        - raw_data: 原始数据（保留用于调试）
    """
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not data:
        return []

    # 检测数据格式
    first_item = data[0]
    if "messages" in first_item and "images" in first_item:
        # 新格式：train_updated.json / test_updated.json
        return parse_new_format(data)
    elif "conversations" in first_item and "image_path" in first_item:
        # 旧格式：qwen_fixed.json
        return parse_old_format(data)
    else:
        raise ValueError(f"Unknown data format in {data_path}")

def parse_new_format(data: List[Dict]) -> List[Dict]:
    """解析新格式 (train_updated.json / test_updated.json)。

    格式示例:
    {
      "messages": [
        {"content": "<image>...", "role": "user"},
        {"content": "PASS" 或 JSON字符串, "role": "assistant"}
      ],
      "images": ["/path/to/image.jpg"]
    }
    """
    parsed = []
    for item in data:
        # 提取图片路径
        images = item.get("images", [])
        if not images:
            continue

        # 提取 assistant 的回复
        assistant_value = None
        for msg in item["messages"]:
            if msg["role"] == "assistant":
                content = msg["content"]
                # 尝试解析 JSON（train_updated 可能是 JSON 格式）
                try:
                    result = json.loads(content)
                    assistant_value = result.get("result")  # 提取 result 字段
                except:
                    # 如果不是 JSON，直接使用原始内容（test_updated 是简单的 PASS/FAIL）
                    assistant_value = content
                break

        parsed.append({
            "image_path": images[0],  # 使用第一张图片
            "label": assistant_value,
            "raw_data": item  # 保留原始数据
        })
    return parsed

def parse_old_format(data: List[Dict]) -> List[Dict]:
    """解析旧格式 (qwen_fixed.json)。

    格式示例:
    {
      "conversations": [
        {"from": "user", "value": "..."},
        {"from": "assistant", "value": "PASS"}
      ],
      "image_path": "/path/to/image.jpg"
    }
    """
    parsed = []
    for item in data:
        assistant_value = None
        for conv in item["conversations"]:
            if conv["from"] == "assistant":
                assistant_value = conv["value"]
                break

        parsed.append({
            "image_path": item["image_path"],
            "label": assistant_value,
            "raw_data": item
        })
    return parsed

def split_by_label(data: List[Dict]) -> Tuple[List[str], List[str]]:
    """按 PASS/FAIL 分类图片路径。

    Args:
        data: load_dataset 返回的数据

    Returns:
        (pass_paths, fail_paths) 两个图片路径列表
    """
    pass_paths = []
    fail_paths = []

    for item in data:
        label = item.get("label", "")
        if label is None:
            continue

        image_path = item["image_path"]
        label_upper = str(label).upper()

        # 更精确的判断：只在明确包含 PASS 且不包含 FAIL 时归为 PASS
        if "PASS" in label_upper and "FAIL" not in label_upper:
            pass_paths.append(image_path)
        elif "FAIL" in label_upper:
            fail_paths.append(image_path)

    return pass_paths, fail_paths

def get_label(item: Dict) -> str:
    """获取样本的标签（PASS/FAIL）。

    Args:
        item: load_dataset 返回的单个样本

    Returns:
        标准化的标签（"PASS" 或 "FAIL"），如果无法识别则返回 None
    """
    label = item.get("label", "")
    if label is None:
        return None

    label_upper = str(label).upper()

    if "PASS" in label_upper and "FAIL" not in label_upper:
        return "PASS"
    elif "FAIL" in label_upper:
        return "FAIL"
    else:
        return None