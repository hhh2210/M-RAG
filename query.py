# query.py - M-RAG 查询与评估
import json, numpy as np, faiss, torch
from pathlib import Path
from PIL import Image, ImageFile
from transformers import AutoProcessor, AutoModelForVision2Seq
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from data_loader import load_dataset, get_label
from index import get_processor_and_model

gpuid=0
ImageFile.LOAD_TRUNCATED_IMAGES = True

# ========== 配置区域 ==========
# 测试数据路径（支持新旧格式自动识别）
TEST_DATA_PATH = "/data_all/share/Huawei/qwen_lora_updated_cot_400/test_updated.json"
# PEFT 适配器路径（如果不使用 PEFT，设置为 None）
PEFT_ADAPTER = "/data_all/share/Huawei/qwen_lora_updated_cot_400/" # 例如: "/path/to/lora/adapter"
# Qwen2.5-VL PEFT 适配器路径（如果不使用，设置为 None）
QWEN_PEFT_ADAPTER = None  # 例如: "/data_all/share/Huawei/qwen_lora_updated_cot_400/"
# DINOv2 模型 ID
DINOV2_MODEL_ID = "facebook/dinov2-large"
# Qwen2.5-VL 模型路径
QWEN_MODEL_PATH = "/data_all/share/models/HuaWei/Qwen2.5/Qwen2.5-VL-7B-Instruct/"
# # 是否使用半精度
USE_FP16 = True
# ========== 配置区域结束 ==========

def get_retrieval_results(query_vec, index, paths, exclude_path=None, k=1):
    """从索引中检索最相似的图片，排除指定路径"""
    D, I = index.search(query_vec.astype("float32"), min(k*10, index.ntotal))  # 多取一些候选
    results = []
    for i in range(len(I[0])):
        idx = I[0][i]
        path = paths[idx]
        if exclude_path is None or path != exclude_path:
            results.append((int(idx), path, float(D[0][i])))
            if len(results) >= k:
                break
    return results

# ---------------- Qwen2.5-VL inference ---------------- #
def load_qwen(model_path, device, peft_adapter_path=None):
    """加载 Qwen2.5-VL 模型，支持可选的 PEFT 适配器。

    Args:
        model_path: 基础模型路径
        device: 设备
        peft_adapter_path: PEFT 适配器路径（可选）

    Returns:
        (processor, model)
    """
    processor = AutoProcessor.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=True
    )
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForVision2Seq.from_pretrained(
        model_path,
        dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
        local_files_only=True,
    )

    # 如果提供了 PEFT 适配器路径，则加载
    if peft_adapter_path is not None:
        try:
            from peft import PeftModel
            print(f"Loading PEFT adapter for Qwen from {peft_adapter_path}")
            model = PeftModel.from_pretrained(model, peft_adapter_path)
            print("PEFT adapter loaded successfully")
        except ImportError:
            print("Warning: peft not installed. Install with: pip install peft")
            print("Continuing without PEFT adapter...")
        except Exception as e:
            print(f"Error loading PEFT adapter: {e}")
            print("Continuing with base model...")

    if device != "cuda":
        model = model.to(device)
    model.eval()
    return processor, model

@torch.no_grad()
def qwen_predict(processor, vl_model, device, query_path, pos_example_path=None, neg_example_path=None):
    """使用 Qwen2.5-VL 官方范式：messages + process_vision_info + trimmed decoding。"""
    def to_uri(p):
        return f"file://{p}"

    messages = []
    messages.append({
        "role": "system",
        "content": [
            {"type": "text", "text": "你是图像质检助手。判断图像中的机柜/机房进线孔密封质量是否合格。只能回答 PASS 或 FAIL。仅根据图片检查以下两点：\n1) 机房馈窗是否用防火泥密封，馈窗自带的塞子是否完整无缺失；\n2) 机柜馈线孔是否用防火泥密封。\n\n判定逻辑（必须遵循）：\n- FAIL 条件（任一出现才判 FAIL）：可见贯通孔洞/明显缝隙；未见防火泥封堵；塞子明确缺失且该孔位未被防火泥实体封堵。\n- PASS 条件：看见防火泥对相关位置进行连续覆盖，未见贯通孔洞或明显缝隙。若塞子被防火泥覆盖或视角不可见，视为正常，不作为不合格依据。面板上的未开孔金属盲盖不视为孔洞。\n\n**判断要点：**\n- PASS特征：防火泥连续覆盖、密封材料贴合良好、无贯通孔洞或明显缝隙\n- FAIL特征：存在明显缝隙、缺少防火泥封堵、有贯通孔洞、密封不连续\n\n识别要点（帮助区分）：\n- 防火泥：质地粗糙、抹平痕迹、非规则边；常见白/灰/红/棕色，呈\"填缝\"状态贴合孔缘与电缆。\n- 接头：白/灰塑料或金属，六角帽/螺纹、表面光滑；**这不等于防火泥密封，不构成 PASS 证据。\n- 强制说明：本检查项目以\"防火泥密封\"为核心判据。仅有格兰/接头而未见防火泥时，不得因为\"格兰自带密封\"而给 PASS。\n\n**重要提醒：**\n- 防火泥必须连续覆盖，不能有断续或缺失\n- 不要因为\"无法确认塞子\"而直接判FAIL\n- 关键在于是否存在贯通孔洞和明显缝隙\n- 必须严格区分防火泥封堵与其他填充材料"}
        ]
    })

    if pos_example_path is not None:
        messages.append({
            "role": "user",
            "content": [
                {"type": "image", "image": to_uri(pos_example_path)},
                {"type": "text", "text": "示例：这张图像是合格的。答案：PASS"}
            ]
        })

    if neg_example_path is not None:
        messages.append({
            "role": "user",
            "content": [
                {"type": "image", "image": to_uri(neg_example_path)},
                {"type": "text", "text": "示例：这张图像是不合格的。答案：FAIL"}
            ]
        })

    messages.append({
        "role": "user",
        "content": [
            {"type": "image", "image": to_uri(query_path)},
            {"type": "text", "text": "现在请判断这张图像是否合格。仅输出 PASS 或 FAIL。"}
        ]
    })

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(device)

    generated_ids = vl_model.generate(**inputs, max_new_tokens=16, do_sample=False, temperature=0.0, repetition_penalty=1.05)
    generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    text_upper = output_text.upper()
    norm = None
    if "PASS" in text_upper and "FAIL" not in text_upper:
        norm = "PASS"
    elif "FAIL" in text_upper and "PASS" not in text_upper:
        norm = "FAIL"
    else:
        last_pass = text_upper.rfind("PASS")
        last_fail = text_upper.rfind("FAIL")
        if last_pass > last_fail:
            norm = "PASS"
        elif last_fail > last_pass:
            norm = "FAIL"

    return output_text.strip(), norm

# 读取测试数据（自动适配格式）
print(f"Loading test dataset from {TEST_DATA_PATH}")
test_data = load_dataset(TEST_DATA_PATH)
print(f"Loaded {len(test_data)} test samples")

# 加载索引与路径（脚本相对路径）
base_dir = Path(__file__).resolve().parent
artifacts_dir = base_dir / "artifacts"
pass_index = faiss.read_index(str(artifacts_dir / "pass_corpus_flatip.faiss"))
fail_index = faiss.read_index(str(artifacts_dir / "fail_corpus_flatip.faiss"))
with open(artifacts_dir / "pass_corpus_paths.json", "r", encoding="utf-8") as f:
    pass_paths = json.load(f)
with open(artifacts_dir / "fail_corpus_paths.json", "r", encoding="utf-8") as f:
    fail_paths = json.load(f)

# 初始化 DINOv2 模型（支持 PEFT）
device = "cuda" if torch.cuda.is_available() else "cpu"
processor, model, device = get_processor_and_model(
    model_id=DINOV2_MODEL_ID,
    peft_adapter_path=PEFT_ADAPTER,
    fp16=USE_FP16
)
print(f"DINOv2 model loaded on {device}")

@torch.no_grad()
def encode_image(image_path):
    """编码单张图片"""
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)
    out = model(**inputs).last_hidden_state
    feat = out[:, 0, :]
    feat = torch.nn.functional.normalize(feat.float(), dim=-1)
    return feat.cpu().numpy()

# QA 测试循环
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--max-samples", type=int, default=None)
args = parser.parse_args()

print("Starting QA evaluation...")
results = []
correct_predictions = 0
total_predictions = 0

# 加载 Qwen2.5-VL 模型
vl_processor, vl_model = load_qwen(QWEN_MODEL_PATH, device, peft_adapter_path=QWEN_PEFT_ADAPTER)

eval_data = test_data if args.max_samples is None else test_data[:args.max_samples]
for i, item in enumerate(tqdm(eval_data, desc="Evaluating", unit="img")):
    query_path = item["image_path"]
    ground_truth = get_label(item)  # 使用统一的标签获取函数

    # 编码查询图片
    try:
        query_vec = encode_image(query_path)
    except Exception as e:
        continue

    # 从正样本库检索 top1（排除自身）
    pass_results = get_retrieval_results(query_vec, pass_index, pass_paths,
                                       exclude_path=query_path, k=1)

    # 从负样本库检索 top1（排除自身）
    fail_results = get_retrieval_results(query_vec, fail_index, fail_paths,
                                       exclude_path=query_path, k=1)

    # 使用检索到的样本作为 few-shots，调用 Qwen2.5-VL 进行回答
    pos_example_path = pass_results[0][1] if pass_results else None
    neg_example_path = fail_results[0][1] if fail_results else None
    llm_text, llm_label = qwen_predict(
        vl_processor, vl_model, device,
        query_path=query_path,
        pos_example_path=pos_example_path,
        neg_example_path=neg_example_path,
    )
    prediction = llm_label

    # 计算准确率
    if prediction is not None and ground_truth is not None:
        total_predictions += 1
        if prediction == ground_truth:
            correct_predictions += 1

    # 保存结果
    test_result = {
        "query_path": query_path,
        "ground_truth": ground_truth,
        "prediction": prediction,
        "positive_fewshot": pass_results[0] if pass_results else None,
        "negative_fewshot": fail_results[0] if fail_results else None,
        "llm_response": llm_text
    }
    results.append(test_result)

    # 使用 tqdm 展示进度，不打印逐条详情

# 计算并显示准确率
accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0

# 保存测试结果（脚本相对路径）
with open(artifacts_dir / "qa_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"QA evaluation completed. Results saved to {artifacts_dir / 'qa_results.json'}")
print(f"Total test cases: {len(results)}")
print(f"Valid predictions: {total_predictions}")
print(f"Correct predictions: {correct_predictions}")
print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")