#!/usr/bin/env python3
# eval_datasets.py - 评估多个数据集的准确率
import json, numpy as np, faiss, torch, argparse
from pathlib import Path
from PIL import Image, ImageFile
from transformers import AutoProcessor, AutoModelForVision2Seq
from qwen_vl_utils import process_vision_info
from tqdm import tqdm
from data_loader import load_dataset, get_label
from index import get_processor_and_model

ImageFile.LOAD_TRUNCATED_IMAGES = True
import os
# 设置使用 GPU 0
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# ========== 配置区域 ==========
# PEFT 适配器路径（DINOv2 的 LoRA，通常不需要）
DINOV2_PEFT_ADAPTER = None
# Qwen2.5-VL PEFT 适配器路径
QWEN_PEFT_ADAPTER = "/data_all/share/Huawei/qwen_lora_updated_cot_400/"
# DINOv2 模型 ID
DINOV2_MODEL_ID = "facebook/dinov2-large"
# Qwen2.5-VL 模型路径
QWEN_MODEL_PATH = "/data_all/share/models/HuaWei/Qwen2.5/Qwen2.5-VL-7B-Instruct/"
# 是否使用半精度
USE_FP16 = True
# ========== 配置区域结束 ==========

def get_retrieval_results(query_vec, index, paths, exclude_path=None, k=1):
    """从索引中检索最相似的图片，排除指定路径"""
    D, I = index.search(query_vec.astype("float32"), min(k*10, index.ntotal))
    results = []
    for i in range(len(I[0])):
        idx = I[0][i]
        path = paths[idx]
        if exclude_path is None or path != exclude_path:
            results.append((int(idx), path, float(D[0][i])))
            if len(results) >= k:
                break
    return results

def load_qwen(model_path, device, peft_adapter_path=None):
    """加载 Qwen2.5-VL 模型，支持可选的 PEFT 适配器"""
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
    """使用 Qwen2.5-VL 进行预测"""
    def to_uri(p):
        return f"file://{p}"

    messages = []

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

def evaluate_dataset(dataset_path, processor, model, vl_processor, vl_model, device,
                     pass_index, fail_index, pass_paths, fail_paths, max_samples=None):
    """评估单个数据集"""
    print(f"\n{'='*60}")
    print(f"Evaluating: {dataset_path}")
    print(f"{'='*60}")

    # 加载数据
    test_data = load_dataset(dataset_path)
    if max_samples is not None:
        test_data = test_data[:max_samples]
    print(f"Loaded {len(test_data)} samples")

    @torch.no_grad()
    def encode_image(image_path):
        """编码单张图片"""
        image = Image.open(image_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(device)
        out = model(**inputs).last_hidden_state
        feat = out[:, 0, :]
        feat = torch.nn.functional.normalize(feat.float(), dim=-1)
        return feat.cpu().numpy()

    results = []
    correct_predictions = 0
    total_predictions = 0

    for item in tqdm(test_data, desc="Evaluating", unit="img"):
        query_path = item["image_path"]
        ground_truth = get_label(item)

        # 编码查询图片
        try:
            query_vec = encode_image(query_path)
        except Exception as e:
            print(f"Error encoding {query_path}: {e}")
            continue

        # 从正负样本库检索
        pass_results = get_retrieval_results(query_vec, pass_index, pass_paths,
                                           exclude_path=query_path, k=1)
        fail_results = get_retrieval_results(query_vec, fail_index, fail_paths,
                                           exclude_path=query_path, k=1)

        # 使用 Qwen2.5-VL 进行预测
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

        results.append({
            "query_path": query_path,
            "ground_truth": ground_truth,
            "prediction": prediction,
            "positive_fewshot": pass_results[0] if pass_results else None,
            "negative_fewshot": fail_results[0] if fail_results else None,
            "llm_response": llm_text
        })

    # 计算并显示结果
    accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0
    print(f"\n{'='*60}")
    print(f"Results for: {Path(dataset_path).name}")
    print(f"{'='*60}")
    print(f"Total samples: {len(results)}")
    print(f"Valid predictions: {total_predictions}")
    print(f"Correct predictions: {correct_predictions}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"{'='*60}\n")

    return results, accuracy

def main():
    parser = argparse.ArgumentParser(description="Evaluate M-RAG on multiple datasets")
    parser.add_argument("--datasets", nargs="+", required=True, help="Paths to dataset JSON files")
    parser.add_argument("--max-samples", type=int, default=None, help="Maximum samples per dataset")
    parser.add_argument("--corpus-data", type=str, required=True, help="Path to corpus data (for building index)")
    args = parser.parse_args()

    # 初始化设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 加载索引与路径
    base_dir = Path(__file__).resolve().parent
    artifacts_dir = base_dir / "artifacts"
    corpus_info_path = artifacts_dir / "corpus_info.json"

    # 检查是否需要构建索引
    need_rebuild = False
    if not (artifacts_dir / "pass_corpus_flatip.faiss").exists():
        print("\nCorpus index not found. Building new index...")
        need_rebuild = True
    else:
        # 检查索引是否是从当前 corpus-data 构建的
        if corpus_info_path.exists():
            with open(corpus_info_path, "r") as f:
                corpus_info = json.load(f)
            if corpus_info.get("corpus_data_path") != args.corpus_data:
                print(f"\nCorpus data changed:")
                print(f"  Old: {corpus_info.get('corpus_data_path')}")
                print(f"  New: {args.corpus_data}")
                print("Rebuilding corpus index...")
                need_rebuild = True
            else:
                print(f"\nUsing existing corpus index (built from: {args.corpus_data})")
        else:
            print("\nCorpus info not found. Rebuilding index to ensure consistency...")
            need_rebuild = True

    if need_rebuild:
        from data_loader import split_by_label
        corpus_data = load_dataset(args.corpus_data)
        pass_paths, fail_paths = split_by_label(corpus_data)
        print(f"Found {len(pass_paths)} PASS and {len(fail_paths)} FAIL samples")

        # 初始化 DINOv2 模型
        processor, model, device = get_processor_and_model(
            model_id=DINOV2_MODEL_ID,
            peft_adapter_path=DINOV2_PEFT_ADAPTER,
            fp16=USE_FP16
        )

        # 提取特征
        @torch.no_grad()
        def extract_features(image_paths, batch_size=32):
            feats = []
            for i in tqdm(range(0, len(image_paths), batch_size), desc="Extracting features"):
                batch_paths = image_paths[i:i+batch_size]
                images = [Image.open(p).convert("RGB") for p in batch_paths]
                inputs = processor(images=images, return_tensors="pt").to(device)
                out = model(**inputs).last_hidden_state
                x = out[:, 0, :]
                x = torch.nn.functional.normalize(x.float(), dim=-1)
                feats.append(x.cpu())
            return torch.cat(feats, dim=0).numpy()

        pass_emb = extract_features(pass_paths) if pass_paths else np.array([]).reshape(0, -1)
        fail_emb = extract_features(fail_paths) if fail_paths else np.array([]).reshape(0, -1)

        # 保存索引
        artifacts_dir.mkdir(exist_ok=True)
        np.save(str(artifacts_dir / "pass_corpus_emb.npy"), pass_emb)
        np.save(str(artifacts_dir / "fail_corpus_emb.npy"), fail_emb)
        with open(artifacts_dir / "pass_corpus_paths.json", "w", encoding="utf-8") as f:
            json.dump(pass_paths, f, ensure_ascii=False, indent=2)
        with open(artifacts_dir / "fail_corpus_paths.json", "w", encoding="utf-8") as f:
            json.dump(fail_paths, f, ensure_ascii=False, indent=2)

        if len(pass_paths) > 0:
            d = pass_emb.shape[1]
            pass_index = faiss.IndexFlatIP(d)
            pass_index.add(pass_emb.astype("float32"))
            faiss.write_index(pass_index, str(artifacts_dir / "pass_corpus_flatip.faiss"))

        if len(fail_paths) > 0:
            d = fail_emb.shape[1]
            fail_index = faiss.IndexFlatIP(d)
            fail_index.add(fail_emb.astype("float32"))
            faiss.write_index(fail_index, str(artifacts_dir / "fail_corpus_flatip.faiss"))

        # 保存 corpus 信息，用于后续检查
        corpus_info = {
            "corpus_data_path": args.corpus_data,
            "num_pass_samples": len(pass_paths),
            "num_fail_samples": len(fail_paths),
            "created_at": str(Path(args.corpus_data).stat().st_mtime)
        }
        with open(corpus_info_path, "w", encoding="utf-8") as f:
            json.dump(corpus_info, f, ensure_ascii=False, indent=2)

        print("Corpus index built successfully")
    else:
        print("Loading existing corpus index...")

    # 加载索引
    pass_index = faiss.read_index(str(artifacts_dir / "pass_corpus_flatip.faiss"))
    fail_index = faiss.read_index(str(artifacts_dir / "fail_corpus_flatip.faiss"))
    with open(artifacts_dir / "pass_corpus_paths.json", "r", encoding="utf-8") as f:
        pass_paths = json.load(f)
    with open(artifacts_dir / "fail_corpus_paths.json", "r", encoding="utf-8") as f:
        fail_paths = json.load(f)

    # 加载模型
    print("\nLoading DINOv2 model...")
    processor, model, device = get_processor_and_model(
        model_id=DINOV2_MODEL_ID,
        peft_adapter_path=DINOV2_PEFT_ADAPTER,
        fp16=USE_FP16
    )

    print("\nLoading Qwen2.5-VL model...")
    vl_processor, vl_model = load_qwen(QWEN_MODEL_PATH, device, peft_adapter_path=QWEN_PEFT_ADAPTER)

    # 评估每个数据集
    all_results = {}
    for dataset_path in args.datasets:
        results, accuracy = evaluate_dataset(
            dataset_path, processor, model, vl_processor, vl_model, device,
            pass_index, fail_index, pass_paths, fail_paths,
            max_samples=args.max_samples
        )
        all_results[dataset_path] = {
            "accuracy": accuracy,
            "results": results
        }

        # 保存结果
        output_path = artifacts_dir / f"results_{Path(dataset_path).stem}.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Results saved to {output_path}")

    # 打印总结
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    for dataset_path, result in all_results.items():
        print(f"{Path(dataset_path).name}: {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)")
    print("="*60)

if __name__ == "__main__":
    main()