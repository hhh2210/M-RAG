# index.py - DINOv2 utilities using Transformers
import os, json, numpy as np, torch
from PIL import Image, ImageFile
from transformers import AutoImageProcessor, AutoModel

ImageFile.LOAD_TRUNCATED_IMAGES = True

def get_processor_and_model(
    model_id="facebook/dinov2-large",
    peft_adapter_path=None,
    device=None,
    fp16=False,
    merge_adapter=True
):
    """加载 AutoImageProcessor 和 AutoModel，支持可选的 PEFT 适配器。

    Args:
        model_id: 基础模型 ID
        peft_adapter_path: PEFT 适配器路径（LoRA 等），为 None 则不加载
        device: 设备（cuda/cpu），为 None 则自动选择
        fp16: 是否使用半精度
        merge_adapter: 是否合并适配器权重（提升推理速度）

    Returns:
        (processor, model, actual_device)
    """
    actual_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)

    # 如果提供了 PEFT 适配器路径，则加载
    if peft_adapter_path is not None:
        try:
            from peft import PeftModel
            print(f"Loading PEFT adapter from {peft_adapter_path}")
            model = PeftModel.from_pretrained(model, peft_adapter_path)
            if merge_adapter:
                print("Merging adapter weights...")
                model = model.merge_and_unload()
        except ImportError:
            print("Warning: peft not installed. Install with: pip install peft")
            print("Continuing without PEFT adapter...")

    if fp16 and actual_device == "cuda":
        model = model.half()
    model = model.to(actual_device).eval()
    return processor, model, actual_device

@torch.no_grad()
def encode_paths(paths, processor, model, batch_size=16, use_multiscale=False, device=None):
    """返回 (N, D) 的 L2 归一化向量，直接使用 Transformers。"""
    actual_device = device or next(model.parameters()).device
    feats = []
    for i in range(0, len(paths), batch_size):
        batch_paths = paths[i:i+batch_size]
        images = [Image.open(p).convert("RGB") for p in batch_paths]

        if use_multiscale:
            images_big  = [im.resize((int(im.width*1.5), int(im.height*1.5))) for im in images]
            inp1 = processor(images=images, return_tensors="pt").to(actual_device)
            inp2 = processor(images=images_big, return_tensors="pt").to(actual_device)
            out1 = model(**inp1).last_hidden_state
            out2 = model(**inp2).last_hidden_state
            cls1, cls2 = out1[:,0,:], out2[:,0,:]
            x = cls1 + cls2
        else:
            inputs = processor(images=images, return_tensors="pt").to(actual_device)
            out = model(**inputs).last_hidden_state
            x = out[:, 0, :]  # CLS token 作为全局表征

        x = torch.nn.functional.normalize(x.float(), dim=-1)  # L2 归一化
        feats.append(x.cpu())
    return torch.cat(feats, dim=0).numpy()