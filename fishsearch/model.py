from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

HUB_MODEL = 'google/siglip2-base-patch16-224'
LOCAL_MODEL = Path(__file__).resolve().parent.parent / 'models' / 'siglip2'
MODEL_ID = str(LOCAL_MODEL) if (LOCAL_MODEL / 'model.safetensors').exists() else HUB_MODEL
MAX_LENGTH = 64


def pick_device() -> str:
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def features(out) -> torch.Tensor:
    return out if isinstance(out, torch.Tensor) else out.pooler_output


def tokenize(processor, texts: list[str]) -> dict:
    return processor.tokenizer(
        [t.lower() for t in texts],
        padding='max_length',
        max_length=MAX_LENGTH,
        truncation=True,
        return_tensors='pt',
    )


def load_model(model_id: str = MODEL_ID, adapter: str | Path | None = None, device: str | None = None):
    device = device or pick_device()
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    if adapter and Path(adapter).exists():
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    return model.to(device).eval(), processor


class Encoder:
    def __init__(self, model, processor, device: str | None = None):
        self.model = model
        self.processor = processor
        self.device = device or next(model.parameters()).device.type

    @classmethod
    def load(cls, model_id: str = MODEL_ID, adapter: str | Path | None = None, device: str | None = None):
        model, processor = load_model(model_id, adapter, device)
        return cls(model, processor)

    @torch.no_grad()
    def encode_images(self, images: list, batch_size: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(images), batch_size):
            chunk = [im if isinstance(im, Image.Image) else Image.open(im) for im in images[i:i + batch_size]]
            chunk = [im.convert('RGB') for im in chunk]
            pixels = self.processor.image_processor(chunk, return_tensors='pt')['pixel_values'].to(self.device)
            emb = features(self.model.get_image_features(pixel_values=pixels))
            out.append(torch.nn.functional.normalize(emb.float(), dim=-1).cpu())
        return torch.cat(out).numpy()

    @torch.no_grad()
    def encode_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            tokens = tokenize(self.processor, texts[i:i + batch_size])
            emb = features(self.model.get_text_features(input_ids=tokens['input_ids'].to(self.device)))
            out.append(torch.nn.functional.normalize(emb.float(), dim=-1).cpu())
        return torch.cat(out).numpy()
