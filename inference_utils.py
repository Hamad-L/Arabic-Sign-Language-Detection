import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from model import build_model

IMG_SIZE = 64

_INFER_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


class ARSLPredictor:
    def __init__(self, checkpoint_path: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(checkpoint_path, map_location=self.device)

        self.class_names = ckpt["class_names"]
        self.num_classes = ckpt["num_classes"]

        self.model = build_model(num_classes=self.num_classes, device=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        print(f"[ARSLPredictor] Loaded '{checkpoint_path}' ({self.num_classes} classes) on {self.device}")

    @torch.no_grad()
    def predict(self, bgr_crop: np.ndarray):
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        tensor = _INFER_TRANSFORM(rgb).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = F.softmax(logits, dim=1)
        top_p, top_idx = probs.topk(1, dim=1)
        return self.class_names[top_idx.item()], top_p.item()

    @torch.no_grad()
    def predict_top_k(self, bgr_crop: np.ndarray, k: int = 3):
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        tensor = _INFER_TRANSFORM(rgb).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = F.softmax(logits, dim=1)
        top_p, top_idx = probs.topk(k, dim=1)
        return [(self.class_names[top_idx[0, i].item()], top_p[0, i].item()) for i in range(k)]
