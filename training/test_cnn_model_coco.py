import os
import glob
import torch
from torchvision import transforms
from PIL import Image

from training.train_cnn_model_coco_lightning import CustomCNN

# ---- PATHS ----
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKPOINTS_DIR = os.path.join(PROJECT_ROOT, 'checkpoints')
TEST_DIR = os.path.join(PROJECT_ROOT, 'data', 'coco_dataset', 'val2017')


def find_latest_ckpt(checkpoints_dir: str) -> str:
    candidates = []
    candidates.extend(glob.glob(os.path.join(checkpoints_dir, 'best-*.ckpt')))
    last_ckpt = os.path.join(checkpoints_dir, 'last.ckpt')
    if os.path.exists(last_ckpt):
        candidates.append(last_ckpt)
    candidates.extend(glob.glob(os.path.join(checkpoints_dir, 'epoch=*.ckpt')))
    candidates.extend(glob.glob(os.path.join(checkpoints_dir, 'interrupt-*.ckpt')))
    if not candidates:
        raise FileNotFoundError("No Lightning checkpoints found in 'checkpoints/'. Train the model first.")
    return max(candidates, key=os.path.getctime)


# ---- LOAD MODEL (Lightning) ----
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ckpt_path = find_latest_ckpt(CHECKPOINTS_DIR)
model = CustomCNN.load_from_checkpoint(ckpt_path, map_location=device).to(device)
model.eval()
class_names = getattr(model, 'class_names', None)
if not class_names:
    num_classes = getattr(model.hparams, 'num_classes', getattr(model.fc, 'out_features', 0))
    class_names = [str(i) for i in range(num_classes)]
threshold = getattr(model.hparams, 'threshold', 0.5)


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.sigmoid(logits).squeeze(0).detach().cpu()
        labels = [class_names[i] for i, p in enumerate(probs) if float(p) >= threshold]
    return labels, probs


count = 0
for img_file in os.listdir(TEST_DIR):
    if count >= 20:
        break
    if img_file.lower().endswith((".jpg", ".png", ".jpeg")):
        img_path = os.path.join(TEST_DIR, img_file)
        preds, scores = predict_image(img_path)
        print(f"{img_file} -> {preds} with {scores}")
        count += 1
