from fastapi import FastAPI, UploadFile
from PIL import Image
import torch
import torchvision.transforms as T
from model import AgriVisionNet
import io

app = FastAPI()

device = "cuda" if torch.cuda.is_available() else "cpu"
model = AgriVisionNet().to(device)
model.load_state_dict(torch.load("agrivision_model.pth", map_location=device))
model.eval()

tfms = T.Compose([
    T.Resize((224,224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406],
                std=[0.229,0.224,0.225])
])

PHASES = ["Phase 1", "Phase 2", "Phase 3", "Phase 4"]

@app.post("/analyze")
async def analyze(image: UploadFile):
    img = Image.open(io.BytesIO(await image.read())).convert("RGB")
    img = tfms(img).unsqueeze(0).to(device)

    with torch.no_grad():
        phase_logits, health_logits = model(img)

        phase_idx = phase_logits.argmax().item()
        health_prob = torch.sigmoid(health_logits).item()

    return {
        "stage": PHASES[phase_idx],
        "is_ripped": True if phase_idx >= 2 else False,
        "health_score": int((1 - health_prob) * 100)
    }
