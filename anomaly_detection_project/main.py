

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
import torch
from PIL import Image
import tifffile as tiff
import albumentations as A
from albumentations.pytorch import ToTensorV2
import io
from model import *
import cv2
from PIL import Image
import io
import base64


app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # ou ['http://127.0.0.1:5500'] si tu utilises VSCode Live Server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def generate_heatmap(original_tensor, reconstructed_tensor):
    """
    Génère original, reconstruction et heatmap (base64)
    Compatible grayscale, RGB et RGBD.
    """
    if original_tensor.dim() == 4:
        original_tensor = original_tensor[0]
    if reconstructed_tensor.dim() == 4:
        reconstructed_tensor = reconstructed_tensor[0]

    # Convertir en numpy [H,W,C]
    orig = original_tensor.cpu().permute(1, 2, 0).numpy()
    recon = reconstructed_tensor.cpu().permute(1, 2, 0).numpy()

    # Choisir la partie affichable (1 canal -> gray, >=3 canaux -> RGB)
    if orig.shape[2] == 1:  # grayscale
        orig_disp = np.squeeze(orig)  # [H,W]
        recon_disp = np.squeeze(recon)
        cmap = "gray"
    else:  # RGB ou RGBD -> garder seulement 3 premiers canaux
        orig_disp = orig[:, :, :3]
        recon_disp = recon[:, :, :3]
        cmap = None

    # Différence absolue + normalisation
    diff = np.abs(orig - recon)
    diff_gray = diff.mean(axis=-1)  # moyenne sur les canaux
    diff_norm = (diff_gray - diff_gray.min()) / (diff_gray.max() - diff_gray.min() + 1e-8)
    diff_uint8 = (diff_norm * 255).astype(np.uint8)

    # Heatmap (style matplotlib jet)
    heatmap_color = cv2.applyColorMap(diff_uint8, cv2.COLORMAP_HOT)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    def to_base64(img_array):
        # si grayscale => expand pour PIL
        if img_array.ndim == 2:
            pil_img = Image.fromarray((img_array * 255).astype(np.uint8) if img_array.max() <= 1 else img_array.astype(np.uint8))
        else:
            if img_array.max() <= 1.0:
                img_array = (img_array * 255).astype(np.uint8)
            else:
                img_array = img_array.astype(np.uint8)
            pil_img = Image.fromarray(img_array)
        buffer = io.BytesIO()
        pil_img.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode()

    return {
        "original": to_base64(orig_disp),
        "reconstruction": to_base64(recon_disp),
        "heatmap": to_base64(heatmap_color)
    }



# Transformation Albumentations
val_transforms = A.Compose([
    A.Resize(224, 224),
    ToTensorV2()
])

# --- Fonctions de préprocessing ---
def preprocess_rgb(rgb_bytes, transform=val_transforms):
    rgb = np.array(Image.open(rgb_bytes).convert("RGB")) / 255.0  # H×W×3
    if transform:
        augmented = transform(image=rgb)
        tensor = augmented["image"]
    else:
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float()
    return tensor.unsqueeze(0)

def preprocess_grayscale(rgb_bytes, transform=val_transforms):
    grayscale = np.array(Image.open(rgb_bytes).convert("L")) / 255.0  # H×W
    grayscale = np.expand_dims(grayscale, axis=-1)
    if transform:
        augmented = transform(image=grayscale)
        tensor = augmented["image"]
    else:
        tensor = torch.from_numpy(grayscale).permute(2,0,1).float()
    return tensor.unsqueeze(0)

def preprocess_rgbd(rgb_bytes, depth_bytes, transform=val_transforms):
    rgb = np.array(Image.open(rgb_bytes).convert("RGB")) / 255.0
    depth = tiff.imread(depth_bytes).astype(np.float32)
    if depth.ndim == 2:
        depth = np.expand_dims(depth, axis=2)
    
    # Normalisation canal par canal
    for c in range(depth.shape[2]):
        channel = depth[:,:,c]
        if channel.max() > channel.min():
            depth[:,:,c] = (channel - channel.min()) / (channel.max() - channel.min())
    
    rgbd = np.concatenate([rgb, depth], axis=2)  # H×W×6
    if transform:
        augmented = transform(image=rgbd)
        tensor = augmented["image"]
    else:
        tensor = torch.from_numpy(rgbd.transpose(2,0,1)).float()
    
    return tensor.unsqueeze(0)

# --- Endpoint ---
@app.post("/predict/")
async def predict(
    mode: str = Form(..., description="rgb | rgbd | grayscale"),
    inference_type: str = Form(..., description="2d | 3d | rgbd"),
    rgb: UploadFile = File(..., description="Image RGB obligatoire"),
    depth: UploadFile = File(None, description="Image depth (si mode=rgbd)")
):
    if mode == "rgbd" and depth is None:
        return JSONResponse({"error": "Depth manquant en mode RGBD"}, status_code=400)
    
    # Lecture des fichiers en mémoire
    rgb_bytes = await rgb.read()
    depth_bytes = await depth.read() if depth else None
    
    # Préprocessing et chargement du modèle
    if mode == "rgb":
        tensor = preprocess_rgb(io.BytesIO(rgb_bytes))
        model = ConvAutoencoderRGB()
        model.load_state_dict(torch.load(
            "C:/Users/MSI/OneDrive/Desktop/anomaly_detection_project/models/ConvAutoencoderRGB.pth",
            map_location="cpu"
        ))
    elif mode == "grayscale":
        tensor = preprocess_grayscale(io.BytesIO(rgb_bytes))
        model = ConvAutoencoder()
        model.load_state_dict(torch.load(
            "C:/Users/MSI/OneDrive/Desktop/anomaly_detection_project/models/ConvAutoencoder.pth",
            map_location="cpu"
        ))
    elif mode == "rgbd":
        tensor = preprocess_rgbd(io.BytesIO(rgb_bytes), io.BytesIO(depth_bytes))
        model = ConvAutoencoderRGBD()
        model.load_state_dict(torch.load(
            "C:/Users/MSI/OneDrive/Desktop/anomaly_detection_project/models/ConvAutoencoderRGBD.pth",
            map_location="cpu"
        ))
    else:
        return JSONResponse({"error": "Mode inconnu"}, status_code=400)
    
    # Inference
    model.eval()
    with torch.no_grad():
        output = model(tensor.float())
        print("resultat obtenu")
    
    # Génération heatmap
    results = generate_heatmap(tensor, output)
    
    return {
        "status": "ok",
        "mode": mode,
        "inference_type": inference_type,
        "rgb_filename": rgb.filename,
        "depth_filename": depth.filename if depth else None,
        "result": results
    }

# --- Lancement du serveur ---
if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
