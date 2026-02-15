import torch
import torch.nn.functional as F
import cv2
import numpy as np
import sys
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk

# ADD DATASET PATH (SCRIPT MODE)

DATASET_PATH = "Dataset"
sys.path.append(DATASET_PATH)

from Dataset.network import Network

# CONFIGURATION

WEIGHT_PATH = "Chemouflaged_Object_Detection.pth"
INPUT_SIZE = 352
THRESHOLD = 0.4

device = torch.device("cpu")

# LOAD MODEL

print("🔄 Loading model...")
model = Network(channel=32, imagenet_pretrained=False)
checkpoint = torch.load(WEIGHT_PATH, map_location=device, weights_only=True)
model.load_state_dict(checkpoint)
model.to(device)
model.eval()
print("✅ Model Loaded Successfully")


# INFERENCE FUNCTION

def run_inference(image_path):
    orig_img = cv2.imread(image_path)
    if orig_img is None:
        return None

    orig_h, orig_w = orig_img.shape[:2]

    img_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (INPUT_SIZE, INPUT_SIZE))

    img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).unsqueeze(0).float()
    img_tensor = img_tensor / 255.0
    img_tensor = img_tensor.to(device)

    with torch.no_grad():
        S_g_pred, _, _, _ = model(img_tensor)

    pred = torch.sigmoid(S_g_pred)
    pred = F.interpolate(pred, size=(orig_h, orig_w),
                         mode='bilinear', align_corners=False)

    pred = pred.squeeze().cpu().numpy()
    mask = (pred > THRESHOLD).astype(np.uint8) * 255

    heatmap = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(orig_img, 0.6, heatmap, 0.4, 0)

    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    return overlay_rgb


# GUI APPLICATION

class CamouflageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Camouflage Detection System")
        self.root.geometry("900x700")
        self.root.configure(bg="#1e1e1e")

        # Title
        self.title_label = tk.Label(
            root,
            text="Camouflage Detection",
            font=("Arial", 20, "bold"),
            bg="#1e1e1e",
            fg="white"
        )
        self.title_label.pack(pady=10)

        # Image Display Area
        self.image_label = tk.Label(root, bg="#1e1e1e")
        self.image_label.pack(pady=10)

        # Buttons Frame
        button_frame = tk.Frame(root, bg="#1e1e1e")
        button_frame.pack(pady=20)

        # Load Button
        self.load_btn = tk.Button(
            button_frame,
            text="Load Image",
            font=("Arial", 12),
            width=15,
            command=self.load_image,
            bg="#4CAF50",
            fg="white"
        )
        self.load_btn.grid(row=0, column=0, padx=10)

        # Clear Button
        self.clear_btn = tk.Button(
            button_frame,
            text="Clear",
            font=("Arial", 12),
            width=15,
            command=self.clear_image,
            bg="#f39c12",
            fg="white"
        )
        self.clear_btn.grid(row=0, column=1, padx=10)

        # Exit Button
        self.exit_btn = tk.Button(
            button_frame,
            text="Exit",
            font=("Arial", 12),
            width=15,
            command=root.quit,
            bg="#e74c3c",
            fg="white"
        )
        self.exit_btn.grid(row=0, column=2, padx=10)

        self.current_image = None

    def load_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp")]
        )

        if file_path:
            print("🚀 Running inference...")
            result = run_inference(file_path)

            if result is not None:
                img = Image.fromarray(result)

                # Resize for display
                img.thumbnail((800, 500))

                self.current_image = ImageTk.PhotoImage(img)
                self.image_label.config(image=self.current_image)

                print("🔥 Detection Complete")

    def clear_image(self):
        self.image_label.config(image="")
        self.current_image = None
        print("🧹 Cleared")


# RUN APPLICATION

root = tk.Tk()
app = CamouflageApp(root)
root.mainloop()
