# 🪖 Camouflage Object Detection System using Deep Learning

This project is a Deep Learning–based Camouflage Object Detection System that detects objects hidden in complex backgrounds. It uses the SINet-V2 architecture with a Res2Net backbone to generate accurate segmentation masks and visualize the detection using heatmap overlays.

The system includes a user-friendly GUI that allows users to load images and detect camouflaged objects easily.

---

## 🚀 Features

• Detect camouflaged objects in images  
• Heatmap visualization overlay  
• User-friendly GUI interface  
• High-accuracy deep learning model  
• Works on CPU (no GPU required)  
• Clean and modular code structure  

---

## 🧠 Architecture

This project uses the SINet-V2 architecture with Res2Net-50 backbone.

Architecture Flow:

Input Image  
→ Res2Net Backbone (Feature Extraction)  
→ Receptive Field Blocks (RFB)  
→ Neighbor Connection Decoder (NCD)  
→ Group-Reversal Attention (GRA)  
→ Reverse Attention Stages  
→ Segmentation Mask Output  
→ Heatmap Overlay Result  

---

## 📊 Dataset Used

This model was trained using the COD10K dataset, a large-scale dataset specifically designed for camouflaged object detection.

Dataset Details:

• Dataset Name: COD10K (Camouflaged Object Detection Dataset)  
• Total Images: 10,000+  
• Contains camouflaged animals and objects in complex natural environments  
• Provides pixel-level ground truth segmentation masks  

Download Dataset from Kaggle:

https://www.kaggle.com/datasets/ivanomelchenkoim11/cod10k-dataset

Official Paper:
https://arxiv.org/abs/2102.10274

---

## 📂 Project Structure

Chemouflaged_Object_Detection/
│
├── Dataset/
│ ├── init.py
│ ├── network.py
│ ├── res2net.py
│ └── camouflage_model.pth (download separately)
│
├── Inference_GUI.py
│
├── requirements.txt
│
├── README.md
│
└── sample_images/

---

## 📥 Download Model Weights

Due to GitHub file size limits, download the trained model from Google Drive:

👉 https://drive.google.com/file/d/1ogD3K1KQiybhXJNShKQIRfXwMG14Es1v/view?usp=drive_link

After downloading, place the file inside:

Dataset/


Final structure:



Dataset/
├── init.py
├── network.py
├── res2net.py
└── camouflage_model.pth

---

## ⚙ Installation

Step 1: Clone repository

git clone https://github.com/Deba-0075/Chemouflaged_Object_Detection

cd Chemouflaged_Object_Detection


Step 2: Install requirements



pip install -r requirements.txt


---

## ▶ Run the Project

Run the GUI application:



python Inference_GUI.py


Then:

• Click "Load Image"  
• Select an image  
• View camouflage detection result  

---

## 🛠 Technologies Used

• Python  
• PyTorch  
• OpenCV  
• NumPy  
• Tkinter  
• Deep Learning  

---

## 📊 Applications

• Military surveillance  
• Wildlife monitoring  
• Object detection research  
• Computer vision applications  

---

## 👨‍💻 Author

Debabrata Sahu  
B.Tech Computer Science Engineering  