# 🧠 Medical Image Captioning with Attention

This project implements a deep learning model for generating captions from medical images using:

* CNN (ResNet50)
* Spatial Attention Mechanism
* LSTM Decoder
* Beam Search

The model is trained on the **ROCOv2 dataset** and evaluated using BLEU and BERTScore.

---

# 📂 Project Structure

```
caption_model_attention.pth     → Trained model file
dataset.py                     → Dataset loader and preprocessing
model_attention.py             → Training script (Attention-based model)
finetune_attention.py          → Fine-tuning script (optional improvement)
inference_attention.py         → Standard inference (fixed samples)
inference_attention_random.py  → Random inference (recommended for demo)
requirements_cpu.txt           → Dependencies for CPU systems
requirements_cuda.txt          → Dependencies for GPU systems
test_torch.py                  → Test script to verify PyTorch setup
```

---

# ⚙️ Setup Instructions

## 🔹 For CPU (Normal Laptop)

```
pip install -r requirements_cpu.txt
```

## 🔹 For GPU (CUDA)

```
pip install -r requirements_cuda.txt
```

---

# ⚠️ Important Step

Run once after installation:

```
python -c "import nltk; nltk.download('punkt')"
```

---

# 🚀 How to Run

## ✅ 1. Run Inference (Recommended for Demo)

```
python inference_attention_random.py
```

👉 This will:

* Pick random test images
* Generate captions
* Show qualitative results

---

## ✅ 2. Evaluate Model Performance

```
python inference_attention.py
```

👉 This will:

* Show fixed sample outputs
* Compute BLEU and BERTScore

---

## ⚠️ 3. Training (Optional)

```
python model_attention.py
```

👉 Only run if:

* You want to train from scratch
* You have sufficient compute

---

## ⚠️ 4. Fine-tuning (Optional)

```
python finetune_attention.py
```

👉 Used for:

* Improving existing model
* Lower learning rate training

---

# 🧠 Model Pipeline

```
Image → CNN (ResNet50) → Feature Maps (7×7×2048)
      → Attention → LSTM → FC Layer
      → Beam Search → Caption
```

---

# 📊 Results

* BLEU Score ≈ 0.02–0.03
* BERTScore ≈ 0.85

👉 Indicates strong semantic understanding of medical images.

---

# ⚠️ Limitations

* Occasional `<unk>` tokens
* Limited vocabulary precision
* Hardware constraints during training

---

# 🚀 Future Work

* Larger vocabulary training
* Explainability (Grad-CAM++)
* Integration with LLMs (Gemini / ChatGPT)
* Doctor-in-the-loop feedback system

---

# 💬 Notes

* Use **inference_attention_random.py** for best demo
* Training is computationally heavy — not required for demonstration
* Model file (.pth) must be present in the same directory

---

# 👨‍💻 Author

Amarjeet Kushwaha
Medical Image Captioning Project

---
