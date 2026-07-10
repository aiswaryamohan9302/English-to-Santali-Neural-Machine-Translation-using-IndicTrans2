# English–Santali Neural Machine Translation using IndicTrans2

## 📖 Overview

This project presents an **English–Santali Neural Machine Translation (NMT)** system developed using the **IndicTrans2 English-to-Indic Distilled 200M** transformer model.

The primary objective of this work is to improve machine translation for **Santali (Ol Chiki script)**, a low-resource tribal language spoken in India. To overcome the scarcity of parallel bilingual data, multiple publicly available datasets were collected, cleaned, merged, and augmented using **web scraping** and **back translation**.

The final model was fine-tuned on the prepared corpus and evaluated using multiple automatic evaluation metrics.

---

## 🚀 Features

- English → Santali (Ol Chiki) Translation
- Fine-tuned IndicTrans2 model
- Parallel corpus creation
- Data preprocessing and cleaning
- Data augmentation using web scraping and back translation
- Hyperparameter optimization
- Comprehensive evaluation

---

## 🏗️ Model

**Base Model**

- AI4Bharat IndicTrans2 English-to-Indic Distilled 200M

**Fine-tuned Model**

- English → Santali (Ol Chiki)

---

## 📂 Dataset

The dataset was created by combining data from multiple publicly available resources.

### Sources

- IndicCorp V2
- Tatoeba
- IndicVoices
- Wikipedia
- StoryWeaver
- Back-translated corpus

After preprocessing and augmentation, the final dataset contained approximately:

**72,977 English–Santali parallel sentence pairs**

---

## ⚙️ Data Preprocessing

The following preprocessing steps were performed:

- Remove duplicate sentence pairs
- Remove empty values
- Remove invalid sentences
- Normalize text
- Merge multiple datasets
- Train–Validation–Test split

---

## 🧠 Training

The model was fine-tuned using Hugging Face Transformers.

Training includes:

- Mixed Precision (FP16)
- Learning Rate Scheduler
- Gradient Scaling
- Beam Search
- Hyperparameter Tuning

---

## 📊 Evaluation Metrics

The model was evaluated using:

- Document-Level BLEU
- Sentence-Level BLEU
- Document-Level ChrF
- Sentence-Level ChrF
- Cosine Similarity

---

## 📈 Results

### Internal Test Dataset

| Metric | Score |
|---------|------:|
| Document BLEU | **62.92** |

### External Test Dataset

| Metric | Score |
|---------|------:|
| Document BLEU | **10.20** |
| Average Sentence BLEU | **9.73** |
| Document ChrF | **42.39** |
| Average Sentence ChrF | **41.92** |
| Average Cosine Similarity | **0.993** |

---

## 🛠️ Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- SentencePiece
- SacreBLEU
- Pandas
- NumPy
- Kaggle

---

## 💻 Model Inference

```python
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(
    "YOUR_HUGGINGFACE_MODEL_NAME",
    trust_remote_code=True
)

model = AutoModelForSeq2SeqLM.from_pretrained(
    "YOUR_HUGGINGFACE_MODEL_NAME",
    trust_remote_code=True
)

model.to(device)
model.eval()

sentence = "How are you?"

text = "eng_Latn sat_Olck " + sentence

inputs = tokenizer(
    text,
    return_tensors="pt"
).to(device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        num_beams=4,
        max_length=128
    )

translation = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)

print(translation)
```

---

## 🔮 Future Work

- Expand the English–Santali parallel corpus.
- Improve domain-specific translation.
- Explore larger multilingual transformer models.
- Perform human evaluation.
- Develop a web/mobile translation application.

---

## 🙏 Acknowledgements

This work was carried out as part of the **M.Tech Project in Data Science and Artificial Intelligence**.

The project utilizes open-source resources provided by:

- AI4Bharat
- Hugging Face
- Kaggle
- PyTorch Community

---

## 📜 License

This project is intended for **research and educational purposes**.

---

## 👤 Author

**Aiswarya Mohan**

M.Tech – Data Science and Artificial Intelligence

English–Santali Neural Machine Translation using IndicTrans2

2026
