# BİLGE-9B Turkish MMLU Exam Solver | Türkçe Sınav Çözücü

[![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-Bilge--9B--Turkish--MMLU--Sinav--LoRA-0284C7?logo=huggingface)](https://huggingface.co/EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA)
[![Base Model](https://img.shields.io/badge/Base%20Model-BILGEM--AI%2FBilge--9B--base-0369A1)](https://huggingface.co/BILGEM-AI/Bilge-9B-base)
[![Dataset](https://img.shields.io/badge/Dataset-alibayram%2Fturkish__mmlu-0EA5E9)](https://huggingface.co/datasets/alibayram/turkish_mmlu)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC--BY--NC--4.0-lightgrey)](https://creativecommons.org/licenses/by-nc/4.0/)

> **Developer / Geliştirici:** [EngineerEren](https://huggingface.co/EngineerEren)  
> **Language / Dil:** English | [Türkçe](#türkçe-dokümantasyon)

---

## English Documentation

### Overview

This repository delivers a FastAPI REST backend and a bespoke HTML/CSS/JavaScript web application for **`EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA`**, a QLoRA fine-tuned adapter built on top of **`BILGEM-AI/Bilge-9B-base`** for Turkish multiple-choice academic question answering.

### Key Features

- **FastAPI + Custom Static Frontend:** Single-command server (`uvicorn app:app --reload`) serving both the REST API and the institutional ice-blue web interface from `static/`.
- **Unsloth & PEFT Inference Pipeline:** Prioritizes `unsloth.FastLanguageModel` (4-bit) on CUDA GPUs and automatically falls back to `transformers` + `peft` when needed.
- **Safe CPU / No-GPU Fallback:** Wrapped in `try-except` hardware checks; on CPU-only devices, `POST /api/solve` returns realistic Demo / Preview responses and prompt previews without crashing.
- **Flexible Question Input & Drag-and-Drop Upload:** Paste questions with `A`–`E` options into a single text area or drag-and-drop `.txt` / `.json` question files (`POST /api/upload`, including multi-question JSON navigation).
- **Batch Benchmark & Scoring Mode (`POST /api/benchmark`):** Upload a JSON exam set with an answer key (`answer` / `dogru_cevap`) or load the built-in 20-question Turkish History test (`sample_tarih_20.json`) to compute accuracy (%), correct/wrong counts, average latency, and a per-question comparison table.
- **One-Click Turkish Exam Examples:** Includes curated Turkish multiple-choice questions across History, Mathematics, Literature, and Physics (`GET /api/examples`).

### API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Serves the custom web frontend (`static/index.html`) |
| `GET` | `/api/health` | Returns hardware mode (`live` / `demo`), backend, and model metadata |
| `GET` | `/api/examples` | Returns ready-to-test Turkish multiple-choice exam questions |
| `GET` | `/api/benchmark/sample` | Returns the 20-question Turkish History benchmark (`sample_tarih_20.json`) |
| `POST` | `/api/upload` | Parses uploaded `.txt` or `.json` question files |
| `POST` | `/api/solve` | Runs single-question inference (or Demo preview when no CUDA GPU is available) |
| `POST` | `/api/benchmark` | Evaluates a multi-question JSON test set and returns accuracy metrics & row analysis |

### Model Architecture & Fine-Tuning Details

| Property | Specification |
|---|---|
| **LoRA Adapter** | [`EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA`](https://huggingface.co/EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA) |
| **Base Model** | [`BILGEM-AI/Bilge-9B-base`](https://huggingface.co/BILGEM-AI/Bilge-9B-base) (`Qwen3ForCausalLM`, ~9B parameters) |
| **Dataset** | [`alibayram/turkish_mmlu`](https://huggingface.co/datasets/alibayram/turkish_mmlu) |
| **Fine-Tuning Method** | QLoRA (4-bit quantization) |
| **LoRA Config** | `r = 16`, `lora_alpha = 16`, `lora_dropout = 0` |
| **Target Modules** | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| **Training Scale** | 1,200 training samples, 150 steps (NVIDIA Tesla T4 15 GB) |
| **Framework** | Unsloth / PEFT |
| **License** | `CC-BY-NC-4.0` |

### Installation & Running

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/bilge-9b-sinav-cozucu.git
   cd bilge-9b-sinav-cozucu
   ```

2. **Install dependencies:**
   - Full GPU inference setup:
     ```bash
     pip install -r requirements.txt
     ```
   - Lightweight UI / Demo testing without GPU libraries:
     ```bash
     pip install fastapi uvicorn[standard] python-multipart
     ```

3. **Start the FastAPI server:**
   ```bash
   uvicorn app:app --reload
   ```
   Open `http://127.0.0.1:8000` in your browser (interactive API docs are available at `http://127.0.0.1:8000/docs`).

### Repository Structure

```text
bilge-9b-sinav-cozucu/
├── app.py                                   # FastAPI REST API + safe Unsloth/PEFT loader
├── sample_tarih_20.json                     # 20-question Turkish History benchmark set (KPSS/AYT)
├── static/
│   ├── index.html                           # Minimal two-tab corporate HTML layout
│   ├── styles.css                           # Ice-blue theme & high-contrast typography
│   └── app.js                               # Frontend API client & benchmark table renderer
├── bilge_9b_turkish_mmlu_finetune.ipynb     # QLoRA fine-tuning & Hugging Face upload notebook
├── requirements.txt                         # Python dependencies
├── README.md                                # Bilingual documentation (EN / TR)
└── .gitignore                               # Secret, cache, and environment exclusions
```

---

## Türkçe Dokümantasyon

### Genel Bakış

Bu depo, TÜBİTAK BİLGEM tarafından geliştirilen **`BILGEM-AI/Bilge-9B-base`** temel modeli üzerine **`alibayram/turkish_mmlu`** veri setiyle QLoRA ince ayarı yapılmış **`EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA`** modeli için **FastAPI** tabanlı REST API ve özel tasarım **HTML / CSS / JavaScript** web uygulamasını içerir.

### Öne Çıkan Özellikler

- **FastAPI + Özel Web Ön Yüzü:** Tek komutla (`uvicorn app:app --reload`) hem REST API'yi hem de `static/` klasöründeki kurumsal buz mavisi arayüzü sunar.
- **Unsloth ve PEFT Desteği:** CUDA GPU bulunan ortamlarda öncelikli olarak `Unsloth` (4-bit) ile modeli yükler; gerekirse `Transformers + PEFT` yoluna otomatik geçiş yapar.
- **Güvenli GPU Olmayan Ortam Desteği:** CUDA ekran kartı olmayan cihazlarda `POST /api/solve` uç noktası güvenli **Demo / Önizleme** modunda gerçekçi yanıt ve istem önizlemesi döndürür.
- **Sürükle-Bırak Dosya Yükleme ve Tek Alandan Giriş:** Şıklı soruyu doğrudan yapıştırabilir veya `.txt` / `.json` soru dosyalarını sürükleyip bırakabilirsiniz (`POST /api/upload`).
- **Toplu Test ve Skor Analizi (Benchmark):** Cevap anahtarlı `.json` test seti yükleyebilir veya hazır **20 Soruluk Örnek Tarih Testi** (`sample_tarih_20.json`) ile başarı oranını (%), doğru/yanlış sayılarını, ortalama yanıt süresini ve soru bazlı Doğru/Yanlış tablosunu ölçebilirsiniz (`POST /api/benchmark`).
- **Tek Tıkla Hazır Türkçe Sınav Örnekleri:** Tarih, Matematik, Edebiyat ve Fizik alanlarından hazır örnek soruları tek tıkla editöre aktarır.

### Kurulum ve Çalıştırma

1. **Depoyu klonlayın:**
   ```bash
   git clone https://github.com/<kullanici-adiniz>/bilge-9b-sinav-cozucu.git
   cd bilge-9b-sinav-cozucu
   ```

2. **Bağımlılıkları kurun:**
   - Tam GPU çıkarımı için:
     ```bash
     pip install -r requirements.txt
     ```
   - GPU kütüphaneleri olmadan yalnızca arayüz ve Demo testi için:
     ```bash
     pip install fastapi uvicorn[standard] python-multipart
     ```

3. **Sunucuyu başlatın:**
   ```bash
   uvicorn app:app --reload
   ```
   Tarayıcıdan `http://127.0.0.1:8000` adresini açabilirsiniz (Swagger API dokümantasyonu: `http://127.0.0.1:8000/docs`).

### Güvenlik Notu

Eğitim defterlerini (`.ipynb`) paylaşmadan önce `hf_...` biçimindeki Hugging Face token'larını kaldırıp `"YOUR_HF_TOKEN"` veya ortam değişkeni (`os.getenv("HF_TOKEN")`) kullanın.

---

### Acknowledgements / Teşekkür

- **Developer / Geliştirici:** [EngineerEren](https://huggingface.co/EngineerEren)
- **Base Model:** [BILGEM-AI/Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base)
- **Dataset:** [alibayram/turkish_mmlu](https://huggingface.co/datasets/alibayram/turkish_mmlu)
