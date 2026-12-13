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

This repository provides a clean, production-ready Gradio web interface and project structure for **`EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA`**, a QLoRA fine-tuned adapter built on top of **`BILGEM-AI/Bilge-9B-base`** for Turkish multiple-choice academic question answering.

### Key Features

- **Unsloth & PEFT Inference Pipeline:** Prioritizes `unsloth.FastLanguageModel` (4-bit) on CUDA GPUs and automatically falls back to `transformers` + `peft` when needed.
- **Safe CPU / No-GPU Fallback:** Wrapped in `try-except` hardware checks so the Gradio interface launches cleanly on CPU-only devices in a safe **Demo / Preview** mode without crashing.
- **Flexible Question Input:** Paste a question with options (`A`–`E`) directly into a single text box, or upload `.txt` / `.json` question files.
- **One-Click Turkish Exam Examples:** Includes ready-to-test Turkish multiple-choice questions across History, Mathematics, Literature, and Physics.
- **Minimal Ice-Blue UI:** Clean, high-contrast Gradio theme (`#D8F1FB` background, `#FFFFFF` cards, `#0284C7` accents).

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

2. **Create a virtual environment (recommended) and install dependencies:**
   ```bash
   python -m venv .venv
   # Linux / macOS:
   source .venv/bin/activate
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1

   pip install -r requirements.txt
   ```
   > **Note:** `unsloth` and `bitsandbytes` require a CUDA-compatible NVIDIA GPU for 4-bit inference. On CPU-only machines, `gradio` alone is sufficient to launch and test the web UI in Demo mode.

3. **Launch the web interface:**
   ```bash
   python app.py
   ```
   The app opens at `http://127.0.0.1:7860` by default (configurable via `GRADIO_SERVER_NAME` and `GRADIO_SERVER_PORT`).

### Supported File Formats (`.txt` / `.json`)

- **`.txt`:** Plain text containing the question and options (`A)`, `B)`, `C)`, `D)`, `E)`).
- **`.json`:** Accepts a question object or a list of objects, for example:
  ```json
  {
    "question": "Türkiye'nin başkenti neresidir?",
    "choices": ["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya"]
  }
  ```

### Repository Structure

```text
bilge-9b-sinav-cozucu/
├── app.py                                   # Gradio web interface & safe Unsloth/PEFT loader
├── bilge_9b_turkish_mmlu_finetune.ipynb     # QLoRA fine-tuning & Hugging Face upload notebook
├── requirements.txt                         # Python dependencies
├── README.md                                # Bilingual documentation (EN / TR)
└── .gitignore                               # Secret, cache, and environment exclusions
```

---

## Türkçe Dokümantasyon

### Genel Bakış

Bu depo, TÜBİTAK BİLGEM tarafından geliştirilen **`BILGEM-AI/Bilge-9B-base`** temel modeli üzerine **`alibayram/turkish_mmlu`** veri setiyle QLoRA ince ayarı yapılmış **`EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA`** modelinin modern ve sade web arayüzünü içerir.

### Öne Çıkan Özellikler

- **Unsloth ve PEFT Desteği:** CUDA GPU bulunan ortamlarda öncelikli olarak `Unsloth` (4-bit) ile modeli yükler; gerekirse `Transformers + PEFT` yoluna otomatik geçiş yapar.
- **Güvenli GPU Olmayan Ortam Desteği (`try-except`):** CUDA ekran kartı olmayan cihazlarda uygulama çökmeden güvenli **Demo / Önizleme** modunda açılır; arayüz, dosya yükleme ve istem (prompt) biçimlendirme test edilebilir.
- **Esnek Soru Girişi:** Soruyu şıklarıyla birlikte tek metin kutusuna yapıştırabilir veya `.txt` / `.json` formatında soru dosyası yükleyebilirsiniz.
- **Tek Tıkla Hazır Örnekler:** Tarih, Matematik, Edebiyat ve Fizik alanlarından hazır Türkçe çoktan seçmeli sınav soruları içerir.
- **Buz Mavisi Sade Tasarım:** `#D8F1FB` arka plan, `#FFFFFF` kartlar, `#0284C7` vurgular ve yüksek kontrastlı koyu metinlerle okunaklı bir arayüz sunar.

### Model Mimarisi ve Eğitim Özeti

| Özellik | Değer |
|---|---|
| **LoRA Modeli** | [`EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA`](https://huggingface.co/EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA) |
| **Temel Model** | [`BILGEM-AI/Bilge-9B-base`](https://huggingface.co/BILGEM-AI/Bilge-9B-base) (`Qwen3ForCausalLM`, ~9B parametre) |
| **Veri Seti** | [`alibayram/turkish_mmlu`](https://huggingface.co/datasets/alibayram/turkish_mmlu) |
| **Yöntem** | QLoRA (4-bit kuantizasyon) |
| **LoRA Parametreleri** | `r = 16`, `lora_alpha = 16`, `lora_dropout = 0` |
| **Hedef Modüller** | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| **Eğitim Ölçeği** | 1.200 eğitim örneği, 150 adım (NVIDIA Tesla T4 15 GB) |
| **Çatı (Framework)** | Unsloth / PEFT |
| **Lisans** | `CC-BY-NC-4.0` |

### Kurulum ve Çalıştırma

1. **Depoyu klonlayın:**
   ```bash
   git clone https://github.com/<kullanici-adiniz>/bilge-9b-sinav-cozucu.git
   cd bilge-9b-sinav-cozucu
   ```

2. **Sanal ortam oluşturun ve bağımlılıkları kurun:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```
   > **Not:** `unsloth` ve `bitsandbytes` ile canlı 4-bit model çıkarımı için CUDA destekli NVIDIA GPU gerekir. GPU olmayan bilgisayarlarda yalnızca `gradio` kurulu olsa bile arayüz Demo modunda sorunsuz açılır.

3. **Web arayüzünü başlatın:**
   ```bash
   python app.py
   ```
   Arayüz varsayılan olarak `http://127.0.0.1:7860` adresinde açılır.

### Güvenlik Notu

Eğitim veya test defterlerinizi (`.ipynb`) GitHub'a yüklemeden önce `hf_...` biçimindeki Hugging Face erişim anahtarlarını mutlaka kaldırıp `"YOUR_HF_TOKEN"` veya ortam değişkeni (`os.getenv("HF_TOKEN")`) ile değiştirin.

---

### Acknowledgements / Teşekkür

- **Developer / Geliştirici:** [EngineerEren](https://huggingface.co/EngineerEren)
- **Base Model:** [BILGEM-AI/Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base)
- **Dataset:** [alibayram/turkish_mmlu](https://huggingface.co/datasets/alibayram/turkish_mmlu)
