<div align="center">

# BİLGE-9B Türkçe Sınav Çözücü & Benchmark

**[`BILGEM-AI/Bilge-9B-base`](https://huggingface.co/BILGEM-AI/Bilge-9B-base) üzerine [`alibayram/turkish_mmlu`](https://huggingface.co/datasets/alibayram/turkish_mmlu) ile QLoRA eğitilmiş akıllı Türkçe sınav çözüm ve optik değerlendirme platformu.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/merenaydin23/bilge-9b-sinav-cozucu/blob/main/colab_run.ipynb)
[![Hugging Face LoRA](https://img.shields.io/badge/🤗%20Model-Bilge--9B--Turkish--MMLU--Sinav--LoRA-0284C7?style=flat-square)](https://huggingface.co/EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA)
[![Base Model](https://img.shields.io/badge/Base-BILGEM--AI%2FBilge--9B--base-0369A1?style=flat-square)](https://huggingface.co/BILGEM-AI/Bilge-9B-base)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](http://127.0.0.1:8000/docs)
[![License](https://img.shields.io/badge/License-CC--BY--NC--4.0-64748B?style=flat-square)](https://creativecommons.org/licenses/by-nc/4.0/)

<p>
  <a href="#-30-saniyede-başlat">Hızlı Başlat</a> •
  <a href="#-neler-yapabilirsin">Özellikler</a> •
  <a href="#-model-özeti">Model</a> •
  <a href="#-english-summary">English</a>
</p>

</div>

---

## ⚡ 30 Saniyede Başlat

> **Bilgisayarında güçlü GPU yoksa bile sorun değil.** Aşağıdaki iki yoldan birini seç:

### 1️⃣ Sıfır Kurulum — Google Colab (Ücretsiz T4 GPU)

1. Yukarıdaki **Open in Colab** butonuna tıkla.
2. Menüden **Runtime → Change runtime type → T4 GPU** seç.
3. [`colab_run.ipynb`](colab_run.ipynb) içindeki 2 hücreyi çalıştır → çıkan `trycloudflare.com` linkine tıkla. **Bitti!**

### 2️⃣ Kendi Bilgisayarında Başlat (Demo veya Colab Köprüsü)

```bash
git clone https://github.com/merenaydin23/bilge-9b-sinav-cozucu.git
cd bilge-9b-sinav-cozucu
pip install fastapi uvicorn[standard] python-multipart httpx python-dotenv
uvicorn app:app --reload
```

Tarayıcıda aç: **`http://127.0.0.1:8000`** *(Colab'dan aldığın `/api/inference` adresini sağ üstteki **API Ayarı** butonuna yapıştırırsan yerel arayüzün de canlı GPU'ya bağlanır).*

---

## ✨ Neler Yapabilirsin?

| Mod | Ne İşe Yarar? |
| :--- | :--- |
| **🎯 Tekli Soru** | Soruyu yapıştır veya `.txt` / `.json` yükle. **Senin Şıkkın** ve **Cevap Anahtarı** seçip modeli kendinle karşılaştır. |
| **📊 Toplu Test & Optik Anahtar** | 10 veya 20 soruyu metin olarak yapıştır, dosya yükle ya da hazır **20 Soruluk Tarih Testini** aç. Optik forma `BCACDB...` veya `1-B 2-C` yazıp anında skor al. |
| **🔌 API Bağlantı Merkezi** | Tek tıkla **Colab T4 Köprüsü**, **Hugging Face Endpoint** veya **Demo Modu** arasında geçiş yap. |

---

## 🧠 Model Özeti

| Özellik | Değer |
| :--- | :--- |
| **LoRA Adaptörü** | [`EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA`](https://huggingface.co/EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA) |
| **Temel Model** | [`BILGEM-AI/Bilge-9B-base`](https://huggingface.co/BILGEM-AI/Bilge-9B-base) (`Qwen3ForCausalLM`, ~9B) |
| **Veri Seti** | [`alibayram/turkish_mmlu`](https://huggingface.co/datasets/alibayram/turkish_mmlu) (1.200 eğitim örneği, 150 adım) |
| **Eğitim Yöntemi** | QLoRA 4-bit (`r=16`, `lora_alpha=16`, Unsloth / PEFT — Tesla T4) |

---

<details>
<summary><strong>🛠️ Geliştirici Detayları (API Uç Noktaları, Dosya Yapısı ve Tam GPU Kurulumu)</strong></summary>

<br>

**Tam Yerel CUDA GPU Kurulumu:**
```bash
pip install -r requirements.txt
cp .env.example .env
uvicorn app:app --reload
```

**REST API Uç Noktaları:**
- `GET /` — Özel tasarım HTML/CSS/JS web arayüzü
- `GET /api/health` — Aktif donanım / bulut bağlantı durumu
- `GET /api/examples` — Hazır Türkçe sınav soruları
- `GET /api/benchmark/sample` — 20 soruluk KPSS/AYT Tarih testi (`sample_tarih_20.json`)
- `POST /api/solve` — Tekli soru çözümü + 3'lü şık karşılaştırması
- `POST /api/benchmark/prepare` — Yapıştırılan metin veya `.txt`/`.json` dosyasını optik forma ayırır
- `POST /api/benchmark` — Çoklu test değerlendirmesi ve `Sen vs Model` skor analizi
- `POST /api/inference` — Uzak Colab / tünel bağlantısı için HF uyumlu çıkarım uç noktası
- `POST /api/connection/check` — `HF_TOKEN` veya özel endpoint sağlık kontrolü

**Klasör Yapısı:**
```text
bilge-9b-sinav-cozucu/
├── app.py                   # FastAPI API + Cloud / Unsloth / PEFT yönlendirici
├── colab_run.ipynb          # Tek tıkla Google Colab T4 GPU başlatıcı
├── sample_tarih_20.json     # 20 soruluk hazır Türk Tarihi testi
├── static/                  # Özel tasarım buz mavisi HTML / CSS / JS arayüz
├── .env.example             # Ortam değişkeni şablonu
├── requirements.txt         # Bağımlılıklar
└── README.md
```

</details>

---

## 🌐 English Summary

**BİLGE-9B Turkish MMLU Exam Solver** is a lightweight **FastAPI + custom HTML/CSS/JS** web application for [`EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA`](https://huggingface.co/EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA) (fine-tuned with 4-bit QLoRA on [`BILGEM-AI/Bilge-9B-base`](https://huggingface.co/BILGEM-AI/Bilge-9B-base) using [`alibayram/turkish_mmlu`](https://huggingface.co/datasets/alibayram/turkish_mmlu)).

- **Zero-Setup Cloud GPU:** Click **Open in Colab** above to run live 4-bit inference on a free T4 GPU via `colab_run.ipynb` + Cloudflare Tunnel.
- **Single & Batch Optical Scoring:** Solve individual questions with a 3-way choice comparison (**Your Pick vs. Model vs. Answer Key**), or paste 10+ questions / load `sample_tarih_20.json` and grade them with an interactive **Optical Answer Key**.
- **Safe CPU Fallback:** Runs cleanly in Demo/Preview mode on machines without CUDA.

---

<div align="center">

**Geliştirici / Developer:** **Muhammed Eren Aydın (`EngineerEren`)**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/muhammederen23)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/merenaydin23)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000)](https://huggingface.co/EngineerEren)

</div>
