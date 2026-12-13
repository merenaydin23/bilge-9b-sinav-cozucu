"""BİLGE-9B Turkish MMLU Exam Solver — FastAPI Backend.

Serves the custom static web interface and provides REST endpoints for
uploading (.txt / .json) exam questions and running inference with
``EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA`` (Base: ``BILGEM-AI/Bilge-9B-base``),
with a safe Demo / Preview fallback when no CUDA GPU is present.
"""

from __future__ import annotations

import json
import os
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

MODEL_ID = "EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA"
BASE_MODEL_ID = "BILGEM-AI/Bilge-9B-base"
DATASET_ID = "alibayram/turkish_mmlu"
DEVELOPER_NAME = "EngineerEren"

DEVELOPER_URL = "https://huggingface.co/EngineerEren"
MODEL_URL = f"https://huggingface.co/{MODEL_ID}"
BASE_MODEL_URL = f"https://huggingface.co/{BASE_MODEL_ID}"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_ID}"

MAX_SEQ_LENGTH = 1024
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
STATIC_DIR = Path(__file__).resolve().parent / "static"


@dataclass
class ExampleItem:
    id: str
    category: str
    title: str
    question: str
    demo_choice: str
    demo_explanation: str


EXAM_EXAMPLES: list[ExampleItem] = [
    ExampleItem(
        id="tarih-dogu-cephesi",
        category="Tarih",
        title="Kurtuluş Savaşı — Doğu Cephesi",
        question=(
            "Aşağıdakilerden hangisi Kurtuluş Savaşı döneminde imzalanan ve Doğu Cephesi'ni kapatan antlaşmadır?\n"
            "A) Mudanya Ateşkes Antlaşması\n"
            "B) Gümrü Antlaşması\n"
            "C) Moskova Antlaşması\n"
            "D) Kars Antlaşması\n"
            "E) Ankara Antlaşması"
        ),
        demo_choice="B",
        demo_explanation=(
            "B) Gümrü Antlaşması\n\n"
            "Önizleme Gerekçesi: 3 Aralık 1920 tarihinde TBMM Hükûmeti ile Ermenistan arasında imzalanan "
            "Gümrü Antlaşması, TBMM'nin uluslararası alandaki ilk siyasi başarısı olup Doğu Cephesi'ni "
            "fiilen kapatan antlaşmadır."
        ),
    ),
    ExampleItem(
        id="matematik-oran",
        category="Matematik",
        title="Yüzde ve Oran Problemi",
        question=(
            "Bir sınıftaki öğrencilerin %40'ı kızdır. Sınıfa 6 kız öğrenci daha katıldığında kızların oranı %50 olmaktadır. "
            "Buna göre başlangıçta sınıfta kaç öğrenci vardır?\n"
            "A) 20\n"
            "B) 24\n"
            "C) 30\n"
            "D) 36\n"
            "E) 40"
        ),
        demo_choice="C",
        demo_explanation=(
            "C) 30\n\n"
            "Önizleme Gerekçesi: Başlangıçta sınıf mevcuduna x dersek kız sayısı 0.4x olur. "
            "6 kız öğrenci eklendiğinde (0.4x + 6) / (x + 6) = 0.50 eşitliğinden 0.4x + 6 = 0.5x + 3, "
            "buradan 0.1x = 3 ve x = 30 bulunur."
        ),
    ),
    ExampleItem(
        id="edebiyat-parnasizm",
        category="Edebiyat",
        title="Edebi Akımlar — Sanat Anlayışı",
        question=(
            "Aşağıdaki edebi akımlardan hangisi 'sanat için sanat' anlayışını benimseyerek biçim kusursuzluğuna ve musikiye öncelik vermiştir?\n"
            "A) Realizm\n"
            "B) Natüralizm\n"
            "C) Parnasizm\n"
            "D) Toplumcu Gerçekçilik\n"
            "E) Egzistansiyalizm"
        ),
        demo_choice="C",
        demo_explanation=(
            "C) Parnasizm\n\n"
            "Önizleme Gerekçesi: 19. yüzyılda Fransa'da romantizme tepki olarak doğan Parnasizm akımı, "
            "şiirde 'sanat için sanat' ilkesini, biçim mükemmelliğini, ölçü/uyak titizliğini ve ritmi ön planda tutar."
        ),
    ),
    ExampleItem(
        id="fizik-dinamik",
        category="Fizik",
        title="Newton'un Hareket Yasaları",
        question=(
            "Sürtünmesiz yatay bir düzlemde durmakta olan 4 kg kütleli cisme 20 N büyüklüğünde yatay bir kuvvet "
            "3 saniye boyunca uygulanıyor. Buna göre cismin 3. saniye sonundaki hızı kaç m/s olur?\n"
            "A) 5\n"
            "B) 10\n"
            "C) 12\n"
            "D) 15\n"
            "E) 20"
        ),
        demo_choice="D",
        demo_explanation=(
            "D) 15\n\n"
            "Önizleme Gerekçesi: F = m · a bağıntısından ivme a = 20 / 4 = 5 m/s² olur. "
            "Başlangıçta durgun (v₀ = 0) cismin t = 3 s sonundaki hızı v = a · t = 5 · 3 = 15 m/s olarak hesaplanır."
        ),
    ),
]


@dataclass
class ModelState:
    """Holds the runtime model handle and hardware availability status."""

    model: Any = None
    tokenizer: Any = None
    backend: str = "demo"
    device_label: str = "CPU / Demo Modu"
    is_ready: bool = False
    status_detail: str = ""


class SolveRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Çoktan seçmeli sınav sorusu ve şıkları")
    max_new_tokens: int = Field(default=192, ge=16, le=512)
    temperature: float = Field(default=0.1, ge=0.0, le=1.5)
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)


def load_model_safely() -> ModelState:
    """Load the QLoRA fine-tuned BİLGE-9B model when CUDA is available.

    Falls back safely to Demo / Preview mode on CPU-only environments or when
    optional GPU packages are not installed.
    """
    try:
        import torch
    except Exception as exc:
        return ModelState(
            backend="demo",
            device_label="CPU / Demo Modu (PyTorch yüklü değil)",
            is_ready=False,
            status_detail=(
                "PyTorch kurulu olmadığı için sistem Demo / Önizleme modunda çalışıyor. "
                f"Canlı çıkarım için CUDA ortamında requirements.txt bağımlılıklarını kurun. ({exc})"
            ),
        )

    if not torch.cuda.is_available():
        return ModelState(
            backend="demo",
            device_label="CPU / Demo Modu (CUDA GPU yok)",
            is_ready=False,
            status_detail=(
                "CUDA destekli GPU algılanmadı. 9B parametreli BİLGE-9B LoRA modeli için "
                "CUDA GPU gereklidir; arayüz güvenli Demo / Önizleme modunda çalışıyor."
            ),
        )

    gpu_name = torch.cuda.get_device_name(0)

    try:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=MODEL_ID,
            max_seq_length=MAX_SEQ_LENGTH,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(model)
        return ModelState(
            model=model,
            tokenizer=tokenizer,
            backend="unsloth",
            device_label=f"{gpu_name} • Unsloth 4-bit",
            is_ready=True,
            status_detail=f"Model Unsloth 4-bit ile {gpu_name} üzerinde canlı çıkarıma hazır.",
        )
    except Exception as unsloth_exc:
        unsloth_error = str(unsloth_exc)

    try:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        try:
            tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)

        model_kwargs: dict[str, Any] = {"device_map": "auto"}
        try:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        except Exception:
            model_kwargs["torch_dtype"] = torch.float16

        base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, **model_kwargs)
        model = PeftModel.from_pretrained(base_model, MODEL_ID)
        model.eval()

        return ModelState(
            model=model,
            tokenizer=tokenizer,
            backend="peft",
            device_label=f"{gpu_name} • Transformers + PEFT",
            is_ready=True,
            status_detail=f"Model Transformers + PEFT ile {gpu_name} üzerinde canlı çıkarıma hazır.",
        )
    except Exception as peft_exc:
        return ModelState(
            backend="demo",
            device_label=f"{gpu_name} • Demo Modu (Model Yüklenemedi)",
            is_ready=False,
            status_detail=(
                "CUDA GPU algılandı ancak model yüklenemedi; güvenli Demo moduna geçildi. "
                f"Unsloth: {unsloth_error} | PEFT: {peft_exc}"
            ),
        )


def _format_json_record(record: dict[str, Any]) -> str:
    """Convert a JSON exam dictionary into formatted Turkish multiple-choice text."""
    lowered = {str(k).lower(): v for k, v in record.items()}

    question = ""
    for key in ("question", "soru", "text", "prompt", "stem", "input"):
        val = lowered.get(key)
        if isinstance(val, str) and val.strip():
            question = val.strip()
            break

    lines: list[str] = [question] if question else []
    letters = ["A", "B", "C", "D", "E"]

    choices_val = None
    for key in ("choices", "options", "siklar", "secenekler", "answers"):
        if key in lowered and lowered[key] is not None:
            choices_val = lowered[key]
            break

    if isinstance(choices_val, list):
        for idx, item in enumerate(choices_val):
            label = letters[idx] if idx < len(letters) else str(idx + 1)
            text = str(item).strip()
            if re.match(r"^[A-Ea-e][\)\.\:]\s*", text):
                lines.append(text)
            else:
                lines.append(f"{label}) {text}")
    elif isinstance(choices_val, dict):
        for key, val in choices_val.items():
            lines.append(f"{str(key).strip().upper()}) {str(val).strip()}")
    else:
        for letter in letters:
            for candidate_key in (letter.lower(), f"option_{letter.lower()}", f"sik_{letter.lower()}"):
                if candidate_key in lowered and str(lowered[candidate_key]).strip():
                    lines.append(f"{letter}) {str(lowered[candidate_key]).strip()}")
                    break

    if not lines:
        return json.dumps(record, ensure_ascii=False, indent=2)
    return "\n".join(lines)


def parse_choices(question_text: str) -> dict[str, str]:
    """Extract A-E options from a pasted or uploaded question block."""
    choices: dict[str, str] = {}
    for line in question_text.splitlines():
        match = re.match(r"^\s*([A-Ea-e])[\)\.\:\-]\s+(.+)$", line.strip())
        if match:
            choices[match.group(1).upper()] = match.group(2).strip()
    return choices


def build_prompt(question_text: str) -> str:
    """Create the exact prompt format used during BİLGE-9B QLoRA fine-tuning."""
    return (
        "Aşağıdaki çoktan seçmeli sınav sorusunu incele ve kesin doğru cevabı ver.\n\n"
        f"{question_text.strip()}\n\n"
        "Doğru Cevap:"
    )


def extract_predicted_choice(response_text: str) -> str | None:
    """Extract the leading choice letter (A-E) from model output."""
    patterns = (
        r"(?:Doğru\s*Cevap|Cevap|Yanıt)\s*[:\-]?\s*\**\s*([A-E])\b",
        r"^\s*\**\s*([A-E])(?:[\)\.\:\s]|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, response_text, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            return match.group(1).upper()
    return None


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _build_demo_response(question_text: str, prompt: str, parsed_choices: dict[str, str]) -> dict[str, Any]:
    """Return a transparent, realistic Demo / Preview response when CUDA is absent."""
    normalized_input = _normalize_text(question_text)

    for example in EXAM_EXAMPLES:
        if _normalize_text(example.question) == normalized_input:
            return {
                "mode": "demo",
                "predicted_choice": example.demo_choice,
                "answer": example.demo_explanation,
                "prompt": prompt,
                "parsed_choices": parsed_choices,
                "notice": (
                    "Demo / Önizleme Modu: CUDA GPU bulunmadığı için canlı 9B model yerine "
                    "örnek soruya ait doğrulanmış önizleme yanıtı gösterilmektedir."
                ),
            }

    choice_count = len(parsed_choices)
    if choice_count > 0:
        first_choice = next(iter(parsed_choices))
        choices_summary = ", ".join(f"{k})" for k in parsed_choices.keys())
        answer = (
            f"Demo Önizleme — {choice_count} seçenek algılandı ({choices_summary}).\n\n"
            "Bu cihazda CUDA destekli GPU bulunmadığından `EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA` "
            "modeli çalıştırılmadı. Soru ve şıklar başarıyla ayrıştırılarak modelin eğitim formatına "
            "uygun istem (prompt) oluşturuldu.\n\n"
            f"Algılanan ilk şık: {first_choice}) {parsed_choices[first_choice]}"
        )
    else:
        answer = (
            "Demo Önizleme — Soru metni alındı (A-E formatında ayrı şık satırı algılanmadı).\n\n"
            "CUDA destekli GPU ortamında `EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA` modeli "
            "aşağıdaki standart istem üzerinden çıkarım üretecektir."
        )

    return {
        "mode": "demo",
        "predicted_choice": None,
        "answer": answer,
        "prompt": prompt,
        "parsed_choices": parsed_choices,
        "notice": (
            "Demo / Önizleme Modu: Gerçek model çıkarımı için NVIDIA CUDA GPU gereklidir. "
            "Arayüz, dosya yükleme ve istem biçimlendirme aktif olarak test edilebilir."
        ),
    }


MODEL_STATE = ModelState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global MODEL_STATE
    MODEL_STATE = load_model_safely()
    yield


app = FastAPI(
    title="BİLGE-9B Turkish MMLU Exam Solver API",
    description="FastAPI REST API & web frontend for EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA.",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Serve the corporate web frontend."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html bulunamadı.")
    return FileResponse(index_path)


@app.get("/api/health")
async def get_health() -> dict[str, Any]:
    """Return runtime hardware/model status and repository metadata."""
    return {
        "status": "ok",
        "mode": "live" if MODEL_STATE.is_ready else "demo",
        "is_ready": MODEL_STATE.is_ready,
        "backend": MODEL_STATE.backend,
        "device_label": MODEL_STATE.device_label,
        "status_detail": MODEL_STATE.status_detail,
        "model_id": MODEL_ID,
        "base_model_id": BASE_MODEL_ID,
        "dataset_id": DATASET_ID,
        "links": {
            "developer_name": DEVELOPER_NAME,
            "developer_url": DEVELOPER_URL,
            "model_url": MODEL_URL,
            "base_model_url": BASE_MODEL_URL,
            "dataset_url": DATASET_URL,
        },
    }


@app.get("/api/examples")
async def get_examples() -> dict[str, Any]:
    """Return curated Turkish multiple-choice exam questions for one-click testing."""
    return {
        "examples": [
            {
                "id": item.id,
                "category": item.category,
                "title": item.title,
                "question": item.question,
            }
            for item in EXAM_EXAMPLES
        ]
    }


@app.post("/api/upload")
async def upload_question_file(file: UploadFile = File(...)) -> dict[str, Any]:
    """Parse an uploaded .txt or .json question file and return formatted text."""
    filename = file.filename or "soru.txt"
    suffix = Path(filename).suffix.lower()

    if suffix not in {".txt", ".json"}:
        raise HTTPException(
            status_code=400,
            detail="Yalnızca .txt ve .json formatındaki soru dosyaları desteklenir.",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Dosya boyutu 2 MB sınırını aşıyor.")

    try:
        raw_text = raw_bytes.decode("utf-8").strip()
    except UnicodeDecodeError:
        raw_text = raw_bytes.decode("utf-8-sig", errors="replace").strip()

    if not raw_text:
        raise HTTPException(status_code=400, detail="Yüklenen dosya boş görünüyor.")

    if suffix == ".txt":
        return {
            "filename": filename,
            "question_text": raw_text,
            "questions": [raw_text],
            "question_count": 1,
            "message": f"{filename} (.txt) başarıyla yüklendi.",
        }

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Geçersiz JSON biçimi: {exc}") from exc

    if isinstance(parsed, dict):
        formatted = _format_json_record(parsed)
        return {
            "filename": filename,
            "question_text": formatted,
            "questions": [formatted],
            "question_count": 1,
            "message": f"{filename} (.json) başarıyla ayrıştırıldı.",
        }

    if isinstance(parsed, list) and parsed:
        questions = [
            _format_json_record(item) if isinstance(item, dict) else str(item).strip()
            for item in parsed
        ]
        questions = [q for q in questions if q]
        if not questions:
            raise HTTPException(status_code=400, detail="JSON listesinde geçerli soru bulunamadı.")
        extra = f" ({len(questions)} soru bulundu, ilk soru yüklendi.)" if len(questions) > 1 else ""
        return {
            "filename": filename,
            "question_text": questions[0],
            "questions": questions,
            "question_count": len(questions),
            "message": f"{filename} (.json) başarıyla ayrıştırıldı.{extra}",
        }

    raise HTTPException(
        status_code=400,
        detail="JSON dosyası bir soru nesnesi veya soru nesneleri listesi içermelidir.",
    )


@app.post("/api/solve")
async def solve_question(payload: SolveRequest) -> dict[str, Any]:
    """Solve a Turkish multiple-choice question or return a safe Demo preview."""
    question_text = payload.question.strip()
    if not question_text:
        raise HTTPException(status_code=400, detail="Lütfen geçerli bir soru metni girin.")

    started = time.perf_counter()
    prompt = build_prompt(question_text)
    parsed_choices = parse_choices(question_text)

    if not MODEL_STATE.is_ready or MODEL_STATE.model is None or MODEL_STATE.tokenizer is None:
        result = _build_demo_response(question_text, prompt, parsed_choices)
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        result["device_label"] = MODEL_STATE.device_label
        result["backend"] = MODEL_STATE.backend
        return result

    try:
        import torch

        inputs = MODEL_STATE.tokenizer(prompt, return_tensors="pt")
        device = next(MODEL_STATE.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        do_sample = payload.temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": payload.max_new_tokens,
            "do_sample": do_sample,
            "use_cache": True,
            "pad_token_id": MODEL_STATE.tokenizer.pad_token_id or MODEL_STATE.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = payload.temperature
            gen_kwargs["top_p"] = payload.top_p

        with torch.no_grad():
            outputs = MODEL_STATE.model.generate(**inputs, **gen_kwargs)

        prompt_len = inputs["input_ids"].shape[-1]
        generated_tokens = outputs[0][prompt_len:]
        answer_text = MODEL_STATE.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

        if not answer_text:
            answer_text = "Model boş yanıt üretti. Maksimum token değerini artırarak tekrar deneyin."

        return {
            "mode": "live",
            "predicted_choice": extract_predicted_choice(answer_text),
            "answer": answer_text,
            "prompt": prompt,
            "parsed_choices": parsed_choices,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "device_label": MODEL_STATE.device_label,
            "backend": MODEL_STATE.backend,
            "notice": None,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Model çıkarımı sırasında hata oluştu: {exc}",
        ) from exc


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host=host, port=port, reload=False)
