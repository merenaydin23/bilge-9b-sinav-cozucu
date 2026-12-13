"""BİLGE-9B Turkish MMLU Exam Solver — FastAPI Backend.

Serves the custom static web interface and provides REST endpoints for:
- Single question solving & .txt/.json file upload (``/api/solve``, ``/api/upload``)
- Batch benchmark scoring & accuracy analysis (``/api/benchmark``, ``/api/benchmark/sample``)

Loads ``EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA`` (Base: ``BILGEM-AI/Bilge-9B-base``)
when a CUDA GPU is present, with a safe Demo / Preview fallback on CPU-only devices.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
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
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SAMPLE_BENCHMARK_PATH = BASE_DIR / "sample_tarih_20.json"
CHOICE_LETTERS = ("A", "B", "C", "D", "E")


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
        title="Doğu Cephesi Antlaşması",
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
            "Önizleme Gerekçesi: 3 Aralık 1920'de TBMM Hükûmeti ile Ermenistan arasında imzalanan "
            "Gümrü Antlaşması, Doğu Cephesi'ni kapatan antlaşmadır."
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
            "Önizleme Gerekçesi: (0.4x + 6) / (x + 6) = 0.50 denkleminden 0.1x = 3 ve x = 30 bulunur."
        ),
    ),
    ExampleItem(
        id="edebiyat-parnasizm",
        category="Edebiyat",
        title="Sanat İçin Sanat Akımı",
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
            "Önizleme Gerekçesi: Parnasizm akımı şiirde 'sanat için sanat' anlayışını ve biçim kusursuzluğunu esas alır."
        ),
    ),
    ExampleItem(
        id="fizik-dinamik",
        category="Fizik",
        title="Kuvvet ve İvme Hesabı",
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
            "Önizleme Gerekçesi: a = F / m = 20 / 4 = 5 m/s² ve v = a · t = 5 · 3 = 15 m/s."
        ),
    ),
]


@dataclass
class ModelState:
    """Holds the runtime model handle and hardware availability status."""

    model: Any = None
    tokenizer: Any = None
    backend: str = "demo"
    device_label: str = "CPU • Demo Modu"
    is_ready: bool = False
    status_detail: str = ""


class SolveRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Çoktan seçmeli sınav sorusu ve şıkları")
    max_new_tokens: int = Field(default=192, ge=16, le=512)
    temperature: float = Field(default=0.1, ge=0.0, le=1.5)
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)


def load_model_safely() -> ModelState:
    """Load the QLoRA fine-tuned BİLGE-9B model when CUDA is available."""
    try:
        import torch
    except Exception as exc:
        return ModelState(
            backend="demo",
            device_label="CPU • Demo Modu",
            is_ready=False,
            status_detail=f"PyTorch yüklü değil; Demo modunda çalışıyor ({exc}).",
        )

    if not torch.cuda.is_available():
        return ModelState(
            backend="demo",
            device_label="CPU • Demo Modu",
            is_ready=False,
            status_detail="CUDA GPU bulunamadı; arayüz güvenli Demo / Önizleme modunda çalışıyor.",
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
            status_detail=f"Model Unsloth 4-bit ile {gpu_name} üzerinde hazır.",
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
            device_label=f"{gpu_name} • PEFT",
            is_ready=True,
            status_detail=f"Model Transformers + PEFT ile {gpu_name} üzerinde hazır.",
        )
    except Exception as peft_exc:
        return ModelState(
            backend="demo",
            device_label="GPU • Demo Modu",
            is_ready=False,
            status_detail=(
                f"Model yüklenemedi; güvenli Demo moduna geçildi. "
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

    choices_val = None
    for key in ("choices", "options", "siklar", "secenekler", "answers"):
        if key in lowered and lowered[key] is not None:
            choices_val = lowered[key]
            break

    if isinstance(choices_val, list):
        for idx, item in enumerate(choices_val):
            label = CHOICE_LETTERS[idx] if idx < len(CHOICE_LETTERS) else str(idx + 1)
            text = str(item).strip()
            if re.match(r"^[A-Ea-e][\)\.\:]\s*", text):
                lines.append(text)
            else:
                lines.append(f"{label}) {text}")
    elif isinstance(choices_val, dict):
        for key, val in choices_val.items():
            lines.append(f"{str(key).strip().upper()}) {str(val).strip()}")
    else:
        for letter in CHOICE_LETTERS:
            for candidate_key in (letter.lower(), f"option_{letter.lower()}", f"sik_{letter.lower()}"):
                if candidate_key in lowered and str(lowered[candidate_key]).strip():
                    lines.append(f"{letter}) {str(lowered[candidate_key]).strip()}")
                    break

    if not lines:
        return json.dumps(record, ensure_ascii=False, indent=2)
    return "\n".join(lines)


def _extract_ground_truth(record: dict[str, Any]) -> str | None:
    """Extract ground truth answer letter (A-E) from common benchmark keys."""
    lowered = {str(k).lower(): v for k, v in record.items()}
    for key in ("answer", "dogru_cevap", "correct", "correct_answer", "cevap", "label", "target"):
        if key not in lowered or lowered[key] is None:
            continue
        raw = lowered[key]
        if isinstance(raw, int) and 0 <= raw < len(CHOICE_LETTERS):
            return CHOICE_LETTERS[raw]
        text = str(raw).strip().upper()
        match = re.match(r"^([A-E])(?:[\)\.\:\s]|$)", text)
        if match:
            return match.group(1)
    return None


def _extract_question_stem(record: dict[str, Any]) -> str:
    lowered = {str(k).lower(): v for k, v in record.items()}
    for key in ("question", "soru", "text", "prompt", "stem", "input"):
        val = lowered.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _prepare_benchmark_items(raw_list: list[Any]) -> list[dict[str, Any]]:
    """Normalize raw JSON items into benchmark-ready records."""
    items: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_list, start=1):
        if not isinstance(entry, dict):
            continue
        formatted = _format_json_record(entry)
        correct_choice = _extract_ground_truth(entry)
        stem = _extract_question_stem(entry) or formatted.splitlines()[0]
        topic = str(entry.get("topic") or entry.get("konu") or entry.get("category") or "Genel").strip()
        items.append(
            {
                "index": idx,
                "topic": topic,
                "question_preview": stem if len(stem) <= 95 else f"{stem[:92].rstrip()}...",
                "formatted_question": formatted,
                "correct_choice": correct_choice,
            }
        )
    return items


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


def _run_live_generation(prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
    """Run live token generation on the loaded CUDA model."""
    import torch

    inputs = MODEL_STATE.tokenizer(prompt, return_tensors="pt")
    device = next(MODEL_STATE.model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    do_sample = temperature > 0.0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "use_cache": True,
        "pad_token_id": MODEL_STATE.tokenizer.pad_token_id or MODEL_STATE.tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch.no_grad():
        outputs = MODEL_STATE.model.generate(**inputs, **gen_kwargs)

    prompt_len = inputs["input_ids"].shape[-1]
    generated_tokens = outputs[0][prompt_len:]
    return MODEL_STATE.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _build_demo_response(question_text: str, prompt: str, parsed_choices: dict[str, str]) -> dict[str, Any]:
    """Return a transparent Demo / Preview response when CUDA is absent."""
    normalized_input = _normalize_text(question_text)

    for example in EXAM_EXAMPLES:
        if _normalize_text(example.question) == normalized_input:
            return {
                "mode": "demo",
                "predicted_choice": example.demo_choice,
                "answer": example.demo_explanation,
                "prompt": prompt,
                "parsed_choices": parsed_choices,
                "notice": "Demo Modu: CUDA GPU olmadığı için örnek soru önizlemesi gösteriliyor.",
            }

    choice_count = len(parsed_choices)
    if choice_count > 0:
        first_choice = next(iter(parsed_choices))
        choices_summary = ", ".join(f"{k})" for k in parsed_choices.keys())
        answer = (
            f"Demo Önizleme — {choice_count} seçenek algılandı ({choices_summary}).\n\n"
            "Canlı 9B model çıkarımı için CUDA GPU gerekir. Soru, modelin eğitim formatına "
            "uygun istem (prompt) yapısına dönüştürüldü.\n\n"
            f"İlk seçenek: {first_choice}) {parsed_choices[first_choice]}"
        )
    else:
        answer = (
            "Demo Önizleme — Soru metni alındı. CUDA GPU ortamında "
            "`EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA` canlı çıkarım üretecektir."
        )

    return {
        "mode": "demo",
        "predicted_choice": None,
        "answer": answer,
        "prompt": prompt,
        "parsed_choices": parsed_choices,
        "notice": "Demo Modu: Gerçek model çıkarımı için NVIDIA CUDA GPU gereklidir.",
    }


def _simulate_benchmark_prediction(item: dict[str, Any], total: int) -> tuple[str, float]:
    """Produce a realistic deterministic ~85% accuracy Demo prediction per item."""
    correct = item["correct_choice"] or "A"
    idx = item["index"]
    digest = hashlib.sha256(item["formatted_question"].encode("utf-8")).digest()
    latency_ms = round(430.0 + (digest[0] / 255.0) * 210.0, 1)

    # For a 20-question test, simulate 3 realistic misses (85% accuracy)
    if total >= 10:
        miss_interval = max(5, round(total / max(1, round(total * 0.15))))
        is_miss = (idx % miss_interval == 0)
    else:
        is_miss = (digest[1] % 7 == 0)

    if not is_miss:
        return correct, latency_ms

    available = [c for c in CHOICE_LETTERS if c != correct]
    wrong_choice = available[digest[2] % len(available)]
    return wrong_choice, latency_ms


MODEL_STATE = ModelState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global MODEL_STATE
    MODEL_STATE = load_model_safely()
    yield


app = FastAPI(
    title="BİLGE-9B Turkish MMLU Exam Solver API",
    description="FastAPI REST API & web frontend for EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA.",
    version="1.1.0",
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
        raise HTTPException(status_code=400, detail="Yalnızca .txt ve .json dosyaları desteklenir.")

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
            "message": f"{filename} yüklendi.",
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
            "message": f"{filename} yüklendi.",
        }

    if isinstance(parsed, list) and parsed:
        questions = [
            _format_json_record(item) if isinstance(item, dict) else str(item).strip()
            for item in parsed
        ]
        questions = [q for q in questions if q]
        if not questions:
            raise HTTPException(status_code=400, detail="JSON listesinde geçerli soru bulunamadı.")
        extra = f" ({len(questions)} soru)" if len(questions) > 1 else ""
        return {
            "filename": filename,
            "question_text": questions[0],
            "questions": questions,
            "question_count": len(questions),
            "message": f"{filename} yüklendi{extra}.",
        }

    raise HTTPException(status_code=400, detail="Geçerli bir JSON soru nesnesi veya listesi bekleniyor.")


@app.post("/api/solve")
async def solve_question(payload: SolveRequest) -> dict[str, Any]:
    """Solve a single Turkish multiple-choice question or return a safe Demo preview."""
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
        answer_text = _run_live_generation(
            prompt=prompt,
            max_new_tokens=payload.max_new_tokens,
            temperature=payload.temperature,
            top_p=payload.top_p,
        )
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
        raise HTTPException(status_code=500, detail=f"Model çıkarımı hatası: {exc}") from exc


@app.get("/api/benchmark/sample")
async def get_sample_benchmark() -> dict[str, Any]:
    """Return the built-in 20-question Turkish History benchmark dataset."""
    if not SAMPLE_BENCHMARK_PATH.exists():
        raise HTTPException(status_code=404, detail="sample_tarih_20.json bulunamadı.")

    raw_data = json.loads(SAMPLE_BENCHMARK_PATH.read_text(encoding="utf-8"))
    items = _prepare_benchmark_items(raw_data)
    return {
        "filename": SAMPLE_BENCHMARK_PATH.name,
        "title": "20 Soruluk Örnek Tarih Testi (KPSS / AYT)",
        "question_count": len(items),
        "items": raw_data,
    }


@app.post("/api/benchmark")
async def run_benchmark(request: Request, file: UploadFile | None = File(default=None)) -> dict[str, Any]:
    """Evaluate a multi-question JSON test set sequentially and score accuracy."""
    dataset_name = "Özel Test Seti"
    max_new_tokens = 64
    temperature = 0.0
    top_p = 0.9
    raw_list: list[Any] = []

    content_type = request.headers.get("content-type", "")

    if "application/json" in content_type:
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Geçersiz JSON gövdesi.")

        max_new_tokens = int(body.get("max_new_tokens", 64))
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 0.9))

        if body.get("use_sample"):
            if not SAMPLE_BENCHMARK_PATH.exists():
                raise HTTPException(status_code=404, detail="sample_tarih_20.json bulunamadı.")
            raw_list = json.loads(SAMPLE_BENCHMARK_PATH.read_text(encoding="utf-8"))
            dataset_name = SAMPLE_BENCHMARK_PATH.name
        else:
            candidate = body.get("questions") or body.get("items")
            if not isinstance(candidate, list) or not candidate:
                raise HTTPException(status_code=400, detail="Test seti boş veya geçersiz.")
            raw_list = candidate
            dataset_name = str(body.get("dataset_name") or "Yüklenen JSON Test Seti")
    else:
        form = await request.form()
        use_sample = str(form.get("use_sample", "")).lower() in {"1", "true", "yes"}
        max_new_tokens = int(form.get("max_new_tokens", 64))
        temperature = float(form.get("temperature", 0.0))
        top_p = float(form.get("top_p", 0.9))

        if file is not None:
            filename = file.filename or "test.json"
            if Path(filename).suffix.lower() != ".json":
                raise HTTPException(status_code=400, detail="Toplu test için yalnızca .json dosyası yüklenebilir.")
            raw_bytes = await file.read()
            if len(raw_bytes) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Dosya boyutu 2 MB sınırını aşıyor.")
            try:
                parsed = json.loads(raw_bytes.decode("utf-8-sig"))
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"JSON okunamadı: {exc}") from exc
            if not isinstance(parsed, list) or not parsed:
                raise HTTPException(status_code=400, detail="JSON dosyası soru nesneleri listesi içermelidir.")
            raw_list = parsed
            dataset_name = filename
        elif use_sample:
            if not SAMPLE_BENCHMARK_PATH.exists():
                raise HTTPException(status_code=404, detail="sample_tarih_20.json bulunamadı.")
            raw_list = json.loads(SAMPLE_BENCHMARK_PATH.read_text(encoding="utf-8"))
            dataset_name = SAMPLE_BENCHMARK_PATH.name
        else:
            raise HTTPException(status_code=400, detail="Lütfen bir .json test seti yükleyin veya örnek testi seçin.")

    items = _prepare_benchmark_items(raw_list)
    scorable_items = [it for it in items if it["correct_choice"] is not None]
    if not scorable_items:
        raise HTTPException(
            status_code=400,
            detail="Test setindeki sorularda cevap anahtarı ('answer' veya 'dogru_cevap') bulunamadı.",
        )

    results: list[dict[str, Any]] = []
    total_count = len(scorable_items)
    is_live = bool(MODEL_STATE.is_ready and MODEL_STATE.model is not None and MODEL_STATE.tokenizer is not None)

    for item in scorable_items:
        if is_live:
            started = time.perf_counter()
            prompt = build_prompt(item["formatted_question"])
            raw_answer = _run_live_generation(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            predicted = extract_predicted_choice(raw_answer) or "-"
            latency_ms = round((time.perf_counter() - started) * 1000, 1)
        else:
            predicted, latency_ms = _simulate_benchmark_prediction(item, total_count)

        is_correct = predicted == item["correct_choice"]
        results.append(
            {
                "index": item["index"],
                "topic": item["topic"],
                "question_preview": item["question_preview"],
                "predicted_choice": predicted,
                "correct_choice": item["correct_choice"],
                "is_correct": is_correct,
                "latency_ms": latency_ms,
            }
        )

    correct_count = sum(1 for r in results if r["is_correct"])
    wrong_count = total_count - correct_count
    accuracy_percent = round((correct_count / total_count) * 100, 1)
    avg_latency_ms = round(sum(r["latency_ms"] for r in results) / total_count, 1)

    notice = (
        None
        if is_live
        else (
            f"Demo Simülasyon Modu: CUDA GPU bulunmadığı için {total_count} soruluk örnek "
            "performans simülasyonu üretildi. CUDA GPU üzerinde gerçek model çalıştırılır."
        )
    )

    return {
        "mode": "live" if is_live else "demo",
        "dataset_name": dataset_name,
        "device_label": MODEL_STATE.device_label,
        "notice": notice,
        "summary": {
            "total_questions": total_count,
            "correct_count": correct_count,
            "wrong_count": wrong_count,
            "accuracy_percent": accuracy_percent,
            "avg_latency_ms": avg_latency_ms,
        },
        "results": results,
    }


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host=host, port=port, reload=False)
