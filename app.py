"""BİLGE-9B Turkish MMLU Exam Solver — FastAPI Backend.

Serves the custom static web interface and provides REST endpoints for:
- Single question solving & .txt/.json file upload (``/api/solve``, ``/api/upload``)
- Batch benchmark scoring & accuracy analysis (``/api/benchmark``, ``/api/benchmark/sample``)

Inference priority:
1. Hugging Face Cloud Inference API (when ``HF_TOKEN`` is set via ``.env`` or UI)
2. Local CUDA GPU via Unsloth / PEFT (when CUDA hardware is available)
3. Safe Demo / Preview fallback (when neither cloud token nor CUDA GPU is active)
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

import httpx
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
DEFAULT_HF_ENDPOINT_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL_ID}"

MAX_SEQ_LENGTH = 1024
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
ENV_PATH = BASE_DIR / ".env"
SAMPLE_BENCHMARK_PATH = BASE_DIR / "sample_tarih_20.json"
CHOICE_LETTERS = ("A", "B", "C", "D", "E")


def load_env_file(env_path: Path = ENV_PATH) -> None:
    """Load environment variables from .env if present."""
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=env_path, override=False)
        return
    except ImportError:
        pass

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


load_env_file()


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
    """Holds the runtime local GPU model handle and hardware availability status."""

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
    user_choice: str | None = Field(default=None, description="Kullanıcının kendi seçtiği şık (A-E)")
    correct_choice: str | None = Field(default=None, description="Bilinen doğru cevap anahtarı (A-E)")
    hf_token: str | None = Field(default=None, description="Opsiyonel kullanıcı HF_TOKEN değeri")
    hf_endpoint_url: str | None = Field(default=None, description="Opsiyonel özel Inference Endpoint URL")


class ConnectionCheckRequest(BaseModel):
    hf_token: str | None = None
    hf_endpoint_url: str | None = None


def get_cloud_config(
    override_token: str | None = None,
    override_url: str | None = None,
) -> tuple[str, str]:
    """Resolve effective HF_TOKEN and HF_ENDPOINT_URL from request or environment."""
    env_token = os.getenv("HF_TOKEN", "").strip()
    token = (override_token or "").strip() or env_token
    if token == "hf_YOUR_HUGGING_FACE_TOKEN":
        token = ""

    env_url = os.getenv("HF_ENDPOINT_URL", "").strip()
    endpoint_url = (override_url or "").strip() or env_url or DEFAULT_HF_ENDPOINT_URL
    # Transparently upgrade deprecated api-inference.huggingface.co URLs to router.huggingface.co
    if endpoint_url.startswith("https://api-inference.huggingface.co/models/"):
        endpoint_url = endpoint_url.replace(
            "https://api-inference.huggingface.co/models/",
            "https://router.huggingface.co/hf-inference/models/",
            1,
        )
    return token, endpoint_url


def load_model_safely() -> ModelState:
    """Load the QLoRA fine-tuned BİLGE-9B model locally when CUDA is available."""
    try:
        import torch
    except Exception as exc:
        return ModelState(
            backend="demo",
            device_label="CPU • Demo Modu",
            is_ready=False,
            status_detail=f"PyTorch yüklü değil; Demo veya HF Bulut API modunda çalışıyor ({exc}).",
        )

    if not torch.cuda.is_available():
        return ModelState(
            backend="demo",
            device_label="CPU • Demo Modu",
            is_ready=False,
            status_detail="Yerel CUDA GPU bulunamadı; HF_TOKEN ile bulut API veya Demo modu kullanılabilir.",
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
                f"Yerel model yüklenemedi ({unsloth_error} | {peft_exc}); "
                "HF_TOKEN ile bulut API veya Demo modu kullanılabilir."
            ),
        )


def _format_hf_error_message(status_code: int, raw_body: str) -> str:
    """Convert Hugging Face Inference API HTTP errors into clear Turkish guidance."""
    detail = ""
    estimated_time: float | None = None
    try:
        parsed = json.loads(raw_body)
        if isinstance(parsed, dict):
            detail = str(parsed.get("error") or parsed.get("message") or "").strip()
            if isinstance(parsed.get("estimated_time"), (int, float)):
                estimated_time = float(parsed["estimated_time"])
    except Exception:
        detail = raw_body.strip()[:200]

    if status_code in (401, 403):
        return (
            "Hugging Face API anahtarı (HF_TOKEN) geçersiz veya bu modele erişim izni yok. "
            "Lütfen 'Inference' yetkili geçerli bir token girin."
        )
    if status_code == 404:
        return (
            "Belirtilen Hugging Face model/endpoint adresi bulunamadı veya Inference API üzerinde barındırılmıyor. "
            "(LoRA adaptörü için birleştirilmiş model veya özel Inference Endpoint URL'si gerekebilir.)"
        )
    if status_code == 429:
        return "Hugging Face API istek limiti (rate limit) aşıldı. Lütfen kısa süre bekleyip tekrar deneyin."
    if status_code == 503:
        wait_hint = f" (Tahmini süre: ~{int(round(estimated_time))} sn)" if estimated_time else ""
        return (
            f"Model şu anda Hugging Face bulut sunucularında uyandırılıyor / yükleniyor (503){wait_hint}. "
            "Lütfen 20–40 saniye bekleyip tekrar deneyin."
        )
    if status_code == 422:
        return f"Hugging Face API istek parametrelerini reddetti (422): {detail or 'Geçersiz girdi'}"
    return f"Hugging Face Inference API hatası (HTTP {status_code}): {detail or 'Bilinmeyen hata'}"


def _extract_hf_generated_text(payload: Any, prompt: str) -> str:
    """Extract generated completion text from standard HF or TGI/Endpoint responses."""
    text = ""
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        text = str(payload[0].get("generated_text") or "")
    elif isinstance(payload, dict):
        if "generated_text" in payload:
            text = str(payload.get("generated_text") or "")
        elif isinstance(payload.get("choices"), list) and payload["choices"]:
            first = payload["choices"][0]
            if isinstance(first, dict):
                if isinstance(first.get("message"), dict):
                    text = str(first["message"].get("content") or "")
                else:
                    text = str(first.get("text") or "")

    text = text.strip()
    if text.startswith(prompt):
        text = text[len(prompt):].strip()
    return text


async def call_hf_inference_api(
    prompt: str,
    token: str,
    endpoint_url: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    """Send an inference POST request to the Hugging Face Inference API / Endpoint."""
    do_sample = temperature > 0.0
    parameters: dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": do_sample,
        "return_full_text": False,
    }
    if do_sample:
        parameters["temperature"] = max(0.01, float(temperature))
        parameters["top_p"] = float(top_p)

    request_body = {
        "inputs": prompt,
        "parameters": parameters,
        "options": {"wait_for_model": True},
    }

    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        async with httpx.AsyncClient(timeout=65.0) as client:
            response = await client.post(endpoint_url, headers=headers, json=request_body)
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail="Hugging Face API yanıt süresi aşıldı (timeout). Sunucu yoğun olabilir, tekrar deneyin.",
        ) from exc
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Hugging Face API sunucusuna bağlanılamadı: {exc}",
        ) from exc

    if response.status_code >= 400:
        msg = _format_hf_error_message(response.status_code, response.text)
        raise HTTPException(status_code=response.status_code, detail=msg)

    try:
        data = response.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=502,
            detail="Hugging Face API geçersiz JSON yanıtı döndürdü.",
        ) from exc

    generated = _extract_hf_generated_text(data, prompt)
    if not generated:
        return "Model boş yanıt üretti. Maksimum token sayısını artırarak tekrar deneyin."
    return generated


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


def _split_multi_question_text(raw_text: str) -> list[dict[str, Any]]:
    """Parse pasted or .txt multi-question blocks (e.g. 10 numbered questions) into items."""
    text = raw_text.replace("\r\n", "\n").strip()
    if not text:
        return []

    # Split on lines starting with '1.', '1)', 'Soru 1:' etc. when multiple numbered items exist
    numbered_chunks = re.split(r"(?m)(?=^\s*(?:Soru\s+)?\d{1,3}\s*[\.\)\:\-]\s+)", text)
    chunks = [c.strip() for c in numbered_chunks if c.strip()]

    if len(chunks) <= 1:
        # Fallback: split on double blank lines if multiple blocks look like questions
        blank_chunks = [c.strip() for c in re.split(r"\n\s*\n+", text) if c.strip()]
        if len(blank_chunks) > 1 and sum(1 for c in blank_chunks if re.search(r"(?m)^\s*\(?[A-Ea-e]\)?[\)\.\:\-]", c)) > 1:
            chunks = blank_chunks

    parsed_items: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunks, start=1):
        lines = chunk.splitlines()
        detected_answer: str | None = None
        clean_lines: list[str] = []
        for line in lines:
            ans_match = re.match(r"^\s*(?:Doğru\s*Cevap|Cevap|Yanıt)\s*[:\-]\s*\(?([A-Ea-e])\)?", line.strip(), flags=re.IGNORECASE)
            if ans_match:
                detected_answer = ans_match.group(1).upper()
                continue
            clean_lines.append(line)

        cleaned = "\n".join(clean_lines).strip()
        # Strip leading question number prefix like '1.' or 'Soru 1:' for clean preview
        first_line = re.sub(r"^\s*(?:Soru\s+)?\d{1,3}\s*[\.\)\:\-]\s*", "", clean_lines[0].strip()) if clean_lines else ""
        preview = first_line if len(first_line) <= 95 else f"{first_line[:92].rstrip()}..."
        parsed_items.append(
            {
                "index": idx,
                "topic": "Genel",
                "question": cleaned,
                "question_preview": preview,
                "answer": detected_answer,
            }
        )
    return parsed_items


def _prepare_benchmark_items(raw_list: list[Any]) -> list[dict[str, Any]]:
    """Normalize raw JSON or text items into benchmark-ready records."""
    items: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_list, start=1):
        if isinstance(entry, str):
            entry_text = entry.strip()
            if not entry_text:
                continue
            stem = entry_text.splitlines()[0]
            items.append(
                {
                    "index": idx,
                    "topic": "Genel",
                    "question_preview": stem if len(stem) <= 95 else f"{stem[:92].rstrip()}...",
                    "formatted_question": entry_text,
                    "correct_choice": None,
                }
            )
            continue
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
        match = re.match(r"^\s*\(?([A-Ea-e])\)?\s*[\)\.\:\-]\s*(.+)$", line.strip())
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


def extract_predicted_choice(
    response_text: str,
    parsed_choices: dict[str, str] | None = None,
) -> str | None:
    """Extract predicted choice letter (A-E) via regex or matching option text."""
    patterns = (
        r"(?:Doğru\s*Cevap|Cevap|Yanıt)\s*[:\-]?\s*\(?\**\s*([A-E])\b",
        r"^\s*\(?\**\s*([A-E])\s*\)?(?:[\)\.\:\s\-]|$)",
        r"\b([A-E])\s+(?:şıkkı|seçeneği|şıkları)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, response_text, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            return match.group(1).upper()

    if parsed_choices:
        normalized_resp = _normalize_text(response_text)
        matched_letters = [
            letter
            for letter, option_text in parsed_choices.items()
            if len(_normalize_text(option_text)) >= 2 and _normalize_text(option_text) in normalized_resp
        ]
        if len(matched_letters) == 1:
            return matched_letters[0]
    return None


def _normalize_choice_letter(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = value.strip().upper()
    return cleaned if cleaned in CHOICE_LETTERS else None


def _build_comparison(
    predicted_choice: str | None,
    user_choice: str | None,
    correct_choice: str | None,
) -> dict[str, Any]:
    u = _normalize_choice_letter(user_choice)
    c = _normalize_choice_letter(correct_choice)
    p = _normalize_choice_letter(predicted_choice)
    return {
        "user_choice": u,
        "correct_choice": c,
        "predicted_choice": p,
        "user_matches_model": (u == p) if (u and p) else None,
        "user_is_correct": (u == c) if (u and c) else None,
        "model_is_correct": (p == c) if (p and c) else None,
    }


def _run_live_generation(prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
    """Run live token generation on the loaded local CUDA model."""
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
    """Return a transparent Demo / Preview response when neither HF_TOKEN nor CUDA is active."""
    normalized_input = _normalize_text(question_text)

    for example in EXAM_EXAMPLES:
        if _normalize_text(example.question) == normalized_input:
            return {
                "mode": "demo",
                "predicted_choice": example.demo_choice,
                "answer": example.demo_explanation,
                "prompt": prompt,
                "parsed_choices": parsed_choices,
                "notice": "Demo Modu: HF_TOKEN veya CUDA GPU tanımlı olmadığı için örnek önizleme gösteriliyor.",
            }

    choice_count = len(parsed_choices)
    if choice_count > 0:
        first_choice = next(iter(parsed_choices))
        choices_summary = ", ".join(f"{k})" for k in parsed_choices.keys())
        answer = (
            f"Demo Önizleme — {choice_count} seçenek algılandı ({choices_summary}).\n\n"
            "Canlı çıkarım için üst bardan HF_TOKEN girin veya .env dosyasına ekleyin.\n\n"
            f"İlk seçenek: {first_choice}) {parsed_choices[first_choice]}"
        )
    else:
        answer = (
            "Demo Önizleme — Soru metni alındı. Canlı çıkarım için HF_TOKEN girin veya .env dosyasına ekleyin."
        )

    return {
        "mode": "demo",
        "predicted_choice": None,
        "answer": answer,
        "prompt": prompt,
        "parsed_choices": parsed_choices,
        "notice": "Demo Modu: Gerçek model yanıtı için HF_TOKEN (Bulut API) veya CUDA GPU gerekir.",
    }


def _simulate_benchmark_prediction(item: dict[str, Any], total: int) -> tuple[str, float]:
    """Produce a deterministic Demo benchmark prediction when no cloud token or GPU is active."""
    correct = item["correct_choice"] or "A"
    idx = item["index"]
    digest = hashlib.sha256(item["formatted_question"].encode("utf-8")).digest()
    latency_ms = round(430.0 + (digest[0] / 255.0) * 210.0, 1)

    if total >= 10:
        miss_interval = max(5, round(total / max(1, round(total * 0.15))))
        is_miss = (idx % miss_interval == 0)
    else:
        is_miss = (digest[1] % 7 == 0)

    if not is_miss:
        return correct, latency_ms

    available = [c for c in CHOICE_LETTERS if c != correct]
    return available[digest[2] % len(available)], latency_ms


MODEL_STATE = ModelState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global MODEL_STATE
    load_env_file()
    MODEL_STATE = load_model_safely()
    yield


app = FastAPI(
    title="BİLGE-9B Turkish MMLU Exam Solver API",
    description="FastAPI REST API & web frontend for EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA.",
    version="1.2.0",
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


def _is_custom_endpoint(endpoint_url: str) -> bool:
    return bool(
        endpoint_url
        and endpoint_url != DEFAULT_HF_ENDPOINT_URL
        and not endpoint_url.startswith("https://router.huggingface.co/")
    )


@app.get("/api/health")
async def get_health() -> dict[str, Any]:
    """Return runtime cloud/local hardware status and repository metadata."""
    cloud_token, endpoint_url = get_cloud_config()
    has_env_token = bool(cloud_token)
    has_custom_url = _is_custom_endpoint(endpoint_url)

    if has_env_token or has_custom_url:
        mode = "cloud"
        is_ready = True
        backend = "cloud-endpoint"
        device_label = "Bulut GPU • Aktif"
        status_detail = f"Bulut endpoint'ine bağlı: {endpoint_url}"
    elif MODEL_STATE.is_ready:
        mode = "live"
        is_ready = True
        backend = MODEL_STATE.backend
        device_label = MODEL_STATE.device_label
        status_detail = MODEL_STATE.status_detail
    else:
        mode = "demo"
        is_ready = False
        backend = "demo"
        device_label = MODEL_STATE.device_label
        status_detail = MODEL_STATE.status_detail

    return {
        "status": "ok",
        "mode": mode,
        "is_ready": is_ready,
        "has_env_token": has_env_token,
        "default_endpoint_url": DEFAULT_HF_ENDPOINT_URL,
        "effective_endpoint_url": endpoint_url,
        "backend": backend,
        "device_label": device_label,
        "status_detail": status_detail,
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


@app.post("/api/connection/check")
async def check_connection(payload: ConnectionCheckRequest) -> dict[str, Any]:
    """Validate an HF_TOKEN or probe a custom Colab / Dedicated Endpoint URL."""
    token, endpoint_url = get_cloud_config(payload.hf_token, payload.hf_endpoint_url)

    if _is_custom_endpoint(endpoint_url):
        base_root = endpoint_url.split("/api/")[0].rstrip("/")
        health_url = f"{base_root}/api/health"
        try:
            async with httpx.AsyncClient(timeout=12.0) as client:
                probe = await client.get(health_url)
                if probe.status_code == 200:
                    info = probe.json()
                    label = info.get("device_label") or "Uzak GPU Sunucusu"
                    return {
                        "valid": True,
                        "username": "Bulut Köprüsü",
                        "endpoint_url": endpoint_url,
                        "message": f"Uzak sunucu bağlantısı doğrulandı ({label}).",
                    }
        except httpx.RequestError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Özel endpoint adresine ulaşılamadı: {exc}",
            ) from exc
        return {
            "valid": True,
            "username": "Özel Endpoint",
            "endpoint_url": endpoint_url,
            "message": f"Özel endpoint kaydedildi: {endpoint_url}",
        }

    if not token:
        raise HTTPException(status_code=400, detail="HF_TOKEN veya özel Endpoint URL boş olamaz.")

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                "https://huggingface.co/api/whoami-v2",
                headers={"Authorization": f"Bearer {token}"},
            )
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail=f"Hugging Face doğrulama sunucusuna ulaşılamadı: {exc}") from exc

    if resp.status_code in (401, 403):
        raise HTTPException(
            status_code=resp.status_code,
            detail="HF_TOKEN geçersiz veya süresi dolmuş. Lütfen tokenınızı kontrol edin.",
        )
    if resp.status_code >= 400:
        raise HTTPException(status_code=resp.status_code, detail=f"Doğrulama hatası (HTTP {resp.status_code}).")

    user_info = resp.json()
    username = user_info.get("name") or "Hugging Face Kullanıcısı"
    return {
        "valid": True,
        "username": username,
        "endpoint_url": endpoint_url,
        "message": f"Bağlantı doğrulandı ({username}).",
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
                "answer": item.demo_choice,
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
            "answers": [None],
            "question_count": 1,
            "message": f"{filename} yüklendi.",
        }

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Geçersiz JSON biçimi: {exc}") from exc

    if isinstance(parsed, dict):
        formatted = _format_json_record(parsed)
        ans = _extract_ground_truth(parsed)
        return {
            "filename": filename,
            "question_text": formatted,
            "questions": [formatted],
            "answers": [ans],
            "question_count": 1,
            "message": f"{filename} yüklendi.",
        }

    if isinstance(parsed, list) and parsed:
        questions: list[str] = []
        answers: list[str | None] = []
        for item in parsed:
            if isinstance(item, dict):
                q_text = _format_json_record(item)
                if q_text:
                    questions.append(q_text)
                    answers.append(_extract_ground_truth(item))
            else:
                q_text = str(item).strip()
                if q_text:
                    questions.append(q_text)
                    answers.append(None)
        if not questions:
            raise HTTPException(status_code=400, detail="JSON listesinde geçerli soru bulunamadı.")
        extra = f" ({len(questions)} soru)" if len(questions) > 1 else ""
        return {
            "filename": filename,
            "question_text": questions[0],
            "questions": questions,
            "answers": answers,
            "question_count": len(questions),
            "message": f"{filename} yüklendi{extra}.",
        }

    raise HTTPException(status_code=400, detail="Geçerli bir JSON soru nesnesi veya listesi bekleniyor.")


@app.post("/api/solve")
async def solve_question(payload: SolveRequest) -> dict[str, Any]:
    """Solve a single question via HF Cloud API, local CUDA GPU, or Demo fallback."""
    question_text = payload.question.strip()
    if not question_text:
        raise HTTPException(status_code=400, detail="Lütfen geçerli bir soru metni girin.")

    started = time.perf_counter()
    prompt = build_prompt(question_text)
    parsed_choices = parse_choices(question_text)

    cloud_token, endpoint_url = get_cloud_config(payload.hf_token, payload.hf_endpoint_url)
    use_cloud = bool(cloud_token) or _is_custom_endpoint(endpoint_url)

    # 1. Cloud Inference API (HF Router or Colab / Custom Endpoint)
    if use_cloud:
        answer_text = await call_hf_inference_api(
            prompt=prompt,
            token=cloud_token,
            endpoint_url=endpoint_url,
            max_new_tokens=payload.max_new_tokens,
            temperature=payload.temperature,
            top_p=payload.top_p,
        )
        predicted = extract_predicted_choice(answer_text, parsed_choices)
        return {
            "mode": "cloud",
            "predicted_choice": predicted,
            "answer": answer_text,
            "prompt": prompt,
            "parsed_choices": parsed_choices,
            "comparison": _build_comparison(predicted, payload.user_choice, payload.correct_choice),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "device_label": "Bulut API",
            "backend": "cloud-endpoint",
            "notice": None,
        }

    # 2. Local CUDA GPU
    if MODEL_STATE.is_ready and MODEL_STATE.model is not None and MODEL_STATE.tokenizer is not None:
        try:
            answer_text = _run_live_generation(
                prompt=prompt,
                max_new_tokens=payload.max_new_tokens,
                temperature=payload.temperature,
                top_p=payload.top_p,
            )
            if not answer_text:
                answer_text = "Model boş yanıt üretti. Maksimum token değerini artırarak tekrar deneyin."

            predicted = extract_predicted_choice(answer_text, parsed_choices)
            return {
                "mode": "live",
                "predicted_choice": predicted,
                "answer": answer_text,
                "prompt": prompt,
                "parsed_choices": parsed_choices,
                "comparison": _build_comparison(predicted, payload.user_choice, payload.correct_choice),
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "device_label": MODEL_STATE.device_label,
                "backend": MODEL_STATE.backend,
                "notice": None,
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Model çıkarımı hatası: {exc}") from exc

    # 3. Safe Demo Preview Fallback
    result = _build_demo_response(question_text, prompt, parsed_choices)
    result["comparison"] = _build_comparison(result.get("predicted_choice"), payload.user_choice, payload.correct_choice)
    result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
    result["device_label"] = MODEL_STATE.device_label
    result["backend"] = MODEL_STATE.backend
    return result


@app.post("/api/inference")
async def hf_compatible_inference(request: Request) -> list[dict[str, str]]:
    """HF Inference API compatible endpoint for remote Colab/Tunnel bridging."""
    body = await request.json()
    prompt = str(body.get("inputs") or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="'inputs' alanı boş olamaz.")

    params = body.get("parameters") or {}
    max_new_tokens = int(params.get("max_new_tokens", 192))
    temperature = float(params.get("temperature", 0.1)) if params.get("do_sample", True) else 0.0
    top_p = float(params.get("top_p", 0.9))

    if not MODEL_STATE.is_ready or MODEL_STATE.model is None or MODEL_STATE.tokenizer is None:
        raise HTTPException(status_code=503, detail="Bu sunucuda yerel GPU modeli yüklü değil.")

    generated = _run_live_generation(
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    return [{"generated_text": generated}]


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


def _resolve_answer_map(raw_answers: Any, total: int) -> dict[int, str]:
    """Normalize an answer key input (list, dict, or compact string) to {1-based idx: letter}."""
    mapping: dict[int, str] = {}
    if isinstance(raw_answers, str):
        # Support "BCAC..." or "1-B 2-C 3:A"
        pairs = re.findall(r"(\d{1,3})\s*[\-\:\.\)]\s*([A-Ea-e])", raw_answers)
        if pairs:
            for idx_str, letter in pairs:
                mapping[int(idx_str)] = letter.upper()
        else:
            letters = re.findall(r"[A-Ea-e]", raw_answers)
            for idx, letter in enumerate(letters[:total], start=1):
                mapping[idx] = letter.upper()
    elif isinstance(raw_answers, list):
        for idx, val in enumerate(raw_answers[:total], start=1):
            norm = _normalize_choice_letter(str(val) if val is not None else None)
            if norm:
                mapping[idx] = norm
    elif isinstance(raw_answers, dict):
        for k, val in raw_answers.items():
            try:
                idx = int(k)
            except (TypeError, ValueError):
                continue
            norm = _normalize_choice_letter(str(val) if val is not None else None)
            if norm:
                mapping[idx] = norm
    return mapping


@app.post("/api/benchmark/prepare")
async def prepare_benchmark_set(request: Request, file: UploadFile | None = File(default=None)) -> dict[str, Any]:
    """Parse pasted multi-question text or an uploaded .txt/.json file for the optical answer key."""
    dataset_name = "Yapıştırılan Test Seti"
    raw_items: list[dict[str, Any]] = []

    if file is not None:
        filename = file.filename or "test.json"
        suffix = Path(filename).suffix.lower()
        if suffix not in {".json", ".txt"}:
            raise HTTPException(status_code=400, detail="Toplu test için .json veya .txt dosyası yükleyebilirsiniz.")
        raw_bytes = await file.read()
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Dosya boyutu 2 MB sınırını aşıyor.")
        text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
        if not text:
            raise HTTPException(status_code=400, detail="Yüklenen dosya boş.")
        dataset_name = filename

        if suffix == ".txt":
            raw_items = _split_multi_question_text(text)
        else:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail=f"JSON okunamadı: {exc}") from exc
            if isinstance(parsed, dict):
                parsed = [parsed]
            if not isinstance(parsed, list) or not parsed:
                raise HTTPException(status_code=400, detail="JSON dosyası en az bir soru içermelidir.")
            norm = _prepare_benchmark_items(parsed)
            raw_items = [
                {
                    "index": it["index"],
                    "topic": it["topic"],
                    "question": it["formatted_question"],
                    "question_preview": it["question_preview"],
                    "answer": it["correct_choice"],
                }
                for it in norm
            ]
    else:
        body = await request.json()
        raw_text = str(body.get("text") or "").strip()
        if not raw_text:
            raise HTTPException(status_code=400, detail="Lütfen çoklu soru metni yapıştırın.")
        raw_items = _split_multi_question_text(raw_text)

    if not raw_items:
        raise HTTPException(status_code=400, detail="Metinden soru ayrıştırılamadı.")

    return {
        "filename": dataset_name,
        "question_count": len(raw_items),
        "items": raw_items,
    }


@app.post("/api/benchmark")
async def run_benchmark(request: Request, file: UploadFile | None = File(default=None)) -> dict[str, Any]:
    """Evaluate a multi-question test set sequentially and score accuracy against optical answer key."""
    dataset_name = "Özel Test Seti"
    max_new_tokens = 64
    temperature = 0.0
    top_p = 0.9
    override_token: str | None = None
    override_url: str | None = None
    raw_answer_key: Any = None
    raw_user_answers: Any = None
    raw_list: list[Any] = []

    content_type = request.headers.get("content-type", "")

    if "application/json" in content_type:
        body = await request.json()
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Geçersiz JSON gövdesi.")

        max_new_tokens = int(body.get("max_new_tokens", 64))
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 0.9))
        override_token = body.get("hf_token")
        override_url = body.get("hf_endpoint_url")
        raw_answer_key = body.get("answer_key")
        raw_user_answers = body.get("user_answers")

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
            dataset_name = str(body.get("dataset_name") or "Yüklenen Test Seti")
    else:
        form = await request.form()
        use_sample = str(form.get("use_sample", "")).lower() in {"1", "true", "yes"}
        max_new_tokens = int(form.get("max_new_tokens", 64))
        temperature = float(form.get("temperature", 0.0))
        top_p = float(form.get("top_p", 0.9))
        override_token = str(form.get("hf_token")) if form.get("hf_token") else None
        override_url = str(form.get("hf_endpoint_url")) if form.get("hf_endpoint_url") else None
        if form.get("answer_key"):
            raw_answer_key = json.loads(str(form.get("answer_key")))
        if form.get("user_answers"):
            raw_user_answers = json.loads(str(form.get("user_answers")))

        if file is not None:
            filename = file.filename or "test.json"
            suffix = Path(filename).suffix.lower()
            if suffix not in {".json", ".txt"}:
                raise HTTPException(status_code=400, detail="Toplu test için .json veya .txt dosyası yüklenebilir.")
            raw_bytes = await file.read()
            if len(raw_bytes) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Dosya boyutu 2 MB sınırını aşıyor.")
            text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
            if suffix == ".txt":
                raw_list = _split_multi_question_text(text)
            else:
                try:
                    parsed = json.loads(text)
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
            raise HTTPException(status_code=400, detail="Lütfen bir test seti yükleyin, metin yapıştırın veya örnek testi seçin.")

    items = _prepare_benchmark_items(raw_list)
    answer_overrides = _resolve_answer_map(raw_answer_key, len(items))
    user_answer_map = _resolve_answer_map(raw_user_answers, len(items))

    for it in items:
        if it["index"] in answer_overrides:
            it["correct_choice"] = answer_overrides[it["index"]]

    scorable_items = [it for it in items if it["correct_choice"] is not None]
    if not scorable_items:
        raise HTTPException(
            status_code=400,
            detail="Cevap anahtarı boş görünüyor. Lütfen Optik Cevap Anahtarı üzerinden doğru şıkları işaretleyin.",
        )

    cloud_token, endpoint_url = get_cloud_config(override_token, override_url)
    is_cloud = bool(cloud_token) or _is_custom_endpoint(endpoint_url)
    is_local_live = bool(
        not is_cloud and MODEL_STATE.is_ready and MODEL_STATE.model is not None and MODEL_STATE.tokenizer is not None
    )

    results: list[dict[str, Any]] = []
    total_count = len(scorable_items)

    for item in scorable_items:
        item_choices = parse_choices(item["formatted_question"])
        if is_cloud:
            started = time.perf_counter()
            prompt = build_prompt(item["formatted_question"])
            raw_answer = await call_hf_inference_api(
                prompt=prompt,
                token=cloud_token,
                endpoint_url=endpoint_url,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            predicted = extract_predicted_choice(raw_answer, item_choices) or "-"
            latency_ms = round((time.perf_counter() - started) * 1000, 1)
        elif is_local_live:
            started = time.perf_counter()
            prompt = build_prompt(item["formatted_question"])
            raw_answer = _run_live_generation(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            predicted = extract_predicted_choice(raw_answer, item_choices) or "-"
            latency_ms = round((time.perf_counter() - started) * 1000, 1)
        else:
            predicted, latency_ms = _simulate_benchmark_prediction(item, total_count)
            chosen_text = item_choices.get(predicted, "")
            raw_answer = f"{predicted}) {chosen_text}".strip()

        user_choice = user_answer_map.get(item["index"])
        is_correct = predicted == item["correct_choice"]
        user_is_correct = (user_choice == item["correct_choice"]) if user_choice else None
        results.append(
            {
                "index": item["index"],
                "topic": item["topic"],
                "question_preview": item["question_preview"],
                "full_question": item["formatted_question"],
                "model_answer": raw_answer,
                "predicted_choice": predicted,
                "user_choice": user_choice,
                "user_is_correct": user_is_correct,
                "correct_choice": item["correct_choice"],
                "is_correct": is_correct,
                "latency_ms": latency_ms,
            }
        )

    correct_count = sum(1 for r in results if r["is_correct"])
    wrong_count = total_count - correct_count
    accuracy_percent = round((correct_count / total_count) * 100, 1)
    avg_latency_ms = round(sum(r["latency_ms"] for r in results) / total_count, 1)

    user_answered_count = sum(1 for r in results if r["user_choice"])
    user_correct_count = sum(1 for r in results if r["user_is_correct"]) if user_answered_count else None
    user_accuracy_percent = (
        round((user_correct_count / user_answered_count) * 100, 1) if user_answered_count and user_correct_count is not None else None
    )

    if is_cloud:
        mode = "cloud"
        device_label = "Bulut GPU"
        notice = None
    elif is_local_live:
        mode = "live"
        device_label = MODEL_STATE.device_label
        notice = None
    else:
        mode = "demo"
        device_label = MODEL_STATE.device_label
        notice = (
            f"Demo Simülasyon Modu: Bulut API veya CUDA GPU aktif olmadığı için {total_count} soruluk "
            "örnek simülasyon gösteriliyor."
        )

    return {
        "mode": mode,
        "dataset_name": dataset_name,
        "device_label": device_label,
        "notice": notice,
        "summary": {
            "total_questions": total_count,
            "correct_count": correct_count,
            "wrong_count": wrong_count,
            "accuracy_percent": accuracy_percent,
            "avg_latency_ms": avg_latency_ms,
            "user_answered_count": user_answered_count,
            "user_correct_count": user_correct_count,
            "user_accuracy_percent": user_accuracy_percent,
        },
        "results": results,
    }


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host=host, port=port, reload=False)
