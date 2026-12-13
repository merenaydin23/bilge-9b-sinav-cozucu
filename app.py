"""BİLGE-9B Turkish MMLU Exam Solver — Gradio Web Interface.

Loads ``EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA`` (base model:
``BILGEM-AI/Bilge-9B-base``) using Unsloth or PEFT, with a safe fallback
mode so the UI can be launched and tested on devices without a CUDA GPU.
"""

from __future__ import annotations

import inspect
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr

MODEL_ID = "EngineerEren/Bilge-9B-Turkish-MMLU-Sinav-LoRA"
BASE_MODEL_ID = "BILGEM-AI/Bilge-9B-base"
DATASET_ID = "alibayram/turkish_mmlu"
DEVELOPER_NAME = "EngineerEren"

DEVELOPER_URL = "https://huggingface.co/EngineerEren"
MODEL_URL = f"https://huggingface.co/{MODEL_ID}"
BASE_MODEL_URL = f"https://huggingface.co/{BASE_MODEL_ID}"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_ID}"

MAX_SEQ_LENGTH = 1024

EXAMPLE_QUESTIONS: list[list[str]] = [
    [
        "Aşağıdakilerden hangisi Kurtuluş Savaşı döneminde imzalanan ve Doğu Cephesi'ni kapatan antlaşmadır?\n"
        "A) Mudanya Ateşkes Antlaşması\n"
        "B) Gümrü Antlaşması\n"
        "C) Moskova Antlaşması\n"
        "D) Kars Antlaşması\n"
        "E) Ankara Antlaşması"
    ],
    [
        "Bir sınıftaki öğrencilerin %40'ı kızdır. Sınıfa 6 kız öğrenci daha katıldığında kızların oranı %50 olmaktadır. Buna göre başlangıçta sınıfta kaç öğrenci vardır?\n"
        "A) 20\n"
        "B) 24\n"
        "C) 30\n"
        "D) 36\n"
        "E) 40"
    ],
    [
        "Aşağıdaki edebi akımlardan hangisi 'sanat için sanat' anlayışını benimseyerek biçim kusursuzluğuna ve musikiye öncelik vermiştir?\n"
        "A) Realizm\n"
        "B) Natüralizm\n"
        "C) Parnasizm\n"
        "D) Toplumcu Gerçekçilik\n"
        "E) Egzistansiyalizm"
    ],
    [
        "Sürtünmesiz yatay bir düzlemde durmakta olan 4 kg kütleli cisme 20 N büyüklüğünde yatay bir kuvvet 3 saniye boyunca uygulanıyor. Buna göre cismin 3. saniye sonundaki hızı kaç m/s olur?\n"
        "A) 5\n"
        "B) 10\n"
        "C) 12\n"
        "D) 15\n"
        "E) 20"
    ],
]

CUSTOM_CSS = """
:root, .gradio-container {
    --body-background-fill: #D8F1FB !important;
    --background-fill-primary: #FFFFFF !important;
    --background-fill-secondary: #F0F9FF !important;
    --block-background-fill: #FFFFFF !important;
    --block-border-color: #BAE6FD !important;
    --block-label-background-fill: #E0F2FE !important;
    --block-label-text-color: #0369A1 !important;
    --block-title-text-color: #0F172A !important;
    --body-text-color: #0F172A !important;
    --body-text-color-subdued: #334155 !important;
    --color-accent: #0284C7 !important;
    --button-primary-background-fill: #0284C7 !important;
    --button-primary-background-fill-hover: #0369A1 !important;
    --button-primary-text-color: #FFFFFF !important;
    --button-secondary-background-fill: #E0F2FE !important;
    --button-secondary-background-fill-hover: #BAE6FD !important;
    --button-secondary-text-color: #0F172A !important;
    --input-background-fill: #FFFFFF !important;
    --input-border-color: #7DD3FC !important;
    --input-border-color-focus: #0284C7 !important;
}

body, .gradio-container {
    background-color: #D8F1FB !important;
    color: #0F172A !important;
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif !important;
}

.app-shell {
    max-width: 1120px !important;
    margin: 0 auto !important;
    padding: 20px 16px 36px 16px !important;
}

.hero-card, .surface-card {
    background: #FFFFFF !important;
    border: 1px solid #BAE6FD !important;
    border-radius: 16px !important;
    padding: 20px 24px !important;
    box-shadow: 0 6px 24px rgba(2, 132, 199, 0.08) !important;
    color: #0F172A !important;
}

.hero-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
}

.hero-title {
    margin: 0 0 6px 0;
    font-size: 1.7rem;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.02em;
}

.hero-subtitle {
    margin: 0;
    font-size: 0.98rem;
    line-height: 1.5;
    color: #334155;
}

.meta-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 14px;
}

.meta-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 12px;
    border-radius: 999px;
    background: #F0F9FF;
    border: 1px solid #BAE6FD;
    color: #0F172A;
    font-size: 0.85rem;
    font-weight: 600;
    text-decoration: none !important;
}

.meta-pill a {
    color: #0284C7 !important;
    font-weight: 700;
    text-decoration: none;
}

.meta-pill a:hover {
    text-decoration: underline;
}

.status-banner {
    margin-top: 14px;
    padding: 12px 16px;
    border-radius: 12px;
    font-size: 0.92rem;
    line-height: 1.5;
    font-weight: 500;
}

.status-ready {
    background: #ECFEFF;
    border: 1px solid #67E8F9;
    color: #0F172A;
}

.status-demo {
    background: #F0F9FF;
    border: 1px solid #7DD3FC;
    color: #0F172A;
}

.answer-badge {
    display: inline-block;
    padding: 8px 16px;
    border-radius: 10px;
    background: #0284C7;
    color: #FFFFFF;
    font-weight: 700;
    font-size: 1rem;
    margin-bottom: 10px;
}

.footer-note {
    text-align: center;
    color: #1E293B;
    font-size: 0.88rem;
    margin-top: 16px;
}

.footer-note a {
    color: #0284C7 !important;
    font-weight: 700;
    text-decoration: none;
}

.footer-note a:hover {
    text-decoration: underline;
}

label, .label-wrap span, .prose, .prose p, .prose li, .prose strong {
    color: #0F172A !important;
}

textarea, input {
    color: #0F172A !important;
    background-color: #FFFFFF !important;
}

button.primary {
    background: #0284C7 !important;
    color: #FFFFFF !important;
    border: none !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
}

button.primary:hover {
    background: #0369A1 !important;
}
"""


@dataclass
class ModelState:
    """Holds the runtime model handle and hardware availability status."""

    model: Any = None
    tokenizer: Any = None
    backend: str = "demo"
    device_label: str = "CPU / Demo Modu"
    is_ready: bool = False
    status_detail: str = ""


def load_model_safely() -> ModelState:
    """Load the LoRA fine-tuned BİLGE-9B model when CUDA is available.

    Never raises on CPU-only or missing-dependency environments so that the
    web UI remains accessible for layout, upload, and prompt testing.
    """
    try:
        import torch
    except Exception as exc:
        return ModelState(
            backend="demo",
            device_label="Python / Demo Modu (PyTorch yüklü değil)",
            is_ready=False,
            status_detail=(
                "PyTorch ortamda bulunamadı; arayüz güvenli Demo/Önizleme modunda açıldı. "
                f"Detay: {exc}"
            ),
        )

    if not torch.cuda.is_available():
        return ModelState(
            backend="demo",
            device_label="CPU / Demo Modu (CUDA GPU algılanmadı)",
            is_ready=False,
            status_detail=(
                "Bu cihazda CUDA destekli GPU bulunamadı. 9B parametreli modelin 4-bit "
                "çıkarımı (inference) için CUDA GPU gerekir; arayüz test ve dosya yükleme "
                "için Demo modunda çalışıyor."
            ),
        )

    gpu_name = torch.cuda.get_device_name(0)

    # 1. Preferred path: Unsloth FastLanguageModel (matches training stack)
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
            device_label=f"{gpu_name} (Unsloth 4-bit)",
            is_ready=True,
            status_detail=f"Model Unsloth 4-bit ile {gpu_name} üzerinde başarıyla yüklendi.",
        )
    except Exception as unsloth_exc:
        unsloth_error = str(unsloth_exc)

    # 2. Fallback path: Hugging Face Transformers + PEFT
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
            device_label=f"{gpu_name} (Transformers + PEFT)",
            is_ready=True,
            status_detail=(
                f"Model Transformers + PEFT ile {gpu_name} üzerinde yüklendi "
                f"(Unsloth atlandı: {unsloth_error})."
            ),
        )
    except Exception as peft_exc:
        return ModelState(
            backend="demo",
            device_label=f"{gpu_name} (Model Yüklenemedi - Demo Modu)",
            is_ready=False,
            status_detail=(
                "CUDA GPU algılandı ancak model yüklenirken hata oluştu; arayüz Demo modunda "
                f"açıldı. Unsloth hatası: {unsloth_error} | PEFT hatası: {peft_exc}"
            ),
        )


def _format_json_record(record: dict[str, Any]) -> str:
    """Convert a single JSON question dictionary into formatted Turkish exam text."""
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


def parse_uploaded_file(file_obj: Any) -> tuple[str, str]:
    """Read an uploaded .txt or .json file and return (question_text, status_note)."""
    if file_obj is None:
        return "", "Henüz dosya seçilmedi."

    file_path = Path(file_obj.name if hasattr(file_obj, "name") else str(file_obj))
    if not file_path.exists():
        return "", "Yüklenen dosya okunamadı."

    suffix = file_path.suffix.lower()
    try:
        raw_content = file_path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        raw_content = file_path.read_text(encoding="utf-8-sig", errors="replace").strip()

    if not raw_content:
        return "", f"`{file_path.name}` dosyası boş görünüyor."

    if suffix == ".txt":
        return raw_content, f"`{file_path.name}` (.txt) başarıyla yüklendi."

    if suffix == ".json":
        try:
            parsed = json.loads(raw_content)
        except json.JSONDecodeError as exc:
            return raw_content, f"JSON ayrıştırma hatası ({exc}); ham metin kutuya aktarıldı."

        if isinstance(parsed, dict):
            return _format_json_record(parsed), f"`{file_path.name}` (.json) başarıyla yüklendi."

        if isinstance(parsed, list) and parsed:
            first_item = parsed[0]
            formatted = (
                _format_json_record(first_item)
                if isinstance(first_item, dict)
                else str(first_item)
            )
            extra = (
                f" (Dosyada {len(parsed)} soru bulundu, ilk soru yüklendi.)"
                if len(parsed) > 1
                else ""
            )
            return formatted, f"`{file_path.name}` (.json) başarıyla yüklendi.{extra}"

        return raw_content, f"`{file_path.name}` okundu ancak soru alanı algılanamadı."

    return raw_content, f"Desteklenen uzantılar `.txt` ve `.json` şeklindedir (`{file_path.name}` ham metin olarak okundu)."


def build_prompt(question_text: str) -> str:
    """Create the exact Turkish multiple-choice prompt used during QLoRA fine-tuning."""
    return (
        "Aşağıdaki çoktan seçmeli sınav sorusunu incele ve kesin doğru cevabı ver.\n\n"
        f"{question_text.strip()}\n\n"
        "Doğru Cevap:"
    )


def extract_predicted_choice(response_text: str) -> str | None:
    """Extract the leading multiple-choice letter (A-E) if present."""
    patterns = (
        r"(?:Doğru\s*Cevap|Cevap|Yanıt)\s*[:\-]?\s*\**\s*([A-E])\b",
        r"^\s*\**\s*([A-E])(?:[\)\.\:\s]|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, response_text, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            return match.group(1).upper()
    return None


def solve_question(
    question_text: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    state: ModelState,
) -> tuple[str, str]:
    """Run model inference on the exam question or return a safe demo preview."""
    cleaned = (question_text or "").strip()
    if not cleaned:
        return (
            "<div class='status-banner status-demo'>Lütfen önce bir soru yazın, "
            "hazır örneklerden birini seçin veya <code>.txt</code> / <code>.json</code> dosyası yükleyin.</div>",
            "",
        )

    prompt = build_prompt(cleaned)

    if not state.is_ready or state.model is None or state.tokenizer is None:
        badge_html = (
            "<div class='status-banner status-demo'>"
            "<strong>Demo / Önizleme Modu:</strong> CUDA GPU veya model ağırlıkları aktif olmadığı için "
            "canlı model çıkarımı çalıştırılmadı. Aşağıda modele gönderilecek formatlı istem (prompt) önizlemesi yer alır."
            "</div>"
        )
        preview = (
            f"### Durum\n{state.status_detail}\n\n"
            "### Modele Gönderilecek İstek (Prompt Önizlemesi)\n"
            f"```text\n{prompt}\n```"
        )
        return badge_html, preview

    try:
        import torch

        inputs = state.tokenizer(prompt, return_tensors="pt")
        device = next(state.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        do_sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": do_sample,
            "pad_token_id": state.tokenizer.pad_token_id or state.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)

        with torch.no_grad():
            outputs = state.model.generate(**inputs, **gen_kwargs)

        prompt_len = inputs["input_ids"].shape[-1]
        generated_tokens = outputs[0][prompt_len:]
        answer_text = state.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

        if not answer_text:
            answer_text = "Model boş yanıt üretti. Lütfen maksimum token sayısını artırarak tekrar deneyin."

        choice = extract_predicted_choice(answer_text)
        if choice:
            badge_html = f"<div class='answer-badge'>Tahmin Edilen Şık: {choice}</div>"
        else:
            badge_html = "<div class='answer-badge'>Yanıt Üretildi</div>"

        return badge_html, answer_text
    except Exception as exc:
        error_html = (
            "<div class='status-banner status-demo'>"
            f"<strong>Çıkarım Hatası:</strong> Yanıt üretilirken bir sorun oluştu: <code>{exc}</code>"
            "</div>"
        )
        return error_html, ""


def create_interface(state: ModelState) -> tuple[gr.Blocks, dict[str, Any]]:
    """Build the Gradio Blocks UI and return (blocks, theme_kwargs)."""
    theme = gr.themes.Soft(
        primary_hue="sky",
        secondary_hue="sky",
        neutral_hue="slate",
    )

    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: dict[str, Any] = {"title": "BİLGE-9B | Türkçe Sınav Çözücü"}
    launch_style_kwargs: dict[str, Any] = {}

    if "theme" in blocks_params:
        blocks_kwargs["theme"] = theme
    else:
        launch_style_kwargs["theme"] = theme

    if "css" in blocks_params:
        blocks_kwargs["css"] = CUSTOM_CSS
    else:
        launch_style_kwargs["css"] = CUSTOM_CSS

    status_class = "status-ready" if state.is_ready else "status-demo"
    status_prefix = "Model Hazır" if state.is_ready else "Güvenli Demo Modu"

    with gr.Blocks(**blocks_kwargs) as demo:
        with gr.Column(elem_classes=["app-shell"]):
            gr.HTML(
                f"""
                <div class="hero-card">
                    <div class="hero-header">
                        <div>
                            <h1 class="hero-title">BİLGE-9B Türkçe Sınav Çözücü</h1>
                            <p class="hero-subtitle">
                                TÜBİTAK BİLGEM temel modeli üzerine <code>alibayram/turkish_mmlu</code> veri setiyle
                                QLoRA ince ayarı yapılmış çoktan seçmeli Türkçe sınav soru çözüm arayüzü.
                            </p>
                        </div>
                    </div>
                    <div class="meta-pills">
                        <span class="meta-pill">Geliştirici: <a href="{DEVELOPER_URL}" target="_blank" rel="noopener noreferrer">{DEVELOPER_NAME}</a></span>
                        <span class="meta-pill">LoRA Modeli: <a href="{MODEL_URL}" target="_blank" rel="noopener noreferrer">{MODEL_ID}</a></span>
                        <span class="meta-pill">Temel Model: <a href="{BASE_MODEL_URL}" target="_blank" rel="noopener noreferrer">{BASE_MODEL_ID}</a></span>
                        <span class="meta-pill">Veri Seti: <a href="{DATASET_URL}" target="_blank" rel="noopener noreferrer">{DATASET_ID}</a></span>
                    </div>
                    <div class="status-banner {status_class}">
                        <strong>{status_prefix} ({state.device_label}):</strong> {state.status_detail}
                    </div>
                </div>
                """
            )

            with gr.Row(equal_height=False):
                with gr.Column(scale=6, elem_classes=["surface-card"]):
                    question_input = gr.Textbox(
                        label="Soru ve Şıklar",
                        placeholder=(
                            "Soruyu ve A, B, C, D, E şıklarını buraya yapıştırın...\n\n"
                            "Örnek:\n"
                            "Türkiye'nin başkenti neresidir?\n"
                            "A) İstanbul\nB) Ankara\nC) İzmir\nD) Bursa\nE) Antalya"
                        ),
                        lines=9,
                    )

                    file_upload = gr.File(
                        label="Veya Soru Dosyası Yükleyin (.txt / .json)",
                        file_types=[".txt", ".json"],
                        type="filepath",
                    )
                    file_status = gr.Markdown(value="", visible=True)

                    with gr.Accordion("Gelişmiş Üretim Ayarları", open=False):
                        max_tokens_slider = gr.Slider(
                            minimum=32,
                            maximum=512,
                            value=192,
                            step=16,
                            label="Maksimum Yeni Token (max_new_tokens)",
                        )
                        temperature_slider = gr.Slider(
                            minimum=0.0,
                            maximum=1.0,
                            value=0.1,
                            step=0.05,
                            label="Sıcaklık (temperature — 0 daha tutarlı sonuç verir)",
                        )
                        top_p_slider = gr.Slider(
                            minimum=0.1,
                            maximum=1.0,
                            value=0.9,
                            step=0.05,
                            label="Top-P",
                        )

                    with gr.Row():
                        clear_btn = gr.Button("Temizle", variant="secondary")
                        solve_btn = gr.Button("Soruyu Çöz", variant="primary")

                with gr.Column(scale=5, elem_classes=["surface-card"]):
                    answer_badge = gr.HTML(
                        value="<div class='status-banner status-demo'>Çözüm sonucu burada görüntülenecek.</div>"
                    )
                    answer_output = gr.Markdown(
                        label="Model Çözümü",
                        value="Bir soru girip **Soruyu Çöz** butonuna tıklayın veya aşağıdan hazır bir örnek seçin.",
                    )

            with gr.Column(elem_classes=["surface-card"]):
                gr.Examples(
                    examples=EXAMPLE_QUESTIONS,
                    inputs=[question_input],
                    label="Tek Tıkla Test İçin Hazır Türkçe Sınav Soruları",
                    examples_per_page=4,
                )

            gr.HTML(
                f"""
                <div class="footer-note">
                    Geliştirici: <a href="{DEVELOPER_URL}" target="_blank" rel="noopener noreferrer">{DEVELOPER_NAME}</a>
                    &nbsp;•&nbsp;
                    Model: <a href="{MODEL_URL}" target="_blank" rel="noopener noreferrer">{MODEL_ID}</a>
                    &nbsp;•&nbsp;
                    Lisans: CC-BY-NC-4.0
                </div>
                """
            )

        file_upload.change(
            fn=parse_uploaded_file,
            inputs=[file_upload],
            outputs=[question_input, file_status],
        )

        solve_btn.click(
            fn=lambda q, m, t, p: solve_question(q, m, t, p, state),
            inputs=[question_input, max_tokens_slider, temperature_slider, top_p_slider],
            outputs=[answer_badge, answer_output],
        )

        clear_btn.click(
            fn=lambda: (
                "",
                None,
                "",
                "<div class='status-banner status-demo'>Çözüm sonucu burada görüntülenecek.</div>",
                "Bir soru girip **Soruyu Çöz** butonuna tıklayın veya aşağıdan hazır bir örnek seçin.",
            ),
            inputs=[],
            outputs=[question_input, file_upload, file_status, answer_badge, answer_output],
        )

    return demo, launch_style_kwargs


MODEL_STATE = load_model_safely()
demo, LAUNCH_STYLE_KWARGS = create_interface(MODEL_STATE)

if __name__ == "__main__":
    server_name = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    server_port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    demo.launch(
        server_name=server_name,
        server_port=server_port,
        **LAUNCH_STYLE_KWARGS,
    )
