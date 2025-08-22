# main.py (Offline Multilingual Chatbot with Quantization + Warmup + Timing Report)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    M2M100ForConditionalGeneration,
    M2M100Tokenizer,
)
from peft import PeftModel
from langdetect import detect, DetectorFactory
import torch
import functools
import os
import time

# ---------------------------- Performance knobs ----------------------------
# On CPU, sometimes fewer threads are better → try small values if system is slow
torch.set_num_threads(min(4, max(1, os.cpu_count() // 2)))
torch.set_num_interop_threads(min(4, max(1, os.cpu_count() // 2)))

# Make langdetect deterministic
DetectorFactory.seed = 0

# ---------------------------- Request Model ----------------------------
class ChatRequest(BaseModel):
    message: str

# ---------------------------- FastAPI App ----------------------------
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------- Config ----------------------------
TRANSLATE_MAX_NEW_TOKENS = 60   # reduced further for speed
GENERATE_MAX_NEW_TOKENS  = 70

# ---------------------------- Helper: Quantization ----------------------------
def quantize_model(model, name="model"):
    try:
        print(f"Applying dynamic quantization on {name} ...")
        model = torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
        print(f"{name} quantized.")
    except Exception as e:
        print(f"[warn] Quantization failed for {name}: {e}")
    return model

# ---------------------------- Load Translation Model ----------------------------
print("Loading translation model (M2M100) ...")
m2m_model_id = "facebook/m2m100_418M"
m2m_tokenizer = M2M100Tokenizer.from_pretrained(m2m_model_id, local_files_only=True)
m2m_model = M2M100ForConditionalGeneration.from_pretrained(
    m2m_model_id, local_files_only=True
)

use_cuda = torch.cuda.is_available()
trans_device = torch.device("cuda" if use_cuda else "cpu")
if not use_cuda:
    m2m_model = quantize_model(m2m_model, "M2M100")  # quantize on CPU
m2m_model = m2m_model.to(trans_device).eval()
print(f"Translation model ready on {trans_device}.")

# ---------------------------- Translation helpers ----------------------------
@functools.lru_cache(maxsize=512)
def detect_lang_safe(text: str, fallback: str = "en") -> str:
    try:
        return detect(text) or fallback
    except Exception:
        return fallback

@functools.lru_cache(maxsize=256)
def _lang_code_id(tgt_lang: str) -> int:
    return m2m_tokenizer.lang_code_to_id[tgt_lang]

def translate(text: str, src_lang: str, tgt_lang: str) -> str:
    if not text or src_lang == tgt_lang:
        return text
    try:
        m2m_tokenizer.src_lang = src_lang
        encoded = m2m_tokenizer(text, return_tensors="pt").to(trans_device)
        max_len = min(256, encoded["input_ids"].shape[1] + TRANSLATE_MAX_NEW_TOKENS)
        with torch.inference_mode():
            generated = m2m_model.generate(
                **encoded,
                forced_bos_token_id=_lang_code_id(tgt_lang),
                max_new_tokens=TRANSLATE_MAX_NEW_TOKENS,
                max_length=max_len,
                num_beams=1,
                do_sample=False,
                use_cache=True,
                early_stopping=True,
            )
        return m2m_tokenizer.decode(generated[0], skip_special_tokens=True)
    except Exception as e:
        print(f"[warn] Translation failed ({src_lang}->{tgt_lang}): {e}")
        return text

def to_english(text: str, src_lang: str) -> str:
    return translate(text, src_lang, "en")

def from_english(text: str, tgt_lang: str) -> str:
    return translate(text, "en", tgt_lang)

# ---------------------------- Load Base LLM ----------------------------
print("Loading base chatbot model (TinyLlama) ...")
base_model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    local_files_only=True,
    device_map="auto" if use_cuda else {"": "cpu"},
    torch_dtype=(torch.float16 if use_cuda else torch.float32),
    low_cpu_mem_usage=True,
)
if not use_cuda:
    base_model = quantize_model(base_model, "TinyLlama")  # quantize on CPU
gen_device = next(base_model.parameters()).device
print(f"Base model loaded on {gen_device}.")

print("Loading tokenizer ...")
tokenizer = AutoTokenizer.from_pretrained(base_model_name, local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# Optional LoRA
adapter_path = "my-tinyllama-adapter"
model = base_model
try:
    model = PeftModel.from_pretrained(base_model, adapter_path)
    print("LoRA adapter loaded.")
except Exception as e:
    print(f"[warn] Failed to load LoRA adapter. Using base model. {e}")

model.eval()

# ---------------------------- Warmup (avoid first slow request) ----------------------------
print("Running warmup ...")
_ = translate("hello", "en", "hi")
dummy = tokenizer("Hello", return_tensors="pt").to(gen_device)
with torch.inference_mode():
    _ = model.generate(**dummy, max_new_tokens=5)
print("Warmup done.")

# ---------------------------- API ----------------------------
@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/generate")
async def generate_response(request: ChatRequest):
    original_text = request.message.strip()
    if not original_text:
        raise HTTPException(status_code=400, detail="Empty message.")

    try:
        timings = {}

        t0 = time.time()
        src_lang = detect_lang_safe(original_text)
        timings["lang_detect"] = time.time() - t0

        t1 = time.time()
        english_query = to_english(original_text, src_lang)
        timings["input_translation"] = time.time() - t1

        t2 = time.time()
        prompt = f"### Question: {english_query}\n### Answer:"
        inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(gen_device)
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=GENERATE_MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                num_beams=1,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
                early_stopping=True,
            )
        timings["generation"] = time.time() - t2

        full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer_marker = "### Answer:"
        final_answer_en = full_text.split(answer_marker, 1)[-1].strip() or "I couldn’t generate a response."

        t3 = time.time()
        final_answer = from_english(final_answer_en, src_lang)
        timings["output_translation"] = time.time() - t3

        total_time = sum(timings.values())
        print("\n⏱️ Timing Report:")
        for step, t in timings.items():
            print(f" - {step}: {t:.2f} sec")
        print(f" - TOTAL: {total_time:.2f} sec\n")

        return {
            "success": True,
            "data": {"response": final_answer},
            "meta": {"detected_language": src_lang, "timings": timings}
        }

    except Exception as e:
        print(f"❌ Error during generation: {e}")
        raise HTTPException(status_code=500, detail="Internal error.")
