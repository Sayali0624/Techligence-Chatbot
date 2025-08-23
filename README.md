# 🤖 Techligence Multilingual Chatbot  

An **offline multilingual chatbot** built with **FastAPI**, **TinyLlama**, and **M2M100 translation model**.  
The chatbot supports multiple languages (e.g., English, Marathi, Hindi) and responds in the same language the user sends messages in.  

---

## 🚀 Features
- 🌐 **Multilingual Support** (auto-detects input language)  
- 🔄 **Offline Translation** using **M2M100**  
- 🧠 **Chat Generation** with **TinyLlama (with optional LoRA fine-tuning)**  
- ⚡ **Optimized for faster responses** (~2-3 minutes on CPU)  
- 🖥️ **FastAPI-based API** for easy integration  

---

## 📦 Requirements

- Python **3.9+**
- Git
- Virtual environment (recommended)

---

## ⚙️ Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/Sayali0624/Techligence-Chatbot.git
cd Techligence-Chatbot/chat-bot backend

### 2. Create & activate a virtual environment
python -m venv venv
# On Windows
venv\Scripts\activate
# On Linux/Mac
source venv/bin/activate

### 3. Install dependencies
pip install -r requirements.txt

### 4. Download Models (First Time Only)
Ensure Hugging Face models are cached locally. Run this once with internet:

python -c "from transformers import AutoTokenizer, AutoModelForCausalLM, M2M100ForConditionalGeneration, M2M100Tokenizer; \
AutoTokenizer.from_pretrained('TinyLlama/TinyLlama-1.1B-Chat-v1.0'); \
AutoModelForCausalLM.from_pretrained('TinyLlama/TinyLlama-1.1B-Chat-v1.0'); \
M2M100Tokenizer.from_pretrained('facebook/m2m100_418M'); \
M2M100ForConditionalGeneration.from_pretrained('facebook/m2m100_418M')"

### 5. Run the FastAPI server
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

Server will run at:
👉 http://localhost:8000
