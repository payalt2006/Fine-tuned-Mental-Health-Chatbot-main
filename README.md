# MindTune AI: A Fine-Tuned LLM for Mental Health Support 🧠🌱

MindTune AI is an open-source framework and research project focused on fine-tuning state-of-the-art Large Language Models (LLMs) to provide empathetic, supportive, and context-aware responses for mental health guidance. By utilizing advanced optimization techniques, MindTune AI adapts models like Microsoft's Phi-2 and Meta's Llama 3.2 1B to engage in helpful, supportive dialogues.

---

## 🚀 Key Features

*   **Multi-Model Support:** Scripts pre-configured for fine-tuning Microsoft **Phi-2** and Meta **Llama-3.2-1B-Instruct**.
*   **Resource-Efficient Fine-Tuning:** Implements **QLoRA (4-bit Quantization)** and **PEFT (Parameter-Efficient Fine-Tuning)** to minimize VRAM requirements, enabling local fine-tuning on consumer-grade GPUs.
*   **Lamini Integration:** Includes cloud fine-tuning scripts leveraging the **Lamini API** for high-performance model tuning.
*   **Empathetic Dataset Training:** Designed to train on datasets curated for counseling and clinical consultation, including `mental_health_counseling_conversations` and `ChatDoctor`.
*   **Optimized Training Pipeline:** Utilizes gradient checkpointing, cosine learning rate schedules, and paged optimizers to ensure stable and fast training convergence.

---

## 📂 Repository Structure

*   [`finetuning.py`](file:///c:/Users/himan/Downloads/Fine-tuned-Mental-Health-Chatbot-main-main/Fine-tuned-Mental-Health-Chatbot-main-main/finetuning.py): Preprocesses the dataset and performs 4-bit QLoRA fine-tuning on `microsoft/phi-2` using Hugging Face's `transformers`, `peft`, and `trl`.
*   [`finetune_llama3_1b.py`](file:///c:/Users/himan/Downloads/Fine-tuned-Mental-Health-Chatbot-main-main/Fine-tuned-Mental-Health-Chatbot-main-main/finetune_llama3_1b.py): Fine-tunes `meta-llama/Llama-3.2-1B-Instruct` on the `ChatDoctor` dataset using the Lamini platform.
*   [`README.md`](file:///c:/Users/himan/Downloads/Fine-tuned-Mental-Health-Chatbot-main-main/Fine-tuned-Mental-Health-Chatbot-main-main/README.md): Documentation of the project's setup, usage, and training process.

---

## 🛠️ Tech Stack & Dependencies

*   **Frameworks:** PyTorch, Hugging Face Transformers, Hugging Face PEFT, TRL (Transformer Reinforcement Learning)
*   **Fine-Tuning Methods:** LoRA (Low-Rank Adaptation), QLoRA (4-bit Quantization via BitsAndBytes)
*   **Cloud Training Platform:** Lamini API (for Llama 3.2 fine-tuning)
*   **Datasets:** `Amod/mental_health_counseling_conversations`, `xDAN-datasets/ChatDoctor_chatdoctor_7k`

---

## 🔧 Setup & Installation

### 1️⃣ Clone the Repository
```sh
git clone https://github.com/payalt2006/MindTune-AI-A-Fine-Tuned-LLM-for-Mental-Health-Support.git
cd MindTune-AI-A-Fine-Tuned-LLM-for-Mental-Health-Support
```

### 2️⃣ Install Dependencies
Ensure you have Python 3.8+ and PyTorch installed, then run:
```sh
pip install torch peft bitsandbytes transformers trl accelerate einops tqdm scipy pandas datasets lamini
```

### 3️⃣ Authenticate with Hugging Face
For access to gated models or downloading models from Hugging Face:
```python
from huggingface_hub import interpreter_login
interpreter_login()
```

---

## 💡 How to Run Fine-Tuning

### Option A: Local QLoRA Training (Phi-2)
To run the local fine-tuning pipeline for Microsoft Phi-2, execute the following command:
```sh
python finetuning.py
```
This script will:
1. Load the `Amod/mental_health_counseling_conversations` dataset.
2. Format dialogues into instructions using the prompt template `[INST] {question} [/INST] {answer}`.
3. Quantize the model using 4-bit config (`nf4`, double quantization).
4. Configure LoRA adapters targetting layers `Wqkv`, `fc1`, and `fc2`.
5. Initiate training using `SFTTrainer`.

### Option B: Cloud Fine-Tuning via Lamini (Llama 3.2 1B)
To run cloud-based training for Llama 3.2 1B Instruct on the ChatDoctor dataset:
1. Open [`finetune_llama3_1b.py`](file:///c:/Users/himan/Downloads/Fine-tuned-Mental-Health-Chatbot-main-main/Fine-tuned-Mental-Health-Chatbot-main-main/finetune_llama3_1b.py) and update the API key:
   ```python
   lamini.api_key = "your_lamini_api_key"
   ```
2. Execute the script:
   ```sh
   python finetune_llama3_1b.py
   ```
