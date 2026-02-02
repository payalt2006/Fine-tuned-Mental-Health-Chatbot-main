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
