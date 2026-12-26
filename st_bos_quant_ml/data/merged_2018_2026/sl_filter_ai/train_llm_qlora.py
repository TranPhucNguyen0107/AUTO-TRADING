"""
PHA 3 — Script Fine-Tune LLM v3 (Qwen2.5-3B-Instruct + QLoRA 4-bit) trên bộ dữ liệu CoT + Ký ức SL 8 năm:
  - llm_sl_v3_train.jsonl (Train <= 2023, Zero Leakage, kèm Top-3 ca SL lịch sử & Derivatives & BTC Context)
  - llm_sl_v3_val.jsonl

Chạy trên Google Colab GPU T4 (~12 phút):
  1. Upload 3 file: train_llm_qlora.py, llm_sl_v3_train.jsonl, llm_sl_v3_val.jsonl lên Colab.
  2. !pip install -q unsloth trl datasets
  3. !python train_llm_qlora.py
  4. Tải GGUF (q4_k_m, ~1.9GB) về máy -> nạp vào Ollama:
       ollama create k6e5-sl-filter-v3 -f Modelfile
  5. Trong bot Python dùng Hybrid 2 tầng (Tầng 1 <3ms, Tầng 2 LLM chỉ phân xử vùng xám):
       SLGatekeeper(backend="hybrid_v3", llm_model="k6e5-sl-filter-v3:latest", llm_base_url="http://localhost:11434/v1")
"""
from datasets import load_dataset
from unsloth import FastLanguageModel
from trl import SFTConfig, SFTTrainer

MODEL_NAME = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
TRAIN_FILE = "llm_sl_v3_train.jsonl"
VAL_FILE = "llm_sl_v3_val.jsonl"
OUT_DIR = "qwen25_3b_k6e5_sl_filter_v3"


def main():
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=1536,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    ds = load_dataset("json", data_files={"train": TRAIN_FILE, "validation": VAL_FILE})

    def format_chat(batch):
        texts = [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            for msgs in batch["messages"]
        ]
        return {"text": texts}

    ds = ds.map(format_chat, batched=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        args=SFTConfig(
            output_dir=OUT_DIR,
            dataset_text_field="text",
            max_seq_length=1536,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8,
            warmup_steps=30,
            num_train_epochs=2,
            learning_rate=2e-4,
            fp16=True,
            logging_steps=25,
            eval_strategy="steps",
            eval_steps=100,
            save_strategy="epoch",
            optim="adamw_8bit",
            seed=42,
        ),
    )
    trainer.train()

    model.save_pretrained_gguf(OUT_DIR + "_gguf", tokenizer, quantization_method="q4_k_m")
    print(f"[DONE] Đã xuất model GGUF LM v3 tại: {OUT_DIR}_gguf")


if __name__ == "__main__":
    main()
