# Colab notebook cells — paste into Colab one at a time

> Runtime → Change runtime type → **T4 GPU** before doing anything.

---

## Cell 1 — Install dependencies (~1 min)

```python
!pip install -q -U transformers peft trl bitsandbytes accelerate datasets
```

Restart runtime if Colab prompts you to.

---

## Cell 2 — Log in to Hugging Face

```python
from huggingface_hub import login
login()
```

Get your token at https://huggingface.co/settings/tokens (create one with **Read** access),
paste it into the prompt that appears.

---

## Cell 3 — Load Gemma 2B in 4-bit (~1–2 min, downloads weights)

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL_ID = "google/gemma-2-2b-it"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)
print("Loaded. GPU memory used:")
!nvidia-smi --query-gpu=memory.used --format=csv
```

---

## Cell 4 — Baseline inference (save the "before" answers)

```python
def generate(prompt, max_new_tokens=150):
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages, return_tensors="pt", add_generation_prompt=True
    ).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            inputs, max_new_tokens=max_new_tokens, do_sample=False
        )
    return tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)

TEST_PROMPTS = [
    "Explain photosynthesis to a 5-year-old.",
    "Write a haiku about debugging.",
    "What's the capital of Australia?",
]

baseline = {}
for p in TEST_PROMPTS:
    baseline[p] = generate(p)
    print(f"Q: {p}\nA: {baseline[p]}\n{'-'*60}")
```

---

## Cell 5 — Load + format the dataset (500 instruction examples)

```python
from datasets import load_dataset

ds = load_dataset("databricks/databricks-dolly-15k", split="train[:500]")

def format_example(ex):
    user_msg = ex["instruction"]
    if ex["context"]:
        user_msg += "\n\n" + ex["context"]
    messages = [
        {"role": "user", "content": user_msg},
        {"role": "model", "content": ex["response"]},
    ]
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}

ds = ds.map(format_example, remove_columns=ds.column_names)
print(ds[0]["text"][:600])
print("---")
print(f"Total examples: {len(ds)}")
```

---

## Cell 6 — Configure LoRA + trainer, then train (~5–10 min)

```python
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

sft_config = SFTConfig(
    output_dir="./gemma-lora-out",
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    logging_steps=10,
    save_strategy="no",
    optim="paged_adamw_8bit",
    bf16=True,
    max_seq_length=512,
    dataset_text_field="text",
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    train_dataset=ds,
    peft_config=lora_config,
    args=sft_config,
)

trainer.train()
```

Watch the **loss** column drop. If it goes from ~2.x → ~1.x, you're training successfully.

---

## Cell 7 — Re-run the same prompts and compare

```python
trained = {p: generate(p) for p in TEST_PROMPTS}

for p in TEST_PROMPTS:
    print(f"Q: {p}")
    print(f"BEFORE: {baseline[p]}")
    print(f"AFTER : {trained[p]}")
    print("=" * 60)
```

---

## Cell 8 — Save the adapter

```python
trainer.model.save_pretrained("./gemma-lora-adapter")
!du -sh ./gemma-lora-adapter
```

You'll see the adapter is tiny — a few MB. The original model is untouched.

You can download it from the Colab file browser (left sidebar → folder icon) or push it to
your Hugging Face account with `trainer.model.push_to_hub("your-name/gemma-2b-dolly-lora")`.
