# Fine-tuning concepts — the 10-minute version

## 1. What is fine-tuning, really?

A pretrained LLM (like Gemma) has already learned language, facts, reasoning, code, etc. from trillions of tokens of internet text. Fine-tuning means **continuing that training on a much smaller, curated dataset** so the model leans toward a specific behavior, style, format, or domain.

It does **not** teach the model new facts well. It teaches it **patterns of response** — tone, format, how to follow your instructions, your tags, your JSON schema, etc.

> **Rule of thumb:** Fine-tune for *behavior*. Use RAG for *knowledge*. Use prompting first, always.

## 2. When to fine-tune (and when not to)

| Situation | Try first |
|---|---|
| "Answer questions about my docs" | **RAG**, not fine-tune |
| "Always reply in this exact JSON schema" | Prompt + JSON mode, then fine-tune if needed |
| "Match my brand voice / a specific style" | **Fine-tune** |
| "Get good at a narrow task with cheap inference" | **Fine-tune a small model** |
| "Know the latest news" | RAG, never fine-tune |

## 3. Full vs. LoRA vs. QLoRA

**Full fine-tuning:** update *every weight* in the model. Highest quality, needs huge GPU memory, makes a full-size copy of the model. For a 2B model that's ~8 GB of weights × 4 (gradients + optimizer state) ≈ 32+ GB VRAM. Not happening on a free T4.

**LoRA (Low-Rank Adaptation):** freeze the whole base model. Add tiny "adapter" matrices next to the attention layers and only train *those*. The adapter is ~0.1–1% the size of the model. Same quality as full fine-tuning for most tasks, 10–100× cheaper. We save a few MB instead of a few GB.

**QLoRA:** LoRA, but also load the frozen base model in **4-bit** quantization to save memory. This is what makes Gemma-2B fine-tunable on a free 16 GB T4 GPU.

```
   Full FT:  [████████████████████] all 2B weights updated  → 32+ GB VRAM
   LoRA:     [....🟦.🟦....🟦......] ~5M weights updated   → 10+ GB VRAM
   QLoRA:    [....🟦.🟦....🟦......] base in 4-bit          → 5-6 GB VRAM
```

## 4. The knobs that matter

- **Rank (`r`)** — size of the LoRA adapter. Common: 8, 16, 32. Higher = more capacity, more memory.
- **Alpha (`lora_alpha`)** — scaling factor. Common starting point: `alpha = 2 × r`.
- **Target modules** — which layers get adapters. For Gemma: `q_proj`, `k_proj`, `v_proj`, `o_proj` (attention projections).
- **Learning rate** — for LoRA, ~`2e-4` is a good default (much higher than full FT).
- **Epochs** — passes over the dataset. 1–3 is usually enough. **More is not better** — you'll overfit.
- **Batch size** — how many examples per gradient step. On T4, start with 1–2 and use *gradient accumulation* to simulate larger.

## 5. The dataset format

Instruction tuning needs pairs of (input → desired output). The format we'll use:

```json
{"instruction": "Summarize this in one sentence.",
 "input": "Long passage of text...",
 "output": "A short one-sentence summary."}
```

The trainer wraps these in Gemma's chat template:
```
<start_of_turn>user
Summarize this in one sentence.
Long passage of text...<end_of_turn>
<start_of_turn>model
A short one-sentence summary.<end_of_turn>
```

**Garbage in → garbage out.** 100 high-quality examples beat 10,000 noisy ones.

## 6. What success looks like (and how to check)

- **Training loss** should drop and roughly plateau. If it's still falling fast at the end, train longer. If it's flat from step 1, your learning rate is wrong.
- **Eval:** run a fixed set of prompts before and after. *Look at the outputs by eye* — automated metrics lie at this scale.
- **Overfitting smell:** model parrots training examples verbatim, even when prompted differently. Solution: fewer epochs, more data, or lower rank.

## 7. Mental model for what we're about to do

```
   gemma-2-2b-it (pretrained, frozen)
            │
            ▼
   load in 4-bit  ──► attach LoRA adapters (~5M trainable params)
            │
            ▼
   feed it ~500 instruction examples for 1 epoch
            │
            ▼
   save the adapter (few MB)
            │
            ▼
   reload base + adapter → run inference → compare to baseline
```

That's the whole game.
