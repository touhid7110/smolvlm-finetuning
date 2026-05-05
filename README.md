# Fine-Tuning Guide: SmolVLM Form Extraction

---

## 1. What Method We Used — LoRA (Low-Rank Adaptation)

We used **LoRA** (Low-Rank Adaptation), a **parameter-efficient fine-tuning (PEFT)** method, applied on top of the frozen `SmolVLM-256M-Instruct` model in **fp16 precision**.

### Our Exact Configuration

| Setting | Value | Reason |
|---|---|---|
| Base model | `HuggingFaceTB/SmolVLM-256M-Instruct` | Smallest SmolVLM variant; fits in 4 GB VRAM |
| Precision | fp16 | 940MX (CUDA 5.0 Maxwell) has no bitsandbytes 4-bit support |
| LoRA rank `r` | 8 | Good balance of capacity vs. parameter count |
| LoRA alpha | 16 | Scales LoRA updates; effective multiplier = alpha/r = 2 |
| LoRA dropout | 0.05 | Light regularisation |
| Target modules | q_proj, v_proj, k_proj, o_proj, gate_proj, up_proj, down_proj | All LM linear layers |
| Vision encoder | Frozen | Only the language side needs to learn a new output format |
| Trainable params | ~2.88 M out of 259 M (1.1%) | LoRA keeps the vast majority of params untouched |
| Batch size | 1 + gradient accumulation 8 | Effective batch = 8, fits within 4 GB VRAM |
| Optimizer | adamw_torch | paged_adamw_8bit requires bitsandbytes (unsupported on Maxwell GPU) |
| Epochs | 3 | Standard starting point for small datasets |
| Max sequence length | 4096 | SmolVLM image tokens alone are ~1088; text adds ~200 more |

---

## 2. How LoRA Works

### The Core Idea

Normally, fine-tuning updates every weight matrix W in the model:

```
W_new = W_old + delta_W     # Full fine-tuning: delta_W is the same size as W
```

For a 256M model in fp16, delta_W for all layers can be hundreds of MB, and Adam optimizer states (first + second moments) double that cost on top.

LoRA instead **approximates** delta_W as the product of two small matrices:

```
delta_W ≈ B x A

  where:
    A has shape (r, d_in)    -- projects input DOWN to rank r
    B has shape (d_out, r)   -- projects back UP to full output dimension
```

With r=8 and a typical weight matrix of shape (2048, 2048):

- Full fine-tuning: 2048 x 2048 = **4,194,304** parameters
- LoRA:             8 x 2048 + 2048 x 8 = **32,768** parameters (~128x smaller)

### What Happens During Training

1. **Original weights W are frozen** — no gradients flow through them.
2. A is initialised with a random Gaussian; B is initialised to **zeros**. At the start B x A = 0, so the model behaves exactly like the pre-trained base.
3. The forward pass computes:
   ```
   output = (W x input)  +  (B x A x input) x (alpha / r)
   ```
   The `alpha/r` scaling factor (16/8 = 2) controls how strongly the adapter overrides the base weights.
4. Only A and B accumulate gradients and are updated by the optimizer.
5. After training, the adapter is saved as `adapter_model.safetensors` (~11 MB) alongside `adapter_config.json`. The base model weights are **never modified**.

### Why Freeze the Vision Encoder?

SmolVLM has two distinct parts:

- **SigLIP vision encoder** — converts an image into a sequence of patch embeddings. It already understands visual structure perfectly from large-scale pre-training.
- **Language model (Idefics3/SmolLM)** — interprets those patch embeddings and generates text.

Our task (form field extraction) only changes **what text to produce**, not **how to see**. Keeping the vision encoder frozen:
- Saves ~50 MB of additional trainable parameters
- Prevents catastrophic forgetting of visual representations
- Reduces VRAM needed for activation gradients during backprop

### The Training Format

Each sample is a single-turn conversation. The user message contains the image and the fixed instruction; the assistant message contains the ground-truth JSON:

```
User:       [IMAGE TOKENS]
            "Extract all form fields as JSON"
```
Assistant:  {"Full Name": "John Doe", "Date of Birth": "1990-05-12", "Policy No": "A-4421"}
```

The loss is computed **only on the assistant tokens** (the JSON string). The image tokens and instruction prompt are masked with -100 so they do not contribute to the gradient.

---

## 3. How to Test Performance: Fine-Tuned vs. Base Model

### Step 1 — Qualitative Test (Quick Sanity Check)

Run `infer.py` on a form image from your held-out set and inspect the output visually:

```powershell
# Fine-tuned model
python infer.py --image data/raw/images/test_form.png

# Base model (no adapter) — temporarily point to a non-existent adapter
# or edit infer.py to skip PeftModel.from_pretrained for a direct comparison
```

Look for:
- Are all visible form fields captured?
- Are the field names (keys) matching the actual labels on the form?
- Are the values correctly extracted (not hallucinated)?

### Step 2 — Quantitative Evaluation Script

Create a file `evaluate.py` and run it on your test split:

```python
import json, pathlib
from infer import load_model, run_inference

model, processor = load_model("outputs/smolvlm-form-lora")

test_jsonl = pathlib.Path("data/cleaned/test.jsonl")
records = [json.loads(l) for l in test_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

total_fields = 0
correct_fields = 0
exact_matches = 0

for record in records:
    ground_truth = record["fields"]                          # dict from cleaned data
    prediction   = run_inference(model, processor, record["image"])

    if prediction == ground_truth:
        exact_matches += 1

    for key, expected_value in ground_truth.items():
        total_fields += 1
        predicted_value = prediction.get(key, "").strip().lower()
        if predicted_value == expected_value.strip().lower():
            correct_fields += 1

n = len(records)
print(f"Samples         : {n}")
print(f"Exact match     : {exact_matches}/{n}  ({100*exact_matches/n:.1f}%)")
print(f"Field accuracy  : {correct_fields}/{total_fields}  ({100*correct_fields/total_fields:.1f}%)")
```

### Key Metrics Explained

| Metric | What It Measures | Good Score |
|---|---|---|
| **Exact match** | Whole JSON output identical to ground truth | >50% for clean forms |
| **Field accuracy** | Correct value for each individual field | >70% target |
| **Key coverage** | How many expected keys appear in prediction | >90% target |
| **Hallucination rate** | Extra keys in prediction not in ground truth | <10% target |

### Step 3 — Compare Against the Base Model

To compare the fine-tuned adapter against the raw base model, run the same evaluation
with `PeftModel.from_pretrained` removed so the base SmolVLM-256M-Instruct processes
the same test images without any fine-tuning. You should see:

- **Base model**: likely outputs prose descriptions of the form, or partial/incorrect JSON
- **Fine-tuned model**: outputs a structured JSON matching the form fields

This difference is the evidence that fine-tuning worked.

### Step 4 — Training Loss Curve

Check the loss values logged during training in `outputs/smolvlm-form-lora/`:

```powershell
# The trainer saves a trainer_state.json with per-step loss
python -c "
import json
state = json.load(open('outputs/smolvlm-form-lora/trainer_state.json'))
for entry in state['log_history']:
    if 'loss' in entry:
        print(f"step {entry['step']:4d}  loss {entry['loss']:.4f}")
"
```

A steadily decreasing loss (e.g., 2.5 → 0.8 over 3 epochs) confirms the model is learning.
If loss plateaus early, consider increasing `num_train_epochs` or adding more training samples.

---

## 4. All Fine-Tuning Methods for Local LLMs

### Overview

```
Full Fine-Tuning
    └── Updates ALL parameters. Highest capacity, highest cost.

Parameter-Efficient Fine-Tuning (PEFT)
    ├── Adapter Layers       -- Add small bottleneck modules between transformer layers
    ├── Prefix Tuning        -- Prepend learnable tokens to the key/value cache
    ├── Prompt Tuning        -- Learn soft prompt embeddings only
    ├── LoRA                 -- Low-rank weight delta matrices (what we used)
    ├── QLoRA                -- LoRA on a 4-bit quantized base model
    ├── IA3                  -- Scale activations with learned vectors
    └── DoRA                 -- Decompose weight into magnitude + direction, update both

Alignment / Preference Tuning
    ├── RLHF                 -- Reinforcement learning from human feedback
    ├── DPO                  -- Direct Preference Optimization (no reward model needed)
    └── GRPO                 -- Group Relative Policy Optimization (used in DeepSeek-R1)
```

---

### 4.1 Full Fine-Tuning

**What it is**: Every parameter in the model is updated via backpropagation.

**How it works**:
- Load the full model in fp32 or fp16
- Run standard supervised training with a cross-entropy loss on target tokens
- All weight matrices receive gradients and are updated each step

**Pros**:
- Maximum expressiveness — the model can change any internal representation
- Best possible task performance given enough data

**Cons**:
- VRAM = model weights + optimizer states + activations. For a 7B model this is ~80–100 GB
- Risk of catastrophic forgetting (overwrites general knowledge)
- Requires thousands of training samples to be stable
- Large checkpoint files (same size as the original model)

**When to use**: You have a large GPU cluster, a large high-quality dataset, and need the
absolute best performance on a narrow task.

---

### 4.2 Adapter Layers (Houlsby Adapters)

**What it is**: Small bottleneck MLP modules inserted between the transformer sub-layers.
The original model weights are frozen; only the adapter modules are trained.

**How it works**:
```
Original layer:   input -> Attention -> output
With adapters:    input -> Attention -> [Down-project -> Activation -> Up-project] -> output
                                         (bottleneck dimension d << hidden_size)
```

**Pros**:
- Modular — different adapter sets can be swapped per task without reloading the base model
- Fewer parameters than LoRA for some configurations

**Cons**:
- Adds inference latency (extra matrix multiplications in every layer)
- Slightly harder to configure than LoRA

**Typical use**: Multi-task systems where you want one base model with swappable task heads.

---

### 4.3 Prefix Tuning

**What it is**: Prepend a sequence of learnable "virtual tokens" to the key and value
matrices of every attention layer. The model learns to condition on these prefix tokens.

**How it works**:
- Add P learnable vectors to K and V in every attention head (not to the input)
- During training only these prefix vectors are updated
- The prefix effectively gives the model task-specific "context" it always attends to

**Pros**:
- Very few parameters (P x num_layers x hidden_size)
- Does not change the architecture

**Cons**:
- Reduces the effective context window by P tokens
- Hard to interpret what the prefix "means"
- Performs worse than LoRA on most benchmarks

**Typical use**: Text generation tasks where a persistent style or persona is needed.

---

### 4.4 Prompt Tuning

**What it is**: The simplest PEFT method. Learn a short sequence of continuous embeddings
that are prepended to the input. Nothing else is updated.

**How it works**:
- Create M learnable embedding vectors (the "soft prompt")
- Concatenate them before the real input embeddings at every forward pass
- Only these M vectors have gradients

**Pros**:
- Extremely parameter efficient (M x embedding_dim total params; e.g. 20 x 512 = 10,240)
- No architectural changes

**Cons**:
- Much lower capacity than LoRA — only useful for very simple tasks
- Does not work well for small models (<1B parameters)
- Hard to transfer between different base models

**Typical use**: Lightweight style control or task steering on large frozen models (>10B).

---

### 4.5 LoRA (what we used)

See Section 2 for the full explanation.

**When to use**: The default first choice for almost any fine-tuning task. Excellent
performance-to-cost ratio. Works well on models from 100M to 70B parameters.

**Key hyperparameters to tune**:
- `r`: Try 4 (minimal), 8 (default), 16 (more capacity), 64 (near full fine-tuning)
- `target_modules`: Start with just `q_proj, v_proj`; add more if performance plateaus
- `lora_alpha`: Usually set to 2x the rank

---

### 4.6 QLoRA (Quantized LoRA)

**What it is**: LoRA applied on top of a base model that is loaded in **4-bit NormalFloat
(NF4)** quantization using bitsandbytes. The LoRA adapter weights are still kept in fp16/bf16.

**How it works**:
1. Quantize the base model to 4-bit (weights stored as NF4, dequantized on the fly to bf16 for compute)
2. Apply LoRA adapters on top of the quantized frozen weights
3. Train only the LoRA adapters in bf16

**VRAM savings** (vs. fp16 LoRA):
```
Model size in fp16: 1 byte per param x2 → 7B model ≈ 14 GB
Model size in 4-bit: 0.5 bytes per param → 7B model ≈ 3.5 GB
```
This is why QLoRA enabled fine-tuning 7B models on a single 24 GB GPU.

**Pros**:
- Enables fine-tuning much larger models on consumer hardware
- Minimal accuracy loss compared to fp16 LoRA

**Cons**:
- Requires bitsandbytes with CUDA ≥ 7.0 (Volta or newer). **Not supported on our 940MX.**
- Slower than fp16 due to quantization/dequantization overhead

**When to use**: When you need to fine-tune a 7B–70B model on a GPU with 16–24 GB VRAM.

---

### 4.7 IA3 (Infused Adapter by Inhibiting and Amplifying Inner Activations)

**What it is**: Learn tiny learned vectors that **scale** the keys, values, and
feed-forward activations — no additive delta, just element-wise multiplication.

**How it works**:
```
For attention:  K_new = l_k * K,   V_new = l_v * V
For FFN:        FFN_out = l_ff * FFN(x)
```
Where l_k, l_v, l_ff are learnable scalar vectors (one per hidden dimension).

**Pros**:
- Fewer parameters than LoRA (~10x fewer for the same model)
- Can be merged into the base weights with a single element-wise multiply at inference time (no latency)

**Cons**:
- Lower capacity than LoRA; struggles with large domain shifts
- Less widely supported in tooling

**When to use**: You want the absolute minimum trainable parameters (e.g. few-shot adaptation,
very limited VRAM, or want to fine-tune many tasks simultaneously).

---

### 4.8 DoRA (Weight-Decomposed Low-Rank Adaptation)

**What it is**: An extension of LoRA that decomposes the weight matrix W into a
**magnitude component** (a scalar per output neuron) and a **direction component**
(the normalized weight matrix), then applies LoRA to the direction only.

**How it works**:
```
W = m * (V / ||V||)    where m = magnitude vector, V = direction matrix

During training:
  m is updated directly
  V is updated via LoRA: delta_V = B x A
```

**Pros**:
- Consistently outperforms LoRA at the same rank r on most benchmarks
- Especially strong for instruction following and chat tasks

**Cons**:
- Slightly more compute and memory than standard LoRA
- Less mature tooling (supported in PEFT >= 0.9)

**When to use**: Drop-in replacement for LoRA when you want better performance with the same
parameter budget. Set `use_dora=True` in `LoraConfig`.

---

### 4.9 DPO (Direct Preference Optimization)

**What it is**: A preference-alignment method that teaches the model to prefer
"chosen" responses over "rejected" responses, **without a separate reward model**.

**How it works**:
- Dataset format: `(prompt, chosen_response, rejected_response)` triplets
- DPO directly maximises the likelihood ratio between the policy model and a reference model:
  ```
  Loss = -log(sigmoid(beta * (log P_model(chosen) - log P_ref(chosen)
                             - log P_model(rejected) + log P_ref(rejected))))
  ```
- The reference model is the SFT-trained model (frozen); the policy model starts as a copy and is updated

**Pros**:
- No reward model to train or maintain
- More stable training than RLHF
- Works on top of LoRA (DPO + LoRA is the standard recipe)

**Cons**:
- Requires preference-labeled data (which response is better), not just correct responses
- Does not improve factual accuracy — only alignment/preference

**When to use**: After SFT, when you want the model to prefer well-structured, helpful, or
safe responses over alternatives. Commonly used for chat and instruction following models.

---

### 4.10 RLHF (Reinforcement Learning from Human Feedback)

**What it is**: The original alignment technique used to train ChatGPT and early InstructGPT.

**How it works** (3-stage pipeline):
1. **SFT stage**: Fine-tune the base LLM on high-quality human-written demonstrations
2. **Reward model stage**: Train a separate model that scores responses (1 = good, 0 = bad)
   using human preference data
3. **RL stage**: Use PPO (Proximal Policy Optimization) to update the SFT model so it
   maximises the reward model's score, with a KL penalty to stay close to the SFT model

**Pros**:
- Can capture nuanced human preferences that are hard to specify as a loss function
- The gold standard for RLHF-aligned models

**Cons**:
- Three separate training stages — complex and expensive
- Reward model can be gamed (reward hacking)
- PPO is notoriously unstable and hard to tune
- Requires large amounts of human preference labels

**When to use**: Large-scale alignment of foundation models. Overkill for most fine-tuning tasks.

---

### 4.11 GRPO (Group Relative Policy Optimization)

**What it is**: A newer RL-based method introduced by DeepSeek-R1. Removes the need for
a separate critic/value model by using **group-relative rewards**.

**How it works**:
- For each prompt, generate G responses (e.g. G=8)
- Score all G responses with a reward function
- The advantage for each response = `(its reward - mean reward of the group) / std`
- Update the model with a clipped PPO-like objective using these relative advantages

**Pros**:
- No value model needed (saves ~50% VRAM vs PPO)
- More stable than PPO for reasoning tasks
- Works well with rule-based rewards (e.g. "is the output valid JSON?" = 1.0 or 0.0)

**Cons**:
- Requires sampling multiple responses per prompt at training time (slower per step)
- Still more complex than SFT or DPO

**When to use**: When you want the model to improve at tasks with verifiable outputs
(math, code, structured extraction) using a simple programmatic reward function.
For form extraction, a reward of 1.0 if all JSON keys match ground truth is easy to define.

---

## 5. Method Comparison Summary

| Method | VRAM (7B model) | Trainable Params | Data Needed | Best For |
|---|---|---|---|---|
| Full fine-tuning | ~80 GB | 100% | 10K+ samples | Max performance, big hardware |
| Adapter layers | ~16 GB | <1% | 1K+ samples | Multi-task, modular systems |
| Prefix tuning | ~16 GB | <0.1% | 1K+ samples | Style/persona control |
| Prompt tuning | ~14 GB | <0.01% | 1K+ samples | Lightweight steering, large models |
| **LoRA** | ~16 GB | ~1% | 500+ samples | **General purpose, default choice** |
| **QLoRA** | ~5 GB | ~1% | 500+ samples | **Consumer GPU, models >3B** |
| IA3 | ~14 GB | <0.1% | 500+ samples | Minimum VRAM, many tasks |
| DoRA | ~16 GB | ~1% | 500+ samples | Better accuracy than LoRA |
| DPO (+ LoRA) | ~16 GB | ~1% | 1K pairs | Preference alignment after SFT |
| RLHF | ~80 GB | ~1% (RL policy) | 10K+ labels | Large-scale alignment |
| GRPO | ~20 GB | ~1% | Reward function | Reasoning, verifiable tasks |

**For this project** (SmolVLM-256M on a 4 GB GPU):
- **LoRA in fp16** is the correct and only practical choice.
- QLoRA would be ideal but requires CUDA 7.0+ (not available on the 940MX Maxwell GPU).
- DPO or GRPO could be layered on top after SFT to further improve JSON formatting consistency.
