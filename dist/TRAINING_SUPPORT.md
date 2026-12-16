# Training and model support

| Workflow | Current support |
| --- | --- |
| Train from scratch | Native byte-level causal decoder. Learnable token and absolute position embeddings, RMSNorm, multi-head causal attention, GELU MLPs and cross-entropy. Quick start, Nano and bounded custom configuration. |
| Continue / full fine-tune | Load a compatible native checkpoint and continue on the matching corpus. The portable core can train the same native model on other supplied token sequences. |
| Optimizers | SGD, momentum SGD, Adam and AdamW tested on the host. Includes gradient clipping and weight decay. The Switch studio uses AdamW. |
| Micro-batches | Host engine validates token-weighted gradient accumulation before one optimizer update. The current studio advances one sequence at a time. |
| LoRA | Genuine rank-decomposed projections for native checkpoints with frozen base weights. One selectable projection per portable adapter. The Switch studio uses the rank-4 output head. Native `.stna` format records the corresponding base fingerprint. |
| Inference | Sliding context window. Greedy generation in the Switch studio. The host engine tests deterministic temperature, top-k, top-p and repetition-penalty sampling. |
| Learning-rate schedule | Host engine tests warmup, constant and cosine formulas. The studio uses its saved constant rate. |
| Datasets | Bundled corpus and UTF-8 TXT import with a byte-level tokenizer and held-out tail. Validation reports the first context window of the held-out split. |
| Memory | Estimated footprint before allocating model state and work buffers. FP32 weights, gradients and optimizer state. Applet and application budgets are bounded. |

## Architecture compatibility

| Architecture | Full training | LoRA | Inference | Formats |
| --- | --- | --- | --- | --- |
| SwitchTrain NX decoder | Yes | Yes, native FP32 base | Yes | `.stnx`, `.stna` |
| GPT-2 and TinyStories families | Pending | Pending | Pending | External tokenizer and weight mapping required |
| SmolLM2 135M / 360M | Pending | Pending | Pending | RMSNorm, RoPE, gated MLP and GQA compatibility work required |
| Qwen2.5 0.5B | Pending | Pending | Pending | RoPE, GQA and tokenizer compatibility work required |
| TinyLlama | Pending | Pending | Pending | RoPE, GQA, gated MLP and tokenizer compatibility work required |

GGUF, SafeTensors, PEFT, QLoRA, instruction-masked training and online catalog workflows are outside the current build. The native file formats and compatibility checks are described in [ARCHITECTURE.md](ARCHITECTURE.md).
