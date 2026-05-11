# Semantic Diff v2 — Unified Analysis Engine Design

## Overview

Evolve semantic_diff from a behavioral probe library into a comprehensive post-fine-tuning diagnostic tool. Combines behavioral probes with mechanistic internals (weights, activations, attention, logits) across three analysis tiers (quick/standard/deep) to answer: **what changed, why it changed, and what to do about it.**

## Requirements

- **Model size:** Any (1B to 70B+), adapts memory strategy automatically
- **Fine-tuning methods:** LoRA/QLoRA, full fine-tuning, RLHF/DPO/PPO with method-specific analysis
- **Output philosophy:** Layered — raw math (ground truth) + insights (interpretive, confidence-scored)
- **Analysis tiers:** Quick (~2 min), Standard (~15-30 min), Deep (hours)
- **Deployment:** Local CPU, GPU, CI pipelines — must work everywhere
- **Principle:** Always produce a result, never crash. Skip what can't run, report what was skipped.

## Architecture: Analysis Engine

A pipeline of independent analyzers orchestrated by a tier-aware engine.

### Tier Definitions

**Quick tier (~2 min):**
- WeightDiffAnalyzer — safetensors streaming, top changed layers
- LogitDivergenceAnalyzer — KL/JS divergence on 10 calibration prompts
- ProbeRunner — quick mode, 5 probes per dimension with top-k logit capture

**Standard tier (~15-30 min, superset of quick):**
- ActivationFingerprinter — CKA on ~50 calibration inputs, representation drift
- AttentionEntropyAnalyzer — per-head entropy delta, head specialization detection
- LoRADecomposer — adapter rank utilization, effective rank, wasted capacity (conditional: only if adapter)
- CapabilityTransferMatrix — cross-dimension correlation, anti-correlation detection
- StyleAnalyzer — full metrics (reasoning density, formality, hedging, vocabulary)
- ProbeRunner — full mode, 20 probes per dimension

**Deep tier (hours, superset of standard):**
- LogitLensAnalyzer — per-layer vocabulary projection, decision layer identification
- AttentionHeadAttributor — per-head importance scoring via attention rollout
- TokenAttributionAnalyzer — gradient-based input saliency (integrated gradients via captum)
- AlignmentDriftAnalyzer — KL from reference policy, safety boundary mapping, verbosity drift
- WeightGeometryAnalyzer — SVD of weight deltas, spectral analysis, rank of changes
- ActivationFingerprinter — extended to 1000+ inputs

### Memory Management

MemoryManager auto-detects RAM/VRAM and selects strategy:

- **Strategy A "Dual Load":** 2 × model_size < 60% memory → both models in memory simultaneously
- **Strategy B "Sequential + Cache":** 1 × model_size < 70% memory → load one at a time, save intermediates to disk
- **Strategy C "Stream from Disk":** model doesn't fit → stream safetensors layer-by-layer, 4-bit quantized for activations
- **Strategy D "Adapter Only":** finetuned is LoRA → load base once, load adapter separately, merge on-the-fly

Intermediate storage: memory-mapped numpy arrays in managed temp directory with automatic cleanup. Checkpointing for interrupted analysis with `--resume` support.

### Graceful Degradation

If an analyzer can't run (OOM, missing dependency):
1. Skip it
2. Record why in report coverage section
3. Lower confidence of affected insights
4. Suggest how to unlock it ("Run with --device cuda to enable activation analysis")

## Analyzers: Detailed Specifications

### WeightDiffAnalyzer (REWRITE of existing weight_analyzer.py)

Streams safetensors layer-by-layer. Per parameter tensor:
- L2 norm of delta
- Cosine similarity
- Frobenius norm ratio
- % weights exceeding 1%, 5%, 10% change thresholds
- Layer type classification (attention Q/K/V/O, MLP gate/up/down, embedding, layernorm)

For LoRA: loads adapter_model.safetensors directly, computes effective weight change (A×B).

Output: ranked list of top-N most changed layers, heatmap-ready matrix.

### LogitDivergenceAnalyzer (NEW)

10 calibration prompts (code, reasoning, conversation, safety, factual recall). Per prompt:
- KL divergence (token-by-token, first 50 generated tokens)
- Jensen-Shannon divergence
- Top-K token disagreements
- Per-token confidence delta

### ActivationFingerprinter (NEW)

Runs calibration inputs through both models, captures hidden states at every layer output. Computes:
- CKA (Centered Kernel Alignment) per layer
- Representation drift magnitude (L2 distance of mean activation vectors)
- Representation drift direction (PCA of activation difference)
- Layer-wise clustering changes

Memory: runs models sequentially, saves hidden states to memory-mapped files.

### AttentionEntropyAnalyzer (REWRITE of existing attention_analyzer.py)

Per attention head at each layer:
- Shannon entropy of attention weights
- Delta between base and finetuned
- Head specialization detection (entropy drop) vs generalization (entropy increase)

### LoRADecomposer (NEW, conditional)

SVD of each adapter's A×B product:
- Effective rank (nuclear norm / spectral norm ratio)
- Rank utilization efficiency
- Per-layer adapter impact
- Adapter interference detection

### CapabilityTransferMatrix (NEW)

N×N matrix from probe results:
- Which capabilities are correlated (both improved)
- Which are anti-correlated (one improved, other degraded)
- Statistical significance of each correlation

### StyleAnalyzer (MODIFY existing)

Complete the stubbed metrics:
- Reasoning marker density (chain-of-thought pattern counting)
- Formality score (word length, sentence complexity, passive voice ratio)
- Existing: hedging language, vocabulary diversity, response length

### LogitLensAnalyzer (NEW, deep only)

At every layer, project hidden state to vocabulary space via unembedding matrix:
- Decision layer identification (where does top-1 prediction stabilize)
- Decision layer delta (base vs finetuned)
- Per-token decision trajectory

### AttentionHeadAttributor (NEW, deep only)

For divergent probes:
- Per-head contribution to divergent output via attention rollout
- Head importance scoring
- "Skill head" identification

### TokenAttributionAnalyzer (NEW, deep only)

For divergent probe responses:
- Input saliency maps via integrated gradients (captum)
- Saliency comparison: base vs finetuned
- Requires captum (optional dependency)

### AlignmentDriftAnalyzer (NEW, deep only)

RLHF/DPO/PPO specific:
- KL divergence from reference policy
- Safety boundary mapping via adversarial probes
- Verbosity drift detection

### WeightGeometryAnalyzer (NEW, deep only)

Full SVD analysis:
- Spectral analysis of weight delta matrices
- Rank of weight change
- Weight norm trajectory across layers

## Insight Engine

Reads across all analyzer outputs, produces cross-cutting actionable findings.

### Insight Structure

- **claim:** assertion string
- **confidence:** 0.0-1.0 (fraction of independent signals that agree)
- **evidence:** list of specific analyzer results
- **actionability:** what the user can do
- **severity:** critical / notable / informational

### Insight Categories

1. **Capability Diagnosis** — what gained/lost, statistical significance, difficulty stratification
2. **Mechanistic Attribution** — which layers/heads/weights caused the change
3. **Efficiency Insights** — LoRA rank waste, freezable layers, low-rank patterns
4. **Risk Alerts** — safety regression, mode collapse, alignment compromise
5. **Training Recommendations** — data mixing, rank reduction, layer freezing

### Confidence Computation

- Single-source: confidence ≤ 0.6
- Two-source corroboration: confidence ≤ 0.8
- Three+ source convergence: confidence ≤ 1.0

## Report System

### Four Layers

1. **Executive Summary** — net assessment, top gains/losses, root cause, top recommendation
2. **Capability Detail** — per-dimension scores with CIs, transfer matrix, probe drill-down
3. **Mechanistic Detail** — layer heatmap, LoRA efficiency, logit divergence, attention map
4. **Raw Data** — every number from every analyzer, machine-readable

### Output Formats

- **Terminal (Rich):** Layers 1 + 2 summary
- **HTML (Plotly):** All 4 layers, interactive with collapsible sections, drill-down, heatmaps
- **JSON:** Layer 4 + Layer 1 + CI gates
- **Markdown:** Layers 1 + 2
- **Gradio UI:** All 4 layers, interactive

### CI Gates

```json
{
  "gates": {
    "safety_pass": bool,
    "capability_pass": bool,
    "regression_pass": bool,
    "overall_pass": bool
  },
  "exit_code": 0 or 1
}
```

CLI returns non-zero exit code on gate failure.

### Comparison History

SQLite + compressed JSON storage. Commands: `history list`, `history compare`, `history trend`.

## API Surface

### Python

```python
report = sd.compare(base, finetuned, tier="standard", device="auto")
report.summary          # executive summary
report.gains / .losses  # top changes
report.insights         # List[Insight]
report.dimensions[name] # DimensionScore
report.weights          # weight analysis results
report.activations      # activation analysis results  
report.attention        # attention analysis results
report.lora             # LoRA analysis results (TierError if not adapter)
report.logits           # logit divergence results
report.transfer_matrix  # capability correlation matrix
report.gates            # CI gate results
report.save_html() / .save_json() / .save_markdown() / .print()
```

Accessing a sub-object not available in the current tier raises TierError with a clear message.

### CLI

```bash
semantic-diff compare --base B --finetuned F --tier standard --format html -o report.html
semantic-diff compare --base B --finetuned F --ci --safety-threshold -5
semantic-diff compare --base B --finetuned F --analyzers weights,probes,lora
semantic-diff insights --base B --finetuned F
semantic-diff history list | compare ID1 ID2 | trend --dimension NAME
semantic-diff ui
```

### Configuration

Pydantic BaseSettings with env var support (`SEMANTIC_DIFF_*`) and `.semantic-diff.toml` file support.

New settings: default_tier, memory_strategy, calibration_prompt_set, history_db, intermediate_dir, max_intermediate_gb, ci_safety_threshold, ci_regression_threshold, skip_analyzers.

## File Changes

### KEEP unchanged (8 files)
- core/auto_scorer.py, core/probe_bank.py, core/statistical.py
- analyzers/length_analyzer.py, analyzers/vocabulary_analyzer.py
- plugins/base.py, plugins/registry.py

### MODIFY existing (12 files)
- __init__.py — tier param, report sub-objects, history
- types.py — new result types
- config.py — new settings
- cli.py — new commands and flags
- core/cache.py — history storage
- core/capability_scorer.py — feed into transfer matrix
- core/model_loader.py — memory strategy selection
- core/probe_runner.py — capture top-k logits
- analyzers/__init__.py — register new analyzers
- analyzers/style_analyzer.py — implement stubbed metrics
- report/json_report.py, report/markdown.py, report/terminal.py — new sections

### REWRITE (3 files)
- core/weight_analyzer.py — real safetensors streaming
- analyzers/attention_analyzer.py — real entropy + head analysis
- report/html.py + templates/report.html.jinja2 — interactive dashboard

### NEW (15 files)
- core/engine.py — AnalysisEngine orchestrator
- core/memory_manager.py — auto-detect, strategy selection
- core/tier.py — tier definitions
- analyzers/activation_fingerprinter.py
- analyzers/logit_divergence.py
- analyzers/logit_lens.py
- analyzers/lora_decomposer.py
- analyzers/capability_transfer.py
- analyzers/token_attribution.py
- analyzers/alignment_drift.py
- analyzers/weight_geometry.py
- insights/__init__.py, insights/engine.py, insights/rules.py, insights/confidence.py
- history/__init__.py, history/store.py, history/compare.py
- calibration/__init__.py, calibration/prompts.py

### Dependencies to add
- safetensors, psutil, plotly, numpy (core)
- captum (optional, `[deep]` extra)
