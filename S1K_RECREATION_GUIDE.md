# Comprehensive Plan for Recreating s1K

Based on the README and codebase analysis, here's a detailed plan for recreating the s1K dataset, training the model, and running evaluations.

---

## Overview

s1K is a dataset of ~1,000 high-quality reasoning examples with long-form reasoning traces. The process involves:
1. Collecting diverse questions from multiple sources
2. Generating reasoning traces using Gemini
3. Generating answers using Qwen
4. Feature engineering and filtering
5. Training a model on the filtered dataset
6. Evaluating with various techniques

**Important Note**: The README emphasizes that **s1K-1.1** is a better dataset using r1 traces instead of Gemini traces.

---

## Phase 1: Data Collection & Preparation

### Step 1: Collect Base Questions
**Script**: `data/collect_data.py`

**Purpose**: Aggregates questions from multiple high-quality datasets

**Data Sources** (from collect_data.py:440-439):
- **MATH** (12K samples) - OpenAI MATH dataset
- **OlympicArena** (3,922 samples) - Math, Physics, Chemistry, Biology, etc.
- **TheoremQA** (720 samples)
- **NuminaMath** (500 samples selected)
- **Omni-MATH** (3,329 samples)
- **SciEval** (250 samples selected)
- **OlympiadBench** (626 samples)
- **JEEBench** (483 samples)
- **AGIEval** - SAT, LSAT, Logic questions
- **StatsQual** (182 samples)
- **GPQA Extended** (filtered against diamond set)
- **XWord** (1,000 samples) - Crossword puzzles
- **USACO** (520 samples) - Coding challenges
- **Quant** - Quantitative teasers
- **LiveCodeBench** (hard questions only)

**Features**:
- Decontamination against test sets (8-gram matching)
- Standardized columns: question, solution, cot_type, source_type, metadata
- Sampling strategies for large datasets

**Action Items**:
```bash
# You need to update organization names in the script
# Change 'simplescaling' and 'qfq' to your own HuggingFace org
python data/collect_data.py
```

**Output**: Dataset pushed to HuggingFace as `your-org/s50K` (~50K questions)

---

### Step 2: Fix GPQA Format
**Script**: `data/fix_gpqa.py`

**Purpose**: Reformats GPQA questions into multiple-choice format with shuffled answers

**Transforms**:
- Creates TEMPLATE format with (A), (B), (C), (D) choices
- Shuffles answer choices randomly
- Appends correct answer to solution

**Action**:
```bash
python data/fix_gpqa.py --local_dir <optional_local_path>
```

---

### Step 3: Add AIME Questions
**Script**: `data/add_aime.py`

**Purpose**: Adds historical AIME questions (≤2022) to avoid test contamination

**Filters**: Only includes AIME questions from year ≤ 2022

**Action**:
```bash
python data/add_aime.py
```

**Output**: Updated dataset with AIME questions added

---

## Phase 2: Generate Reasoning Traces & Answers

### Step 4: Generate Gemini Reasoning Traces
**Script**: `data/gemini.py`

**Purpose**: Uses Gemini 2.0 Flash Thinking to generate long-form reasoning traces

**Key Details**:
- Model: `gemini-2.0-flash-thinking-exp`
- Generates both thinking traces and answers
- Parallel processing with ProcessPoolExecutor
- Retry logic with exponential backoff
- Saves results as JSON files with question hash

**Requirements**:
- Update API key: Line 23 in gemini.py
- Input dataset: `qfq/train` (equivalent to step 1-3 output)

**Action**:
```bash
# Update YOUR_API_KEY in gemini.py first
python data/gemini.py
```

**Output**:
- JSON files in `results/gemini/geminiall/*.json`
- Dataset uploaded as `qfq/geminiall`

**Important**: For s1K-1.1, use r1 traces instead of Gemini traces

---

### Step 5: Generate Qwen Answers (Difficulty Classification)
**Script**: `data/bulk_inference.py`

**Purpose**: Generate answers from Qwen models to assess question difficulty

**Models Used**:
- Qwen2.5-7B-Instruct
- Qwen2.5-32B-Instruct

**Process**:
1. Shard questions into chunks of 10K
2. Run vLLM inference with each model
3. Assemble outputs for grading

**Launch Script**: `data/bulk_inference.sh`

**Action**:
```bash
# Run for each shard index (0-6 for ~70K questions)
bash data/bulk_inference.sh
# Or directly:
python data/bulk_inference.py --model_name Qwen/Qwen2.5-32B-Instruct --shard_index 0
```

**Output**:
- Shard outputs in `results/difficulty_classification/`
- Grading input files generated

---

## Phase 3: Feature Engineering & Filtering

### Step 6: Featurization
**Script**: `data/featurization.py`

**Purpose**: Add metadata features for filtering decisions

**Features Added**:
1. **Domain Classification**: Using Claude Sonnet to classify into MSC (Mathematics Subject Classification) domains
2. **Grading**: Claude Sonnet grades whether Qwen/Gemini answers are correct
3. **Reasoning Length**: Token count of Gemini reasoning traces

**Key Functions**:
- `do_domain_classification()`: Classifies questions by subject
- `do_grading()`: Grades model attempts against correct solutions
- `upload_length()`: Computes token length of reasoning traces

**Requirements**:
- Claude API access via `apiqa()` function
- MSC classification rubrics in `data/msc.json`
- Grading prompt in `data/grading.txt`

**Action**:
```bash
python data/featurization.py
```

**Output**: Dataset with features: domain, isqwen7bcorrect, isqwen32bcorrect, isgeminicorrect, gemini_length

---

### Step 7: Final Filtering
**Script**: `data/filter.ipynb`

**Purpose**: Apply filtering logic to select final ~1K high-quality examples

**Filtering Criteria** (inferred from code):
- Quality of Gemini reasoning traces
- Length of reasoning (gemini_length)
- Model correctness rates
- Domain diversity
- Difficulty level (based on which models got it correct)

**Process**:
- Load featurized dataset
- Apply filtering rules
- Balance across domains and difficulty levels
- Output final s1K dataset

**Action**: Run the Jupyter notebook interactively

**Output**: Final `simplescaling/s1K` dataset (~1,000 examples)

---

### Step 8 (Optional): Final Grading
**Script**: `data/grading.ipynb`

**Purpose**: Grade final filtered questions to add quality scores

**Adds**: `gemini_grade` column with correctness assessment

---

## Phase 4: Training

### Step 9: Tokenize Dataset (if needed)
**Script**: `data/tokenization.py` (exists in repo)

**Action**: Tokenize s1K dataset for efficient training

---

### Step 10: Train Model
**Script**: `train/sft.py`
**Launch Script**: `train/sft.sh`

**Configuration**:
- Base model: `Qwen/Qwen2.5-32B-Instruct`
- Learning rate: 1e-5
- Epochs: 5
- Block size: 32768 (20000 for s1.1 to avoid OOM)
- Batch size: 1 per device
- GPU: 16 H100 GPUs (2 nodes × 8 GPUs)
- Training technique: FSDP (Fully Sharded Data Parallel)
- Optimizer: AdamW (β1=0.9, β2=0.95)
- Scheduler: Cosine with 5% warmup
- Weight decay: 1e-4

**Quick Start**:
```bash
git clone https://github.com/simplescaling/s1.git
cd s1
pip3 install -r requirements.txt
bash train/sft.sh
```

**For SLURM Clusters**:
```bash
# Edit train/launch.sh for your cluster config
bash train/launch.sh
```

**Training Time**: ~5,269 seconds (~1.5 hours) for 5 epochs on reference hardware

**Output**: Model checkpoint in `ckpts/s1-{timestamp}/`

**Important Notes**:
- Enable gradient checkpointing if using only 8 GPUs (uncomment line in sft.sh)
- Monitor via WandB (see example logs in README)
- For s1.1, set block_size=20000 to avoid OOM

---

## Phase 5: Evaluation

### Step 11: Setup Evaluation Harness
**Location**: `eval/lm-evaluation-harness/`

**Setup**:
```bash
cd eval/lm-evaluation-harness
pip install -e .[math,vllm]
```

**Harness Details**:
- Cloned from EleutherAI/lm-evaluation-harness
- Commit: `4cec66e4e468d15789473d6d63c3a61a751fa524`
- Modified for test-time scaling features

---

### Step 12: Run Evaluations
**Script**: `eval/commands.sh`

**Benchmark Tasks**:
- **AIME 2024/2025**: aime24_nofigures, aime25_nofigures
- **MATH500**: openai_math
- **GPQA Diamond**: gpqa_diamond_openai

**Evaluation Modes**:

1. **Standard Inference** (No budget forcing):
```bash
OPENAI_API_KEY=YOUR_KEY PROCESSOR=gpt-4o-mini lm_eval \
  --model vllm \
  --model_args pretrained=simplescaling/s1-32B,dtype=float32,tensor_parallel_size=8 \
  --tasks aime24_nofigures,openai_math,gpqa_diamond_openai \
  --batch_size auto \
  --apply_chat_template \
  --output_path results \
  --log_samples \
  --gen_kwargs "max_gen_toks=32768"
```

2. **Budget Forcing** (Force thinking tokens):
```bash
# Example with 4K thinking tokens
OPENAI_API_KEY=YOUR_KEY PROCESSOR=gpt-4o-mini lm_eval \
  --model vllm \
  --model_args pretrained=simplescaling/s1-32B,dtype=float32,tensor_parallel_size=8 \
  --tasks aime24_nofigures,openai_math,gpqa_diamond_openai \
  --batch_size auto \
  --apply_chat_template \
  --output_path forcing4k \
  --log_samples \
  --gen_kwargs "max_gen_toks=32768,max_tokens_thinking=4000"
```

3. **Budget Forcing with "Wait" Extrapolation**:
```bash
# Ignore end-of-thinking token 2x and add "Wait"
OPENAI_API_KEY=YOUR_KEY PROCESSOR=gpt-4o-mini lm_eval \
  --model vllm \
  --model_args pretrained=simplescaling/s1-32B,dtype=float32,tensor_parallel_size=8 \
  --tasks aime24_nofigures,openai_math,gpqa_diamond_openai \
  --batch_size auto \
  --apply_chat_template \
  --output_path forcingignore2wait \
  --log_samples \
  --gen_kwargs "max_gen_toks=32768,max_tokens_thinking=auto,thinking_n_ignore=2,thinking_n_ignore_str=Wait"
```

4. **Rejection Sampling**:
```bash
OPENAI_API_KEY=YOUR_KEY PROCESSOR=gpt-4o-mini lm_eval \
  --model vllm \
  --model_args pretrained=simplescaling/s1-32B,dtype=float32,tensor_parallel_size=8 \
  --tasks aime24_nofigures \
  --batch_size auto \
  --apply_chat_template \
  --output_path rejection_sample8k \
  --log_samples \
  --gen_kwargs "max_gen_toks=32768,max_tokens_thinking=8000,rejection_sample=true,temperature=1"
```

**Budget Forcing Variants**:
- 500, 1K, 2K, 4K, 8K, 16K tokens
- Auto (use all available context)
- With 1x, 2x, 4x, 6x "Wait" extrapolation

---

### Step 13: Compute Statistics
**Script**: `eval/compute_sample_stats.py`

**Purpose**: Analyze evaluation outputs (avg thinking tokens, etc.)

**Action**:
```bash
python eval/compute_sample_stats.py path_to_samples_file.jsonl
```

---

## Additional Evaluation Options

### REBASE Evaluation
**Location**: `eval/rebase/run.sh`

**Note**: Discussion section used older versions of:
- Model: `simplescaling/step-conditional-control-old`
- Dataset: `simplescaling/s1K-step-conditional-control-old`
- AIME data: `Maxwell-Jia/AIME_2024`

---

### Token/Step/Class-Conditional Control
See `eval/commands.sh` for:
- **Token-conditional**: Specify token budget in prompt
- **Step-conditional**: Specify reasoning steps in prompt
- **Class-conditional**: Specify long vs short reasoning

---

## Key Files & Directories

```
s1/
├── data/                           # Data collection & processing
│   ├── collect_data.py            # Step 1: Collect questions
│   ├── fix_gpqa.py                # Step 2: Fix GPQA format
│   ├── add_aime.py                # Step 3: Add AIME questions
│   ├── gemini.py                  # Step 4: Generate traces
│   ├── bulk_inference.py          # Step 5: Generate answers
│   ├── featurization.py           # Step 6: Add features
│   ├── filter.ipynb               # Step 7: Filter to s1K
│   ├── grading.ipynb              # Step 8: Optional grading
│   ├── msc.json                   # Domain classification rubrics
│   ├── grading.txt                # Grading prompt
│   └── utils/                     # Helper functions
├── train/
│   ├── sft.py                     # Training script
│   ├── sft.sh                     # Launch script (single node)
│   ├── sft_multinode.sh           # Multi-node training
│   ├── launch.sh                  # SLURM launcher
│   └── fsdp_config_qwen.json      # FSDP configuration
├── eval/
│   ├── lm-evaluation-harness/     # Modified eval harness
│   ├── commands.sh                # All evaluation commands
│   ├── compute_sample_stats.py    # Analyze results
│   └── rebase/                    # REBASE evaluation
└── requirements.txt               # Python dependencies
```

---

## Important Considerations

1. **API Keys Required**:
   - Gemini API (for reasoning trace generation)
   - Claude API (for featurization/grading)
   - OpenAI API (for evaluation grading with GPT-4o-mini)

2. **HuggingFace Organization**:
   - Replace `simplescaling` and `qfq` with your org name throughout scripts

3. **Compute Requirements**:
   - Data generation: Parallel processing (100+ workers for Claude API)
   - Training: 16 H100 GPUs (or 8 with gradient checkpointing)
   - Evaluation: 8 GPUs for tensor parallelism

4. **Known Issues**:
   - vLLM may throw vocabulary errors with budget forcing + temperature > 0
   - Solution: Uncomment check in `vllm/engine/llm_engine.py` (line with `max_token_id`)

5. **s1K vs s1K-1.1**:
   - s1K uses Gemini traces
   - **s1K-1.1 is recommended** - uses r1 traces (better performance)
   - Same questions, different reasoning traces

---

## Expected Outputs & Results

**Final Dataset**: ~1,000 high-quality reasoning examples

**Model Performance** (from paper):
- AIME 2024: Matching o1-preview performance with budget forcing
- Test-time scaling: Performance improves with more thinking tokens
- Budget forcing: Forces longer reasoning, improves accuracy

**Evaluation Results**: Available at `https://hf.co/datasets/simplescaling/results`

---

## Quick Reference: Complete Pipeline

```bash
# Phase 1: Data Collection
python data/collect_data.py
python data/fix_gpqa.py
python data/add_aime.py

# Phase 2: Generate Traces & Answers
python data/gemini.py                    # Update API key first
bash data/bulk_inference.sh              # Run multiple times for all shards

# Phase 3: Feature Engineering & Filtering
python data/featurization.py             # Update API keys first
# Open and run data/filter.ipynb
# Optional: run data/grading.ipynb

# Phase 4: Training
pip3 install -r requirements.txt
bash train/sft.sh                        # Or use SLURM launcher

# Phase 5: Evaluation
cd eval/lm-evaluation-harness
pip install -e .[math,vllm]
# Run commands from eval/commands.sh
python ../compute_sample_stats.py results.jsonl
```

---

This plan provides a complete end-to-end workflow for recreating s1K, training the model, and evaluating with various test-time compute strategies. The key innovation is using only 1,000 examples with long-form reasoning traces + budget forcing at test time to achieve strong reasoning performance.
