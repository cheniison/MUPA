# MuPA: A Benchmark of Multi-Phase Algorithmic Code Generation

This is the official code repository for the paper:

> **Code LLMs Still Fall Short of Top Programmers: Evaluating Algorithmic Code Generation Through Computational Thinking**
> Shisong Chen, Ziyu Zhou, Yicong Zhao, Chengyi Yang, Zhixu Li, Yanghua Xiao, Xin Lin, Xiaojun Meng, Jiansheng Wei, Kuien Liu
> *WSDM 2026*

## Overview

MuPA evaluates LLMs on competitive programming through four phases of computational thinking:

| Phase | Task | Metric |
|---|---|---|
| 1 – Example Understanding | Explain how sample input leads to sample output | LLM-as-judge (1–5) |
| 2 – Algorithm Selection | Predict algorithmic tags | Precision |
| 3 – Solution Description | Describe solution in natural language | LLM-as-judge (1–5) |
| 4 – Code Generation | Generate correct C++ code | pass@k |

## Dataset

The benchmark contains **197 competitive programming problems** from Codeforces (contests held between 2023/8/31 and 2024/1/18).

### Download

The dataset files are hosted separately due to their size:

- **`cf_problems.pickle`** (~868 KB) — problem descriptions, tags, official solutions, example I/O, and public test cases.
- **`testcases.zip`** (~2.1 GB) — auto-generated test cases for all 197 problems (≈18 test cases per problem on average).

Link: https://drive.google.com/drive/folders/1KY2N6Oni2Hgs3WiLqEZ8F-2Qotyj4Quv?usp=drive_link

After downloading, place them in the project root:

```
mupa/
├── cf_problems.pickle
├── testcases/
│   ├── 1861_B/
│   │   ├── test1.in
│   │   ├── test1.out
│   │   └── ...
│   └── ...
├── evaluate/
├── llm/
├── scripts/
└── utils/
```

## Setup

```bash
pip install -r requirements.txt
```

You also need a working C++ compiler (`g++`) accessible on your PATH for the code evaluation.

### API Keys

Scripts read API keys from environment variables. Set the following as needed:

```bash
# OpenAI (for GPT models and as LLM judge)
export OPENAI_API_KEY="your-key-here"

# DeepSeek
export DEEPSEEK_API_KEY="your-key-here"

# DashScope / Alibaba (for CodeQwen, Qwen2.5)
export DASHSCOPE_API_KEY="your-key-here"

# Google (for Gemini)
export GEMINI_API_KEY_1="your-key-here"
export GEMINI_API_KEY_2="your-key-here"
export GEMINI_API_KEY_3="your-key-here"
export GEMINI_API_KEY_4="your-key-here"
```

For open-source models (CodeLlama, StarCoder2, WizardCoder, CodeQwen-local, DeepSeek-R1-Distill), update the model checkpoint paths inside the corresponding script or `llm/llm_handler.py`.

## Running Evaluations

Run scripts from the project root with `-m`:

```bash
# Full 4-phase evaluation
python -m scripts.main_gpt3p5
python -m scripts.main_gemini
python -m scripts.main_deepseekcoder
python -m scripts.main_deepseekr1
python -m scripts.main_codellama-7b
python -m scripts.main_codellama-13b
python -m scripts.main_codeqwen
python -m scripts.main_starcoder
python -m scripts.main_wizardcoder

# Code generation with oracle earlier phases (upper-bound analysis)
python -m scripts.extra_gpt3p5       # golden explanation/tags/solution → code
python -m scripts.extra2_gpt3p5     # model's own earlier outputs → code

# Python code generation
python -m scripts.pytest_gpt3p5
```

Results are saved as JSON files in `results/<model_name>/<problem_id>.json`.

## Project Structure

```
evaluate/
  code_runner.py     — compile/run C++ or Python code and compare against test cases
  tags_scorer.py     — precision metric for algorithm tag prediction

llm/
  llm_handler.py     — LLM interface: all 4 phases + oracle-phase variants
  prompts.py         — prompt templates for each phase and judge

scripts/
  main_*.py          — full benchmark evaluation per model
  extra_*.py         — code generation with golden earlier-phase answers
  extra2_*.py        — code generation with model's own earlier-phase answers
  pytest_*.py        — Python-language code generation evaluation

utils/
  utils.py           — shared utilities (problem text parsing, log extraction)

tmpfiles/            — runtime scratch space (logs, compiled binaries)
results/             — evaluation output (JSON per problem per model)
```

## Citation

```bibtex
@inproceedings{chen2026mupa,
  title     = {Code LLMs Still Fall Short of Top Programmers: Evaluating Algorithmic Code Generation Through Computational Thinking},
  author    = {Shisong Chen and Ziyu Zhou and Yicong Zhao and Chengyi Yang and Zhixu Li and Yanghua Xiao and Xin Lin and Xiaojun Meng and Jiansheng Wei and Kuien Liu},
  booktitle = {Proceedings of the Nineteenth ACM International Conference on Web Search and Data Mining (WSDM '26)},
  year      = {2026},
  doi       = {10.1145/3773966.3778008}
}
```
