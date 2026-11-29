# MathModel

Research prototype for adapting a pretrained math-capable language model to IMO-style problem/solution data.

## Important design choice

This project uses LoRA supervised fine-tuning (SFT) on a pretrained base model, not random-initialized language-model pretraining. A small IMO corpus is not enough to teach language, LaTeX, and general mathematical competence from scratch. The trained artifact is an adapter; the base model is still required for inference.

Default base: `Qwen/Qwen2.5-Math-1.5B-Instruct`. Check its model card and license before redistribution or commercial deployment.

## Layout

```text
Math-model/
├── config.py
├── model.py
├── dataset.py
├── utils.py
├── train.py
├── predict.py
├── app.py
├── requirements.txt
├── README.md
├── math-data/
│   └── math_problems.parquet
└── notebooks/
    └── MathModel_From_Scratch.ipynb
```

## Setup

Python 3.10 or 3.11 is recommended. Create a virtual environment, install a PyTorch build matching your CUDA installation, then:

```bash
pip install -r requirements.txt
```

Download the Kaggle dataset with Kaggle CLI/API access and put the parquet file at:

`math-data/math_problems.parquet`

The Kaggle dataset has been referenced in community code with `problem` and `solution` columns. The loader prints the real schema and supports common alternatives (`prompt`/`completion`, `question`/`answer`). Inspect the columns before training. Do not assume a schema silently.

## Train

```bash
python train.py
```

Override settings with environment variables, e.g.:

```bash
set MATH_MAX_LENGTH=1024
set MATH_BASE_MODEL=Qwen/Qwen2.5-Math-1.5B-Instruct
python train.py
```

On Windows PowerShell use `$env:MATH_MAX_LENGTH="1024"`.

## Predict

```bash
python predict.py "Prove that ..."
```

## App

```bash
python app.py
```

Open `http://127.0.0.1:7860`.

## Evaluation and security notes

- Splits are created before training and saved under `artifacts/mathmodel/splits`.
- Problem text is deduplicated before splitting. For serious evaluation, also group by year/source so near-duplicate contest variants cannot leak across splits.
- Validation loss measures next-token prediction, not proof correctness.
- Add exact-answer parsing only for problems with machine-checkable answers. Proof tasks need expert or theorem-prover-based evaluation.
- Never execute generated Python/LaTeX/shell content. Treat model output as untrusted text.
- The UI binds to localhost by default. Do not expose it publicly without authentication, rate limiting, request limits, and an isolated deployment.
- Check dataset and base-model licenses and attribution requirements before publishing weights or a hosted service.
