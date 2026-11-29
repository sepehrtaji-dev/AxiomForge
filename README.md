# MathModel

Research prototype for adapting a pretrained math-capable language model to IMO-style problem/solution data.

## Design

This project uses LoRA supervised fine-tuning (SFT) on a pretrained base model, not random-initialized language-model pretraining. A small IMO corpus is not enough to teach language, LaTeX, and general mathematical competence from scratch. The trained artifact is an adapter; the base model is still required for inference.

Default base: `Qwen/Qwen2.5-Math-1.5B-Instruct`. Check its model card and license before redistribution or commercial deployment.

## Structure

- `config.py`: configuration
- `model.py`: model and tokenizer loading, LoRA setup
- `dataset.py`: data loading, cleaning, splitting, and tokenization
- `utils.py`: shared helpers
- `train.py`: fine-tuning pipeline
- `predict.py`: command-line inference
- `app.py`: Gradio interface
- `notebooks/MathModel_From_Scratch.ipynb`: end-to-end notebook

## Setup

Python 3.10 or 3.11 is recommended. Install a PyTorch build matching your CUDA installation, then run `pip install -r requirements.txt`.

Place the Kaggle dataset at `math-data/math_problems.parquet`. The loader supports common problem/solution column pairs; inspect the printed schema before training.

## Run

```bash
python train.py
python predict.py "Prove that ..."
python app.py
```

The Gradio app listens on `127.0.0.1:7860` by default.

## Evaluation and safety

Validation loss is not proof correctness. Proof tasks need expert or theorem-prover-based evaluation. Never execute generated Python, LaTeX, or shell content. Do not expose the app publicly without authentication, rate limiting, request limits, and isolation. Check dataset and base-model licenses before publishing weights or a hosted service.
