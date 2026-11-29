# AxiomForge (MathModel)

Research prototype for adapting a pretrained math-capable language model to IMO-style problem/solution data.

## Run with Docker (NVIDIA GPU)

Requirements: Docker Engine, Docker Compose v2, and NVIDIA Container Toolkit.

1. Put the Kaggle dataset at `math-data/math_problems.parquet`.
2. Build and start the app:

   ```bash
   docker compose up --build
   ```

3. Open `http://localhost:7860`. The first run downloads the base model; keep the Hugging Face cache volume to avoid downloading it again.

To stop:

```bash
docker compose down
```

The default Dockerfile uses a CUDA 12.4 PyTorch runtime. For CPU-only environments, build with `docker build -f Dockerfile.cpu -t axiomforge:cpu .` and run:

```bash
docker run --rm -p 7860:7860 -v ./math-data:/app/math-data:ro -v ./artifacts:/app/artifacts axiomforge:cpu
```

## Run tests

Install development dependencies and run:

```bash
pip install -r requirements-dev.txt
pytest
```

Or run the tests in the Docker image (no GPU is needed for the test suite):

```bash
docker build -t axiomforge:test .
docker run --rm axiomforge:test pytest -q
```

The tests use a lightweight fake tokenizer and do not download model weights.

## Model approach

This project uses LoRA supervised fine-tuning (SFT) on a pretrained base model, not random-initialized language-model pretraining. A small IMO corpus is not enough to teach language, LaTeX, and general mathematical competence from scratch. The trained artifact is an adapter; the base model is still required for inference.

Default base: `Qwen/Qwen2.5-Math-1.5B-Instruct`. Check its model card and license before redistribution or commercial deployment.

## Project structure

- `config.py`: configuration
- `model.py`: model and tokenizer loading, LoRA setup
- `dataset.py`: data loading, cleaning, splitting, and tokenization
- `utils.py`: shared helpers
- `train.py`: fine-tuning pipeline
- `predict.py`: command-line inference
- `app.py`: Gradio interface
- `tests/`: unit tests
- `notebooks/MathModel_From_Scratch.ipynb`: end-to-end research notebook

## Local setup

Python 3.10 or 3.11 is recommended. Install a PyTorch build matching your CUDA installation, then run `pip install -r requirements.txt`.

Place the Kaggle dataset at `math-data/math_problems.parquet`. The loader supports common problem/solution column pairs; inspect the printed schema before training.

Run locally:

```bash
python train.py
python predict.py "Prove that ..."
python app.py
```

## Evaluation and safety

Validation loss is not proof correctness. Proof tasks need expert or theorem-prover-based evaluation. Never execute generated Python, LaTeX, or shell content. Do not expose the app publicly without authentication, rate limiting, request limits, and isolation. Check dataset and base-model licenses before publishing weights or a hosted service.
