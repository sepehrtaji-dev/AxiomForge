# AxiomForge

A research prototype for adapting a pretrained math-capable language model to IMO-style problem/solution data.

## Web interface (Docker + NVIDIA GPU)

Requirements: Docker Engine, Docker Compose v2, and NVIDIA Container Toolkit.

1. Put the Kaggle dataset at `math-data/math_problems.parquet` (needed for training, not inference).
2. Make sure the trained LoRA adapter exists at `artifacts/mathmodel/best_adapter`.
3. Start the web application:

   ```bash
   docker compose up --build
   ```

4. Open `http://localhost:8000`.

The first inference request loads the base model and adapter. The Hugging Face cache is persisted in a Docker volume. Model loading requires network access the first time unless the model is already cached.

Stop the service with `docker compose down`.

### CPU-only Docker

```bash
docker build -f Dockerfile.cpu -t axiomforge:cpu .
docker run --rm -p 8000:8000 -v ./artifacts:/app/artifacts -v hf-cache:/root/.cache/huggingface axiomforge:cpu
```

### Local web development

Use Python 3.10 or 3.11:

```bash
pip install -r requirements-dev.txt
uvicorn web.server:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. The web app serves its frontend and API from the same origin; no separate frontend build or CORS configuration is required.

## Tests

```bash
pytest -q
```

The API tests mock model inference, so they do not download model weights or require a GPU.

## Other entry points

- `python train.py`: fine-tune the LoRA adapter
- `python predict.py "Prove that ..."`: command-line inference
- `python app.py`: original Gradio interface on port 7860

## Model approach

This project uses LoRA supervised fine-tuning (SFT) on a pretrained base model, not random-initialized language-model pretraining. The trained artifact is an adapter; the base model is still required for inference.

Default base: `Qwen/Qwen2.5-Math-1.5B-Instruct`. Check its model card and license before redistribution or commercial deployment.

## Project structure

- `config.py`: configuration
- `model.py`: model and tokenizer loading, LoRA setup
- `dataset.py`: data loading, cleaning, splitting, and tokenization
- `utils.py`: shared helpers
- `train.py`: fine-tuning pipeline
- `predict.py`: command-line inference
- `app.py`: original Gradio interface
- `web/`: FastAPI backend and dark-orange web frontend
- `tests/`, `web/tests/`: unit and API tests
- `notebooks/MathModel_From_Scratch.ipynb`: end-to-end research notebook

## Important notes

The web app expects a trained adapter. A missing adapter or model download problem is reported as a service error instead of returning a fake answer. The API serializes generation requests to avoid overlapping inference on a single GPU.

Validation loss is not proof correctness. Proof tasks need expert or theorem-prover-based evaluation. Do not expose the app publicly without authentication, rate limiting, request limits, and isolation. Check dataset and base-model licenses before publishing weights or a hosted service.
