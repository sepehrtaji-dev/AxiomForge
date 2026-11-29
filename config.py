from dataclasses import dataclass
from pathlib import Path
import os

@dataclass
class Config:
    base_model: str = os.getenv("MATH_BASE_MODEL", "Qwen/Qwen2.5-Math-1.5B-Instruct")
    data_path: Path = Path(os.getenv("MATH_DATA", "math-data/math_problems.parquet"))
    output_dir: Path = Path(os.getenv("MATH_OUTPUT", "artifacts/mathmodel"))
    max_length: int = int(os.getenv("MATH_MAX_LENGTH", "1536"))
    val_fraction: float = 0.10
    test_fraction: float = 0.10
    seed: int = 42
    learning_rate: float = 2e-4
    epochs: int = 3
    batch_size: int = 1
    grad_accumulation: int = 8
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    logging_steps: int = 5
    save_steps: int = 50
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    num_workers: int = 0
    max_new_tokens: int = 768
    temperature: float = 0.2
    top_p: float = 0.9

CFG = Config()
