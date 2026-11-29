from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from utils import normalize_text, pick_columns

SYSTEM_PROMPT = (
    "You are a careful mathematical assistant. Solve the problem rigorously. "
    "Explain the key steps clearly, check assumptions, and state the final result. "
    "If the problem asks for a proof, provide a proof rather than inventing a numeric answer."
)

def load_frame(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. Download the Kaggle dataset and place its parquet file at math-data/math_problems.parquet.")
    if path.suffix.lower() == ".parquet": return pd.read_parquet(path)
    if path.suffix.lower() == ".csv": return pd.read_csv(path)
    raise ValueError(f"Unsupported data format: {path.suffix}")

def prepare_frame(path, problem_col=None, solution_col=None):
    df = load_frame(path)
    print("Raw shape:", df.shape)
    print("Columns:", list(df.columns))
    if problem_col is None or solution_col is None:
        inferred_problem, inferred_solution = pick_columns(df)
        problem_col = problem_col or inferred_problem
        solution_col = solution_col or inferred_solution
    out = pd.DataFrame({"problem": df[problem_col].map(normalize_text), "solution": df[solution_col].map(normalize_text)})
    out = out[(out.problem.str.len() > 0) & (out.solution.str.len() > 0)]
    out["dedup_key"] = out.problem.str.lower().str.replace(r"\s+", " ", regex=True)
    out = out.drop_duplicates("dedup_key").drop(columns="dedup_key").reset_index(drop=True)
    if len(out) < 10: raise ValueError(f"Only {len(out)} usable rows found; inspect source columns/data.")
    return out

def split_frame(df, val_fraction=0.1, test_fraction=0.1, seed=42):
    if val_fraction <= 0 or test_fraction <= 0 or val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction and test_fraction must be > 0 and sum to < 1")
    train, temp = train_test_split(df, test_size=val_fraction + test_fraction, random_state=seed)
    relative_test = test_fraction / (val_fraction + test_fraction)
    val, test = train_test_split(temp, test_size=relative_test, random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)

class MathSFTDataset(Dataset):
    def __init__(self, frame, tokenizer, max_length=1536):
        self.rows = frame.to_dict("records")
        self.tokenizer = tokenizer
        self.max_length = max_length
    def __len__(self): return len(self.rows)
    def __getitem__(self, idx):
        row = self.rows[idx]
        messages = [{"role":"system","content":SYSTEM_PROMPT},{"role":"user","content":row["problem"]},{"role":"assistant","content":row["solution"]}]
        full = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        prompt = self.tokenizer.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True)
        full_ids = self.tokenizer(full, truncation=True, max_length=self.max_length, add_special_tokens=False)["input_ids"]
        prompt_ids = self.tokenizer(prompt, truncation=True, max_length=self.max_length, add_special_tokens=False)["input_ids"]
        labels = list(full_ids)
        prompt_len = min(len(prompt_ids), len(labels))
        labels[:prompt_len] = [-100] * prompt_len
        return {"input_ids":full_ids,"labels":labels}

class CausalCollator:
    def __init__(self, tokenizer): self.pad_id = tokenizer.pad_token_id
    def __call__(self, features):
        max_len = max(len(x["input_ids"]) for x in features)
        input_ids, labels, masks = [], [], []
        for x in features:
            pad = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [self.pad_id] * pad)
            labels.append(x["labels"] + [-100] * pad)
            masks.append([1] * len(x["input_ids"]) + [0] * pad)
        return {"input_ids":torch.tensor(input_ids,dtype=torch.long),"labels":torch.tensor(labels,dtype=torch.long),"attention_mask":torch.tensor(masks,dtype=torch.long)}
