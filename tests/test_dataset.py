import pandas as pd
import pytest
import torch

from dataset import CausalCollator, MathSFTDataset, load_frame, prepare_frame, split_frame


class FakeTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        roles = "|".join(message["role"] for message in messages)
        contents = "|".join(message["content"] for message in messages)
        return f"{roles}:{contents}:generation={add_generation_prompt}"

    def __call__(self, text, truncation, max_length, add_special_tokens):
        ids = [ord(char) % 97 + 1 for char in text]
        return {"input_ids": ids[:max_length]}


def test_load_frame_reads_csv(tmp_path):
    path = tmp_path / "sample.csv"
    pd.DataFrame({"problem": ["1+1"], "solution": ["2"]}).to_csv(path, index=False)
    frame = load_frame(path)
    assert list(frame.columns) == ["problem", "solution"]
    assert frame.iloc[0]["solution"] == "2"


def test_load_frame_missing_file_raises_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_frame(tmp_path / "missing.parquet")


def test_load_frame_rejects_unsupported_extension(tmp_path):
    path = tmp_path / "sample.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported data format"):
        load_frame(path)


def test_prepare_frame_normalizes_and_deduplicates(tmp_path):
    path = tmp_path / "problems.csv"
    rows = [{"problem": f"Problem {i}", "solution": f"Solution {i}"} for i in range(12)]
    rows.extend([
        {"problem": "  Problem 0  ", "solution": "duplicate"},
        {"problem": " ", "solution": "empty problem"},
        {"problem": "empty solution", "solution": "  "},
    ])
    pd.DataFrame(rows).to_csv(path, index=False)

    frame = prepare_frame(path)

    assert len(frame) == 12
    assert list(frame.columns) == ["problem", "solution"]
    assert frame.iloc[0]["problem"] == "Problem 0"


def test_prepare_frame_rejects_too_few_usable_rows(tmp_path):
    path = tmp_path / "small.csv"
    pd.DataFrame({"problem": [f"p{i}" for i in range(9)], "solution": [f"s{i}" for i in range(9)]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Only 9 usable rows"):
        prepare_frame(path)


def test_split_frame_has_disjoint_complete_splits():
    frame = pd.DataFrame({"problem": [f"p{i}" for i in range(100)], "solution": [f"s{i}" for i in range(100)]})
    train, validation, test = split_frame(frame, val_fraction=0.1, test_fraction=0.2, seed=7)

    assert len(train) + len(validation) + len(test) == len(frame)
    assert len(validation) == 10
    assert len(test) == 20
    assert set(train.problem).isdisjoint(validation.problem)
    assert set(train.problem).isdisjoint(test.problem)
    assert set(validation.problem).isdisjoint(test.problem)


@pytest.mark.parametrize(("validation", "test"), [(0, 0.1), (0.1, 0), (0.7, 0.3), (-0.1, 0.2)])
def test_split_frame_rejects_invalid_fractions(validation, test):
    frame = pd.DataFrame({"problem": range(20), "solution": range(20)})
    with pytest.raises(ValueError, match="val_fraction"):
        split_frame(frame, validation, test)


def test_math_sft_dataset_masks_prompt_tokens():
    frame = pd.DataFrame([{"problem": "Find x", "solution": "x = 2"}])
    sample = MathSFTDataset(frame, FakeTokenizer(), max_length=512)[0]

    assert len(sample["input_ids"]) == len(sample["labels"])
    assert -100 in sample["labels"]
    assert any(label != -100 for label in sample["labels"])


def test_math_sft_dataset_respects_max_length():
    frame = pd.DataFrame([{"problem": "x" * 200, "solution": "y" * 200}])
    sample = MathSFTDataset(frame, FakeTokenizer(), max_length=32)[0]
    assert len(sample["input_ids"]) == 32
    assert len(sample["labels"]) == 32


def test_causal_collator_pads_inputs_and_masks_padding():
    collator = CausalCollator(FakeTokenizer())
    batch = collator([
        {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
        {"input_ids": [4], "labels": [4]},
    ])

    assert batch["input_ids"].tolist() == [[1, 2, 3], [4, 0, 0]]
    assert batch["labels"].tolist() == [[-100, 2, 3], [4, -100, -100]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert batch["input_ids"].dtype == torch.long
