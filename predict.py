import argparse
import torch
from transformers import AutoModelForCausalLM
from peft import PeftModel
from model import load_tokenizer
from dataset import SYSTEM_PROMPT

def load_model(base_model, adapter_path):
    tokenizer = load_tokenizer(base_model)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return model, tokenizer, device

@torch.inference_mode()
def solve(problem, model, tokenizer, device, max_new_tokens=768, temperature=0.2, top_p=0.9):
    messages = [{"role":"system","content":SYSTEM_PROMPT},{"role":"user","content":problem}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    kwargs = dict(max_new_tokens=max_new_tokens,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id,do_sample=temperature > 0,repetition_penalty=1.05)
    if temperature > 0: kwargs.update(temperature=temperature, top_p=top_p)
    output = model.generate(**inputs, **kwargs)
    answer = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return answer.strip()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("problem", nargs="?", help="Math problem; if omitted, read stdin")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    p.add_argument("--adapter", default="artifacts/mathmodel/best_adapter")
    p.add_argument("--max-new-tokens", type=int, default=768)
    args = p.parse_args()
    problem = args.problem or input("Problem: ")
    model, tokenizer, device = load_model(args.base_model, args.adapter)
    print(solve(problem, model, tokenizer, device, args.max_new_tokens))

if __name__ == "__main__": main()
