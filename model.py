import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

def load_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer

def load_base_model(model_name, gradient_checkpointing=True):
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, low_cpu_mem_usage=True)
    model.config.use_cache = False
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    return model

def attach_lora(model, r=16, alpha=32, dropout=0.05):
    config = LoraConfig(task_type=TaskType.CAUSAL_LM,r=r,lora_alpha=alpha,lora_dropout=dropout,target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],bias="none")
    return get_peft_model(model, config)

def load_for_training(model_name, lora_r=16, lora_alpha=32, lora_dropout=0.05):
    model = load_base_model(model_name, gradient_checkpointing=True)
    model = attach_lora(model, lora_r, lora_alpha, lora_dropout)
    model.print_trainable_parameters()
    return model
