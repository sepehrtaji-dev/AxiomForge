import math, json
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from config import CFG
from dataset import prepare_frame, split_frame, MathSFTDataset, CausalCollator
from model import load_tokenizer, load_for_training
from utils import seed_everything, ensure_dir, setup_logging

log = setup_logging()

@torch.no_grad()
def evaluate_loss(model, loader, device):
    model.eval(); losses = []
    for batch in loader:
        batch = {k:v.to(device) for k,v in batch.items()}
        with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=device.type=="cuda"):
            out = model(**batch)
        if torch.isfinite(out.loss): losses.append(float(out.loss.detach().cpu()))
    model.train()
    return sum(losses) / max(1,len(losses))

def train():
    seed_everything(CFG.seed); ensure_dir(CFG.output_dir)
    frame = prepare_frame(CFG.data_path)
    train_df,val_df,test_df = split_frame(frame,CFG.val_fraction,CFG.test_fraction,CFG.seed)
    split_dir = CFG.output_dir / "splits"; ensure_dir(split_dir)
    train_df.to_parquet(split_dir/"train.parquet",index=False)
    val_df.to_parquet(split_dir/"validation.parquet",index=False)
    test_df.to_parquet(split_dir/"test.parquet",index=False)
    tokenizer = load_tokenizer(CFG.base_model)
    train_ds = MathSFTDataset(train_df,tokenizer,CFG.max_length)
    val_ds = MathSFTDataset(val_df,tokenizer,CFG.max_length)
    collator = CausalCollator(tokenizer)
    train_loader = DataLoader(train_ds,batch_size=CFG.batch_size,shuffle=True,collate_fn=collator,num_workers=CFG.num_workers)
    val_loader = DataLoader(val_ds,batch_size=1,shuffle=False,collate_fn=collator)
    model = load_for_training(CFG.base_model,CFG.lora_r,CFG.lora_alpha,CFG.lora_dropout)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); model.to(device)
    optimizer = AdamW((p for p in model.parameters() if p.requires_grad),lr=CFG.learning_rate,weight_decay=CFG.weight_decay)
    total_steps = math.ceil(len(train_loader)/CFG.grad_accumulation)*CFG.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer,int(total_steps*CFG.warmup_ratio),total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type=="cuda")
    global_step=0; optimizer.zero_grad(set_to_none=True); best_val=float("inf")
    for epoch in range(CFG.epochs):
        model.train(); running=0.0
        for step,batch in enumerate(train_loader):
            batch = {k:v.to(device) for k,v in batch.items()}
            with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=device.type=="cuda"):
                out=model(**batch); loss=out.loss/CFG.grad_accumulation
            scaler.scale(loss).backward(); running += float(loss.detach().cpu())*CFG.grad_accumulation
            if (step+1)%CFG.grad_accumulation==0 or step+1==len(train_loader):
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True); scheduler.step(); global_step+=1
                if global_step%CFG.logging_steps==0:
                    log.info("epoch=%d step=%d train_loss=%.4f",epoch+1,global_step,running/CFG.logging_steps); running=0.0
                if global_step%CFG.save_steps==0:
                    ckpt=CFG.output_dir/f"checkpoint-{global_step}"; model.save_pretrained(ckpt); tokenizer.save_pretrained(ckpt)
        val_loss=evaluate_loss(model,val_loader,device); log.info("epoch=%d validation_loss=%.5f",epoch+1,val_loss)
        if val_loss<best_val:
            best_val=val_loss; best_dir=CFG.output_dir/"best_adapter"
            model.save_pretrained(best_dir); tokenizer.save_pretrained(best_dir)
            with open(CFG.output_dir/"training_metrics.json","w") as f:
                json.dump({"best_validation_loss":best_val,"global_step":global_step,"epochs":epoch+1},f,indent=2)
    log.info("Training complete. Best validation loss: %.5f",best_val)
    log.info("Held-out test rows: %d. Use predict.py/evaluation script for generation scoring.",len(test_df))

if __name__ == "__main__": train()
