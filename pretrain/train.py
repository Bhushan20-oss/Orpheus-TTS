import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    AutoTokenizer
)
import yaml
import wandb

# =========================
# Load Config
# =========================

config_file = "config.yaml"

with open(config_file, "r") as file:
    config = yaml.safe_load(file)

dsn1 = config["text_QA_dataset"]
dsn2 = config["TTS_dataset"]

model_name = config["model_name"]
tokenizer_name = config["tokenizer_name"]

run_name = config["run_name"]
project_name = config["project_name"]
base_repo_id = config["save_folder"]

epochs = config["epochs"]
batch_size = 2                     # FORCE SMALL BATCH
save_steps = config["save_steps"]
pad_token = config["pad_token"]
learning_rate = config["learning_rate"]
config_ratio = config["ratio"]

# =========================
# CUDA Optimization
# =========================

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.cuda.empty_cache()

assert torch.cuda.is_available(), "GPU not available!"

# =========================
# Init W&B
# =========================

wandb.init(project=project_name, name=run_name)

# =========================
# Load Tokenizer & Model
# =========================

tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)

model.gradient_checkpointing_enable()

# =========================
# Add Custom Tokens
# =========================

number_add_tokens = 7 * 4096 + 10
new_tokens = [f"<custom_token_{i}>" for i in range(number_add_tokens + 1)]
tokenizer.add_tokens(new_tokens)
model.resize_token_embeddings(len(tokenizer))

# =========================
# Load Datasets
# =========================

ds1 = load_dataset(dsn1, split="train")
ds2 = load_dataset(dsn2, split="train")

train_dataset = ds1.concatenate(ds2)

# =========================
# Data Collator (with truncation)
# =========================

MAX_LENGTH = 1024   # IMPORTANT for 3050

def data_collator(features):

    input_ids = [f["input_ids"][:MAX_LENGTH] for f in features]

    attention_mask = [
        f.get("attention_mask", [1]*len(ids))[:MAX_LENGTH]
        for f, ids in zip(features, input_ids)
    ]

    labels = [
        f.get("labels", ids)[:MAX_LENGTH]
        for f, ids in zip(features, input_ids)
    ]

    input_ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(i, dtype=torch.long) for i in input_ids],
        batch_first=True,
        padding_value=pad_token
    )

    attention_mask = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(m, dtype=torch.long) for m in attention_mask],
        batch_first=True,
        padding_value=0
    )

    labels = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(l, dtype=torch.long) for l in labels],
        batch_first=True,
        padding_value=-100
    )

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }

# =========================
# Training Arguments (RTX 3050 Safe)
# =========================

training_args = TrainingArguments(
    output_dir=f"./{base_repo_id}",
    overwrite_output_dir=True,

    num_train_epochs=epochs,

    per_device_train_batch_size=batch_size,
    gradient_accumulation_steps=8,   # Simulates batch 16

    fp16=True,
    logging_steps=10,

    save_steps=save_steps,
    save_total_limit=2,

    learning_rate=learning_rate,
    lr_scheduler_type="cosine",

    report_to="wandb",
    remove_unused_columns=True,

    dataloader_num_workers=0,
    optim="adamw_torch"
)

# =========================
# Trainer
# =========================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=data_collator
)

trainer.train()