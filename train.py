import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from datasets import load_dataset

# Check for GPU
print(torch.cuda.is_available())
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(f"Using device: {device}")

# Load model and tokenizer
model_name = "gpt2"
model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
tokenizer = AutoTokenizer.from_pretrained(model_name)

tokenizer.pad_token = tokenizer.eos_token  # Ensure pad_token is set

# Load dataset
dataset = load_dataset("tatsu-lab/alpaca", split="train")

# Tokenization function
def tokenize_with_labels(examples):
    model_inputs = tokenizer(examples["text"], truncation=True, padding="max_length", max_length=512)
    model_inputs["labels"] = model_inputs["input_ids"].copy()
    return model_inputs

def data_collator(data):
    batch = {
        'input_ids': torch.stack([torch.tensor(f['input_ids']).to(device) for f in data]),
        'attention_mask': torch.stack([torch.tensor(f['attention_mask']).to(device) for f in data]),
        'labels': torch.stack([torch.tensor(f['labels']).to(device) for f in data]) if 'labels' in data[0] else None
    }
    return batch

# Tokenize dataset
tokenized_datasets = dataset.map(tokenize_with_labels, batched=True)
train_test_split = tokenized_datasets.train_test_split(test_size=0.1)
train_dataset = train_test_split['train']
eval_dataset = train_test_split['test']

# Keep only necessary columns
columns = ["input_ids", "attention_mask", "labels"]
train_dataset = train_dataset.remove_columns([col for col in train_dataset.column_names if col not in columns])
eval_dataset = eval_dataset.remove_columns([col for col in eval_dataset.column_names if col not in columns])

# Training arguments
training_args = TrainingArguments(
    output_dir="./trained_model",
    overwrite_output_dir=True,
    per_device_train_batch_size=8,  # Increased for better GPU usage
    per_device_eval_batch_size=8,
    save_total_limit=1,
    save_strategy="epoch",
    logging_dir="./logs",
    eval_strategy="epoch",
    do_eval=True,
    remove_unused_columns=False,
    fp16=True if torch.cuda.is_available() else False,  # Enable mixed precision training on GPU
    dataloader_pin_memory=False,  # Explicitly disable pin_memory for GPU usage
)

# Trainer setup
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator
)

# Train
trainer.train()

# Save model & tokenizer
model.save_pretrained("./trained_model")
tokenizer.save_pretrained("./trained_model")
