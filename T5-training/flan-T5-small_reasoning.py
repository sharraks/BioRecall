import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset, concatenate_datasets
from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer, Seq2SeqTrainingArguments,
    EarlyStoppingCallback
)
import evaluate
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


#setup cuda
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

#load dataset
dataset = load_dataset("pubmed_qa", "pqa_labeled")

# Human-labeled 1K → 50/20/30 split
labeled = dataset["train"].select(range(1000))
train_labeled = labeled.select(range(0, 500))
val_labeled   = labeled.select(range(500, 700))
test_labeled  = labeled.select(range(700, 1000))

# Synthetic samples (4K)
artificial = load_dataset("pubmed_qa", "pqa_artificial")
train_artificial = artificial["train"].select(range(0, 3000))
val_artificial   = artificial["train"].select(range(3000, 3500))
test_artificial  = artificial["train"].select(range(3500, 4000))

# Merge splits
train_dataset = concatenate_datasets([train_labeled, train_artificial])
val_dataset   = concatenate_datasets([val_labeled, val_artificial])
test_dataset  = concatenate_datasets([test_labeled, test_artificial])

print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")


#tokenization and preprocessing
model_name = "google/flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)


def truncate_context_to_tokens(text, max_tokens=350):
    tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
    tokens = tokens[:max_tokens]
    return tokenizer.decode(tokens)


#preprocess function for instruction
def preprocess_function(examples):
    # joined_contexts = ["\n".join(c["contexts"]) for c in examples["context"]]
    joined_contexts = [" ".join(c['contexts']) for c in examples["context"]]
    joined_contexts = [truncate_context_to_tokens(c, 350) for c in joined_contexts]
    inputs = [
        f"Instruction: Assume you are BioMedical expert. Given context and question provide a reasoning. \n context: {c} \n question: {q} \n Step-by-Step Reasoning:"
        for c, q in zip(joined_contexts, examples["question"])
    ]
    model_inputs = tokenizer(inputs, max_length=512, truncation=True)
    labels = tokenizer(examples["long_answer"], max_length=128, truncation=True)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

#mapping tokens
tokenized_train = train_dataset.map(preprocess_function, batched=True, remove_columns=train_dataset.column_names)
tokenized_val   = val_dataset.map(preprocess_function, batched=True, remove_columns=val_dataset.column_names)
tokenized_test  = test_dataset.map(preprocess_function, batched=True, remove_columns=test_dataset.column_names)

#convert tokens to torch
tokenized_train.set_format(type="torch")
tokenized_val.set_format(type="torch")
tokenized_test.set_format(type="torch")


#load model
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
model.to(device)


#val data set metrics
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
bertscore_metric = evaluate.load("bertscore")

def compute_metrics(eval_pred):
    preds, labels = eval_pred
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    r = bertscore_metric.compute(predictions=decoded_preds,
                                 references=decoded_labels,
                                 model_type="bert-base-uncased")
    return {"bertscore_f1": float(np.mean(r["f1"]))}


# train config
training_args = Seq2SeqTrainingArguments(
    output_dir="./t5-small_pubmedqa_finetuned_longanswer_reasoning",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=3e-4,
    per_device_train_batch_size=16,       
    per_device_eval_batch_size=16,
    num_train_epochs=5,
    weight_decay=0.01,
    logging_dir="./logs",
    predict_with_generate=True,
    load_best_model_at_end=True,
    metric_for_best_model="bertscore_f1",
    greater_is_better=True,
    save_total_limit=1,
    save_safetensors=True,
    save_only_model=True,
    fp16=False,                          
    dataloader_pin_memory=True,
    generation_num_beams = 8,
    report_to="none",
    push_to_hub=True,
    hub_model_id="{your_hf_username}/{your_hf_repo_name}" #change to your HF username and repo name to push to HF hub
)

#Trainer
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[
        EarlyStoppingCallback(early_stopping_patience=2)
    ]
)

#Train model and save
train_result = trainer.train()

# Push only the best model to HF Hub
trainer.push_to_hub()

#save loss and eval score
pd.DataFrame(trainer.state.log_history).to_csv("flan-t5_small_reasoning_training_log.csv", index=False)

logs = pd.read_csv("flan-t5_small_reasoning_training_log.csv")
train_loss = logs[logs["loss"].notna()][["epoch", "loss"]].drop_duplicates(subset=["epoch"])
eval_loss  = logs[logs["eval_loss"].notna()][["epoch", "eval_loss"]].drop_duplicates(subset=["epoch"])

#plot loss curves
plt.figure(figsize=(7,4))
if not train_loss.empty:
    plt.plot(train_loss["epoch"].astype(float), train_loss["loss"].astype(float), marker='o', label="Train Loss")
if not eval_loss.empty:
    plt.plot(eval_loss["epoch"].astype(float), eval_loss["eval_loss"].astype(float), marker='o', label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("flan-T5-small resoning PubMedQA Fine-Tuning (CUDA)")
plt.legend()
plt.tight_layout()
plt.savefig("flan-t5_small_reasoning_loss_plot.png")
