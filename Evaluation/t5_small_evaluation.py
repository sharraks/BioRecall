import torch
import pandas as pd
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq
from datasets import load_dataset, concatenate_datasets
from tqdm.auto import tqdm
import evaluate
import numpy as np

#setup cuda
device = torch.device("mps" if torch.mps.is_available() else "cpu")
print("Using device:", device)

#Load trained model and tokenizer
model_name_or_path = "sharraks97/biorecall-flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)
model.to(device)
model.eval()

#Load and preprocess test dataset
dataset = load_dataset("pubmed_qa", "pqa_labeled")
labeled = dataset["train"].select(range(1000))
test_labeled  = labeled.select(range(700, 1000))

artificial = load_dataset("pubmed_qa", "pqa_artificial")
test_artificial = artificial["train"].select(range(3500, 4000))

test_dataset = concatenate_datasets([test_labeled, test_artificial])

def truncate_context_to_tokens(text, max_tokens=350):
    tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
    tokens = tokens[:max_tokens]
    return tokenizer.decode(tokens)

def preprocess_function(examples):
    # joined_contexts = ["\n".join(c['contexts']) for c in examples["context"]]
    joined_contexts = [" ".join(c['contexts']) for c in examples["context"]]
    joined_contexts = [truncate_context_to_tokens(c, 350) for c in joined_contexts]
    inputs = [
        f"Assume you are BioMedical expert. Given \n context: {c} \n question: {q} \n Answer: "
        for c, q in zip(joined_contexts, examples["question"])
    ]
    model_inputs = tokenizer(inputs, max_length=512, truncation=True)
    labels = tokenizer(examples["long_answer"], max_length=128, truncation=True)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs
tokenized_test = test_dataset.map(preprocess_function, batched=True, remove_columns=test_dataset.column_names)
tokenized_test.set_format(type="torch")

#Data collator & DataLoader
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
test_dataloader = DataLoader(tokenized_test, batch_size=8, shuffle=False, collate_fn=data_collator, pin_memory=False)


# ==== Inspect 3 sample predictions ====
print("\n=== Sample Predictions (3 examples) ===\n")

sample_idx = [0, 1, 2]   # choose any indices you want
for i in sample_idx:
    sample = tokenized_test[i]
    question = test_dataset[i]["question"]
    
    input_ids = sample["input_ids"].unsqueeze(0).to(device)
    attention_mask = sample["attention_mask"].unsqueeze(0).to(device)

    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=128,
            num_beams=4
        )
    
    pred = tokenizer.decode(output[0], skip_special_tokens=True)
    ref  = tokenizer.decode(
        torch.where(sample["labels"] != -100,
                    sample["labels"],
                    tokenizer.pad_token_id),
        skip_special_tokens=True
    )

    print(f"--- Example {i+1} ---")
    print(f"Question:\n{question}\n")
    print(f"Prediction:\n{pred}\n")
    print(f"Ground Truth:\n{ref}\n")