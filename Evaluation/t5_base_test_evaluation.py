import torch
import pandas as pd
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq
from datasets import load_dataset, concatenate_datasets
from tqdm.auto import tqdm
import evaluate
import numpy as np

#setup cuda
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
        f"Assume you are BioMedical Expert. Given \n context: {c} \n question: {q} \n Answer: "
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

#Load metrics
bleu_metric  = evaluate.load("bleu")
rouge_metric = evaluate.load("rouge")
bertscore_metric = evaluate.load("bertscore")

#Run inference
all_preds = []
all_refs = []

for batch in tqdm(test_dataloader, desc="Generating"):
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask if attention_mask is not None else None,
            max_new_tokens=128,
            num_beams=4
        )

    decoded_preds = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    labels = batch["labels"]
    decoded_labels = tokenizer.batch_decode(
        torch.where(labels != -100, labels, tokenizer.pad_token_id),
        skip_special_tokens=True
    )

    all_preds.extend(decoded_preds)
    all_refs.extend(decoded_labels)

#Compute standard metrics
bleu   = bleu_metric.compute(predictions=all_preds, references=[[r] for r in all_refs])
rouge  = rouge_metric.compute(predictions=all_preds, references=all_refs)

exact_matches = [int(p.strip().lower() == r.strip().lower()) for p, r in zip(all_preds, all_refs)]
f1_scores = []
for p, r in zip(all_preds, all_refs):
    p_toks, r_toks = p.split(), r.split()
    if (not p_toks) or (not r_toks):
        f1_scores.append(0.0)
    else:
        overlap = len(set(p_toks) & set(r_toks))
        prec = overlap / len(p_toks)
        rec  = overlap / len(r_toks)
        f1_scores.append(2*prec*rec/(prec+rec+1e-8))

#Compute BERTScore for multiple models
bertscore_models = {
    "BERT_Base": "bert-base-uncased",
    "BioBERT_PubMed": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract"
}

bertscore_results = {}
for name, model_type in bertscore_models.items():
    bert = bertscore_metric.compute(predictions=all_preds, references=all_refs,
                                   model_type=model_type,num_layers=12, batch_size=32)
    bertscore_results[name] = float(np.mean(bert["f1"]))

#Combine metrics
final_metrics = {
    "BLEU": float(bleu.get("bleu", 0.0)),
    "ROUGE_L": float(rouge.get("rougeL", 0.0)),
    "Exact_Match": float(np.mean(exact_matches)),
    "F1_Score": float(np.mean(f1_scores))
}
final_metrics.update(bertscore_results)

#Save and print metrics
print("\nFinal Test Metrics:")
for k, v in final_metrics.items():
    print(f"{k}: {v:.4f}")

pd.DataFrame([final_metrics]).to_csv("t5-small-generation_metrics_multi_bertscore_baseline.csv", index=False)
