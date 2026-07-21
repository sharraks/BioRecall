import torch
import numpy as np
from datasets import load_dataset, DatasetDict
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tqdm.auto import tqdm
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

#setup device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

#synthetic dataset
dataset = load_dataset("sharraks97/PubMedQA-synthetic-nli")
dataset = dataset.class_encode_column("label") 

label2id = {"entailment": 0, "neutral": 1, "contradiction": 2}
id2label = {v: k for k, v in label2id.items()}

# Stratified split 70/10/20 (train/val/test)
splits = dataset["train"].train_test_split(test_size=0.20, stratify_by_column="label", seed=42)
temp = splits["train"].train_test_split(test_size=0.125, stratify_by_column="label", seed=42)
dataset = DatasetDict({
    "train": temp["train"],
    "val": temp["test"],
    "test": splits["test"]
})

#load model and tokenize
model_name = "sharraks97/biorecall-PubMedBERT-NLI" 
tokenizer_model = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"

tokenizer = AutoTokenizer.from_pretrained(tokenizer_model)
model = AutoModelForSequenceClassification.from_pretrained(model_name)
model.to(device)
model.eval()

#tokenization
def tokenize(batch):
    enc = tokenizer(
        batch["premise"],
        batch["hypothesis"],
        truncation=True,
        padding="max_length",
        max_length=512
    )
    enc["labels"] = [label2id[l] if isinstance(l, str) else l for l in batch["label"]]
    return enc

tokenized_test = dataset["test"].map(tokenize, batched=True, remove_columns=dataset["test"].column_names)
tokenized_test.set_format(type="torch")

test_loader = DataLoader(tokenized_test, batch_size=16, shuffle=False)

#evaluation
all_preds = []
all_labels = []

for batch in tqdm(test_loader, desc="Evaluating"):
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        preds = torch.argmax(logits, dim=-1)

    all_preds.extend(preds.cpu().numpy())
    all_labels.extend(labels.cpu().numpy())

#metrics
accuracy = accuracy_score(all_labels, all_preds)
f1_macro = f1_score(all_labels, all_preds, average="macro")
precision_macro = precision_score(all_labels, all_preds, average="macro")
recall_macro = recall_score(all_labels, all_preds, average="macro")

f1_micro = f1_score(all_labels, all_preds, average="micro")
precision_micro = precision_score(all_labels, all_preds, average="micro")
recall_micro = recall_score(all_labels, all_preds, average="micro")

f1_per_class = f1_score(all_labels, all_preds, average=None)
precision_per_class = precision_score(all_labels, all_preds, average=None)
recall_per_class = recall_score(all_labels, all_preds, average=None)

print("\nNLI Test Metrics on Synthetic Dataset:")
print(f"Accuracy: {accuracy:.4f}")
print(f"F1 Macro: {f1_macro:.4f}")
print(f"Precision Macro: {precision_macro:.4f}")
print(f"Recall Macro: {recall_macro:.4f}")
print(f"F1 Micro: {f1_micro:.4f}")
print(f"Precision Micro: {precision_micro:.4f}")
print(f"Recall Micro: {recall_micro:.4f}\n")

for i, label in id2label.items():
    print(f"Class '{label}' - Precision: {precision_per_class[i]:.4f}, Recall: {recall_per_class[i]:.4f}, F1: {f1_per_class[i]:.4f}")
    
    
cm = confusion_matrix(all_labels, all_preds)
print("\nConfusion Matrix:")
print(cm)

# Save as figure
plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=list(id2label.values()),
    yticklabels=list(id2label.values()),
    cmap="Blues"
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix - NLI Synthetic Test Set")
plt.tight_layout()
plt.savefig("nli_synthetic_confusion_matrix.png", dpi=300)
plt.close()