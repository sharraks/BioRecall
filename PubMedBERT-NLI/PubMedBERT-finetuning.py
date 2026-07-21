import torch
import torch.nn as nn
import numpy as np
from datasets import load_dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    default_data_collator
)
from sklearn.metrics import accuracy_score, f1_score
from sentence_transformers import CrossEncoder
from sentence_transformers import SentenceTransformer, util

# ===============================
# Device
# ===============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ===============================
# Load dataset and create splits
# ===============================
dataset = load_dataset("sharraks97/PubMedQA-synthetic-nli")
dataset = dataset.class_encode_column("label")

# Stratified 80/10/10 split
splits = dataset["train"].train_test_split(test_size=0.20, stratify_by_column="label", seed=42)
temp = splits["train"].train_test_split(test_size=0.125, stratify_by_column="label", seed=42)
dataset = DatasetDict({
    "train": temp["train"],
    "val": temp["test"],
    "test": splits["test"]
})

label2id = {"entailment": 0, "neutral": 1, "contradiction": 2}
id2label = {v: k for k, v in label2id.items()}

# ===============================
# Cross-Encoder auxiliary scores
# ===============================
# cross = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# def add_ce_score(batch):
#     pairs = list(zip(batch["premise"], batch["hypothesis"]))
#     batch["ce_score"] = cross.predict(pairs).tolist()
#     return batch

sbert = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
def add_ce_score(batch):
    scores = []
    for p, h in zip(batch["premise"], batch["hypothesis"]):
        e1 = sbert.encode(p, convert_to_tensor=True)
        e2 = sbert.encode(h, convert_to_tensor=True)
        sim = util.cos_sim(e1, e2).item()
        sim = max(0.0, min(1.0, sim))
        scores.append(float(sim))
    batch["ce_score"] = scores
    return batch

for split in dataset:
    dataset[split] = dataset[split].map(add_ce_score, batched=True)

# ===============================
# Tokenization
# ===============================
model_name = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize(batch):
    enc = tokenizer(batch["premise"], batch["hypothesis"],
                    truncation=True, padding="max_length", max_length=512)
    enc["labels"] = [label2id[l] if isinstance(l, str) else l for l in batch["label"]]
    # Ensure ce_score exists
    enc["ce_score"] = [float(x) if x is not None else 0.0 for x in batch.get("ce_score", [0.0]*len(batch["premise"]))]
    return enc

dataset = dataset.map(tokenize, batched=True)

# ===============================
# Compute class weights
# ===============================
counts = np.bincount(dataset["train"]["labels"])
total = counts.sum()
class_weights = torch.tensor(total / (3 * counts), dtype=torch.float32)
print("Class weights:", class_weights)

# ===============================
# Metrics
# ===============================
def compute_metrics(pred):
    preds = np.argmax(pred.predictions, axis=1)
    labels = pred.label_ids
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro")
    }

# ===============================
# Model
# ===============================
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=3,
    id2label=id2label,
    label2id=label2id
)

# ===============================
# Custom collator
# ===============================
def collate_fn(batch):
    input_ids = torch.stack([torch.tensor(x["input_ids"]) for x in batch])
    attention_mask = torch.stack([torch.tensor(x["attention_mask"]) for x in batch])
    token_type_ids = torch.stack([torch.tensor(x.get("token_type_ids", 0)) for x in batch])
    labels = torch.tensor([x["labels"] for x in batch], dtype=torch.long)
    ce_score = torch.tensor([x.get("ce_score", 0.0) for x in batch], dtype=torch.float)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": token_type_ids,
        "labels": labels,
        "ce_score": ce_score
    }

# ===============================
# Weighted CrossEntropy Loss
# ===============================
class WeightedCELoss(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weights)
    def forward(self, logits, labels):
        return self.ce(logits, labels)

# ===============================
# Custom Trainer
# ===============================
class PubMedNLITrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs["labels"]
        ce_score = inputs["ce_score"]

        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            token_type_ids=inputs.get("token_type_ids", None)
        )
        logits = outputs.logits

        loss_fn = WeightedCELoss(self.class_weights.to(model.device))
        loss_main = loss_fn(logits, labels)
        loss_aux = ((logits.softmax(dim=-1)[:,0] - ce_score)**2).mean()
        loss = loss_main + 0.2 * loss_aux

        return (loss, outputs) if return_outputs else loss


# ===============================
# Training arguments
# ===============================
args = TrainingArguments(
    output_dir="./pubmedbert-nli",
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    gradient_accumulation_steps=2,
    learning_rate=3e-5,
    num_train_epochs=4,
    warmup_ratio=0.1,
    weight_decay=0.01,
    logging_steps=50,
    report_to="none",
    push_to_hub=True,
    hub_model_id="{your_hf_username}/{your_hf_repo_name}" #change to your HF username and repo name to push to HF hub
)

# ===============================
# Trainer initialization
# ===============================
trainer = PubMedNLITrainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["val"],
    compute_metrics=compute_metrics,
    class_weights=class_weights,
    data_collator=collate_fn
)

# ===============================
# Train and push
# ===============================
trainer.train()
trainer.push_to_hub("Finished NLI Training")
