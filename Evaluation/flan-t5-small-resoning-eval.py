import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification
from datasets import load_dataset, concatenate_datasets
from tqdm.auto import tqdm
import torch.nn.functional as F
import numpy as np

# ----------------------------
# Setup device
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ----------------------------
# Load models
# ----------------------------
# Baseline answer model (vanilla FLAN-T5-small)
baseline_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
baseline_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small").to(device)
baseline_model.eval()

# PubMedBERT-NLI model
nli_model_name = "sharraks97/biorecall-PubMedBERT-NLI"
nli_tokenizer = AutoTokenizer.from_pretrained("microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext")
nli_model = AutoModelForSequenceClassification.from_pretrained(nli_model_name).to(device)
nli_model.eval()
label2id = {"entailment": 0, "neutral": 1, "contradiction": 2}

# ----------------------------
# Load test dataset
# ----------------------------
labeled = load_dataset("pubmed_qa", "pqa_labeled")
test_labeled = labeled["train"].select(range(700, 1000))  

artificial = load_dataset("pubmed_qa", "pqa_artificial")
test_artificial = artificial["train"].select(range(3500, 4000))

test_dataset = concatenate_datasets([test_labeled, test_artificial])

# ----------------------------
# Helper functions
# ----------------------------
def truncate_context_to_tokens(text, max_tokens=350):
    tokens = baseline_tokenizer(text, add_special_tokens=False)["input_ids"]
    tokens = tokens[:max_tokens]
    return baseline_tokenizer.decode(tokens)

def generate_baseline_answer(context, question, max_length=128):
    inputs = baseline_tokenizer(
        f"Given context: {context} \n Question: {question} \n Answer:",
        return_tensors="pt", truncation=True, padding="max_length", max_length=512
    ).to(device)
    with torch.no_grad():
        outputs = baseline_model.generate(**inputs, max_length=max_length)
    return baseline_tokenizer.decode(outputs[0], skip_special_tokens=True)

def get_nli_scores(context, generated_answer):
    inputs = nli_tokenizer(context, generated_answer,
                           return_tensors="pt", truncation=True, padding="max_length", max_length=512).to(device)
    with torch.no_grad():
        logits = nli_model(**inputs).logits
        probs = F.softmax(logits, dim=-1)
    entailment = probs[0, label2id["entailment"]].item()
    neutral = probs[0, label2id["neutral"]].item()
    contradiction = probs[0, label2id["contradiction"]].item()
    hallucination = (contradiction + 0.5 * neutral) / (entailment + neutral + contradiction + 1e-8)
    return entailment, neutral, contradiction, hallucination

# ----------------------------
# Run baseline evaluation
# ----------------------------
all_entailment = []
all_neutral = []
all_contradiction = []
all_hallucination = []

for example in tqdm(test_dataset, desc="Evaluating Baseline Model"):
    # Join list of strings from context dict
    context_list = example["contexts"] if "contexts" in example else example["context"]["contexts"]
    context = " ".join(context_list)
    context = truncate_context_to_tokens(context, 350)
    question = example["question"]
    
    generated_answer = generate_baseline_answer(context, question)
    entailment, neutral, contradiction, hallucination = get_nli_scores(context, generated_answer)
    
    all_entailment.append(entailment)
    all_neutral.append(neutral)
    all_contradiction.append(contradiction)
    all_hallucination.append(hallucination)

# ----------------------------
# Compute average metrics
# ----------------------------
final_metrics = {
    "Average_Entailment": float(np.mean(all_entailment)),
    "Average_Neutral": float(np.mean(all_neutral)),
    "Average_Contradiction": float(np.mean(all_contradiction)),
    "Average_Hallucination": float(np.mean(all_hallucination))
}

# Print and save
print("\nFinal Metrics over Baseline Test Set:")
for k, v in final_metrics.items():
    print(f"{k}: {v:.4f}")

pd.DataFrame([final_metrics]).to_csv("pubmedqa_baseline_nli_eval_metrics.csv", index=False)
