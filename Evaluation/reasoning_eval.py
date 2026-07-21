import torch
import pandas as pd
from torch.utils.data import DataLoader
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
# Reasoning model (fine-tuned)
reasoning_tokenizer = AutoTokenizer.from_pretrained("sharraks97/biorecall-flan-t5-small-reasoning")
reasoning_model = AutoModelForSeq2SeqLM.from_pretrained("sharraks97/biorecall-flan-t5-small-reasoning").to(device)
reasoning_model.eval()

# Concise answer model (vanilla FLAN-T5-small)
concise_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
concise_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small").to(device)
concise_model.eval()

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
test_artificial = artificial["train"].select(range(3500, 3501))

test_dataset = concatenate_datasets([test_labeled, test_artificial])

# ----------------------------
# Helper functions
# ----------------------------
def truncate_context_to_tokens(text, max_tokens=350):
    tokens = concise_tokenizer(text, add_special_tokens=False)["input_ids"]
    tokens = tokens[:max_tokens]
    return concise_tokenizer.decode(tokens)

def generate_reasoning(context, question, max_length=128):
    inputs = reasoning_tokenizer(
        f"Assume you are BioMedical expert. Given context and question provide a reasoning. \n context: {context} \n question: {question} \n Step-by-Step Reasoning: ",
        return_tensors="pt", truncation=True, padding="max_length", max_length=512
    ).to(device)
    with torch.no_grad():
        outputs = reasoning_model.generate(**inputs, max_length=max_length)
    return reasoning_tokenizer.decode(outputs[0], skip_special_tokens=True)

def generate_answer_from_reasoning(reasoning, question, max_length=128):
    inputs = concise_tokenizer(
        f"Assume You are BioMedical expert. Given, \n Reasoning: {reasoning} \n question: {question}\n  Generate Answer:",
        return_tensors="pt", truncation=True, padding="max_length", max_length=512
    ).to(device)
    with torch.no_grad():
        outputs = concise_model.generate(**inputs, max_length=max_length)
    return concise_tokenizer.decode(outputs[0], skip_special_tokens=True)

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
# Run evaluation
# ----------------------------
all_entailment = []
all_neutral = []
all_contradiction = []
all_hallucination = []

for example in tqdm(test_dataset, desc="Evaluating"):
    # Join list of strings from context dict
    context_list = example["contexts"] if "contexts" in example else example["context"]["contexts"]
    context = " ".join(context_list)
    context = truncate_context_to_tokens(context, 350)
    question = example["question"]
    
    reasoning = generate_reasoning(context, question)
    generated_answer = generate_answer_from_reasoning(reasoning, question)
    entailment, neutral, contradiction, hallucination = get_nli_scores(context, reasoning)
    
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
print("\nFinal Metrics over Test Set:")
for k, v in final_metrics.items():
    print(f"{k}: {v:.4f}")

pd.DataFrame([final_metrics]).to_csv("pubmedqa_reasoning_eval_metrics.csv", index=False)
