import numpy as np
from datasets import load_dataset, Dataset
from sentence_transformers import SentenceTransformer, util
import spacy

# sentence splitter
nlp = spacy.load("en_core_web_sm")

def sentence_extractor(text):
    doc = nlp(text.strip())
    return [sent.text for sent in doc.sents]

# Load SBERT for semantic similarity
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Load a subset of PubMedQA
pubmed = load_dataset("pubmed_qa", "pqa_labeled")["train"].select(range(1000))

def extract_premises(contexts):
    return " ".join(contexts)

def extract_hypotheses(ans):
    return sentence_extractor(ans)


def label_pair(p, h):
    e1 = model.encode(p, convert_to_tensor=True)
    e2 = model.encode(h, convert_to_tensor=True)
    sim = util.cos_sim(e1, e2).item()
    if sim > 0.70: return "entailment", sim
    if sim < 0.10: return "contradiction", sim
    return "neutral", sim

premises, hypotheses, labels, sims = [], [], [], []
premise_ids, hypothesis_ids = [], []
contrastive_p, contrastive_h, contrastive_l = [], [], []

for i, ex in enumerate(pubmed):
    p = extract_premises(ex["context"]["contexts"])
    hs = extract_hypotheses(ex["long_answer"])

    if not p: 
        continue

    if not hs:
        continue

    # main pairs
    for h in hs:
        lab, sim = label_pair(p, h)
        premises.append(p)
        hypotheses.append(h)
        labels.append(lab)
        sims.append(sim)

    # contrastive: use hypotheses from another example
    hs2 = extract_hypotheses(pubmed[(i+5) % len(pubmed)]["long_answer"])
    if hs2:
        for h2 in hs2[:2]:
            lab, _ = label_pair(p, h2)
            if lab == "entailment":
                lab = "neutral"
            contrastive_p.append(p)
            contrastive_h.append(h2)
            contrastive_l.append("contradiction")

# build dataset
data = Dataset.from_dict({
    "premise": premises + contrastive_p,
    "hypothesis": hypotheses + contrastive_h,
    "label": labels + contrastive_l,
    "similarity": sims + [-1]*len(contrastive_p)
})

data = data.shuffle(seed=42)
data.push_to_hub("{your_hf_username}/{your_hf_repo_name}") #change to your HF username and repo name to push to HF hub  
