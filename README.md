# HiperGator PubMedQA Training and Evaluation

This repository contains scripts for fine-tuning and evaluating biomedical NLI and generative QA models on PubMedQA data. The project includes PubMedBERT-based NLI training, synthetic NLI dataset preparation, FLAN-T5 / T5 fine-tuning for long-answer generation, and evaluation workflows for model quality and hallucination.
You can check out the models on my HuggingFace handle: https://huggingface.co/sharraks97

## Repository Structure

- `PubMedBERT-NLI/`
  - `PubMedBERT-finetuning.py` - PubMedBERT NLI fine-tuning with auxiliary similarity loss and class weighting.
  - `pubmedqa_synthetic_nli.py` - synthetic NLI dataset creation script using PubMedQA and SBERT similarity.
- `T5-training/`
  - `flan-t5_small.py` - fine-tune `google/flan-t5-small` for PubMedQA long-answer generation.
  - `flan-T5-small_reasoning.py` - fine-tune reasoning focused `flan-t5-small` model on PubMedQA taking long answers as resoning drawn from context.
  - `flan-t5-base_lora.py` - LoRA based fine tuning for flan-t5-base model on PubMedQA dataset.
  - `t5_small.py` - standard `t5-small` fine-tuning for PubMedQA long-answer generation.
- `Evaluation/`
  - `reasoning_eval.py` - reasoning and hallucination evaluation using fine-tuned models and NLI scoring.
  - `nli-model-eval.py` - evaluation of PubMedBERT NLI model on synthetic PubMedQA NLI test data.
  - `t5_small_evaluation.py` - sample prediction and evaluation script for T5 generative models.
  - `flan-t5-small-resoning-eval.py` - reasoning evaluation for FLAN-T5-small models.
  - `t5_base_test_evaluation.py` - base T5 test evaluation script.

## Key Components

### PubMedBERT NLI

- Uses `microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext` as the backbone.
- Trains on synthetic NLI data from `sharraks97/PubMedQA-synthetic-nli`.
- Applies class weighting and auxiliary similarity-based loss to improve NLI training.
- Pushes models to Hugging Face Hub such as `sharraks97/biorecall-PubMedBERT-NLI`.

### T5 / FLAN-T5 PubMedQA Fine-Tuning

- Fine-tunes generative sequence-to-sequence T5 models for long answer generation on PubMedQA.
- Includes a reasoning variant for step-by-step output generation.
- Uses `PubMedQA` dataset splits with a mix of human-labeled and synthetic examples.
- Evaluates output using BERTScore and saves training logs and loss plots.

### Evaluation

- NLI evaluation computes accuracy, precision, recall, macro/micro F1, and confusion matrices.
- Generative evaluation produces sample predictions and checks model output quality.
- Reasoning evaluation uses a separate reasoning model and NLI-based hallucination scoring.

## Requirements

Install dependencies before running the scripts. The main dependencies include:

- Python 3.8+ or compatible
- PyTorch
- Transformers
- Datasets
- SentenceTransformers
- Evaluate
- scikit-learn
- pandas
- matplotlib
- seaborn
- SpaCy (`en_core_web_sm`)
- tqdm

Example install:

```bash
pip install torch transformers datasets sentence-transformers evaluate scikit-learn pandas matplotlib seaborn spacy tqdm
python -m spacy download en_core_web_sm
```

## Usage

Run training and evaluation scripts from the repository root.

### PubMedBERT NLI training

```bash
python PubMedBERT-NLI/PubMedBERT-finetuning.py
python PubMedBERT-NLI/pubmedqa_synthetic_nli.py
python PubMedBERT-finetuning1.py
```

### FLAN-T5 / T5 training

```bash
python T5-training/flan-t5_small.py
python T5-training/flan-T5-small_reasoning.py
python T5-training/t5_small.py
```

### Evaluation

```bash
python Evaluation/nli-model-eval.py
python Evaluation/t5_small_evaluation.py
python Evaluation/reasoning_eval.py
```

## Notes

- The dataset scripts assume access to Hugging Face Datasets and relevant dataset IDs.
- Models are configured to push to the Hugging Face Hub; remove or adjust `push_to_hub` settings if you do not want automatic upload.
- Training scripts use GPU when available, but can fall back to CPU.
