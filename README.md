# 📉 The Tokenizer Trap: Overcoming O(n²) Compute Bloat in Domain-Specific LLMs

## 🧠 The Problem
When training Large Language Models (LLMs) on highly specialized domains (Medical, Legal, Finance), using general-purpose tokenizers (like Llama-3's) causes **Sequence Length Bloat**. 
Because domain-specific words (e.g., "glioblastoma") are out-of-vocabulary, general tokenizers shatter them into multiple subwords. Due to the Transformer's **O(n²) self-attention complexity**, a 3x increase in token sequence length results in a **9x increase in compute and memory costs**.

## 🛠️ The Solution & Experiment
This project empirically proves that training a **Domain-Specific BPE Tokenizer** solves this compute trap. 
I processed 100,000 medical documents from the `medmcqa` dataset, comparing the standard Llama 3 tokenizer against a custom BPE tokenizer trained from scratch on the medical corpus.

## 📊 Results
![Tokenizer Comparison Results](tokenizer_comparison.png)
* **Fertility Drop:** The custom tokenizer reduced the tokens-per-word ratio from `1.63` to `1.00`.
* **Compute Savings:** By avoiding subword shattering, the theoretical O(n²) self-attention compute cost was reduced by roughly **50%**dropping from a 1.33x multiplier down to 0.67x).

## 🚀 How to Run
```bash
git clone https://github.com/yourusername/tokenizer-trap.git
pip install -r requirements.txt
huggingface-cli login
python tokenizer_experiment.py