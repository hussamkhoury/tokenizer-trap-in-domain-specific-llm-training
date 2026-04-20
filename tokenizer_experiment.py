import logging
from typing import Dict, List

import matplotlib.pyplot as plt
from datasets import load_dataset
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from tqdm import tqdm
from transformers import AutoTokenizer

# Set up professional logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class TokenizerExperiment:
    def __init__(self, sample_size: int = 50000):
        self.sample_size = sample_size
        self.corpus: List[str] = []

    def load_medical_corpus(self) -> None:
        """Loads a subset of a medical dataset from HuggingFace."""
        logger.info(f"Loading {self.sample_size} samples from the medical corpus...")
        # Using 'medmcqa' as an example medical domain dataset
        dataset = load_dataset("medmcqa", split="train", streaming=True)

        # Extract the text (questions/explanations)
        self.corpus = [
            example["question"] + " " + (example["exp"] or "")
            for _, example in zip(range(self.sample_size), dataset)
        ]
        logger.info("Corpus loaded successfully.")

    def evaluate_tokenizer(
        self, tokenizer, is_hf_tokenizer: bool = True
    ) -> Dict[str, float]:
        """
        Evaluates a tokenizer on the corpus to find Fertility and O(n^2) compute cost.
        """
        total_words = 0
        total_tokens = 0
        total_compute_cost = 0  # Represents sum of (sequence_length^2)

        logger.info("Evaluating tokenizer over the corpus...")
        for text in tqdm(self.corpus, desc="Tokenizing"):
            words_count = len(text.split())

            # Different tokenizers have slightly different call methods
            if is_hf_tokenizer:
                tokens = tokenizer.encode(text, add_special_tokens=False)
            else:
                tokens = tokenizer.encode(text).ids

            token_count = len(tokens)

            total_words += words_count
            total_tokens += token_count
            total_compute_cost += token_count**2  # O(n^2) Attention Cost

        fertility = total_tokens / max(total_words, 1)

        return {
            "fertility": fertility,
            "total_tokens": total_tokens,
            "attention_compute_cost": total_compute_cost,
        }

    def train_custom_domain_tokenizer(self, vocab_size: int = 32000) -> Tokenizer:
        """Trains a Byte-Pair Encoding (BPE) tokenizer from scratch on the loaded corpus."""
        logger.info(f"Training custom BPE tokenizer with vocab size {vocab_size}...")

        # Initialize an empty BPE tokenizer
        custom_tokenizer = Tokenizer(models.BPE())
        custom_tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

        # Configure the trainer
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size, special_tokens=["<pad>", "<unk>", "<s>", "</s>"]
        )

        # Train on our medical text
        custom_tokenizer.train_from_iterator(self.corpus, trainer=trainer)
        logger.info("Custom tokenizer training complete.")

        return custom_tokenizer

    def plot_results(self, results: Dict[str, Dict[str, float]]) -> None:
        """Generates a professional bar chart comparing the tokenizers."""
        labels = list(results.keys())
        fertility_scores = [results[label]["fertility"] for label in labels]
        compute_costs = [results[label]["attention_compute_cost"] for label in labels]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Plot 1: Fertility (Tokens per word)
        ax1.bar(labels, fertility_scores, color=["#ff9999", "#66b3ff"])
        ax1.set_title("Tokenizer Fertility (Tokens per Word)")
        ax1.set_ylabel("Fertility (Lower is better)")
        for i, v in enumerate(fertility_scores):
            ax1.text(i, v + 0.05, f"{v:.2f}", ha="center", fontweight="bold")

        # Plot 2: O(n^2) Attention Compute Cost
        # Normalize the compute cost relative to the baseline for readability
        baseline_cost = compute_costs[0]
        normalized_costs = [cost / baseline_cost for cost in compute_costs]

        ax2.bar(labels, normalized_costs, color=["#ff9999", "#66b3ff"])
        ax2.set_title("Relative O(n²) Compute Cost")
        ax2.set_ylabel("Cost Multiplier (Lower is better)")
        for i, v in enumerate(normalized_costs):
            ax2.text(i, v + 0.05, f"{v:.2f}x", ha="center", fontweight="bold")

        plt.suptitle(
            "The Tokenizer Trap: General vs Domain-Specific Tokenization", fontsize=14
        )
        plt.tight_layout()
        plt.savefig("tokenizer_comparison.png", dpi=300)
        logger.info("Plot saved as 'tokenizer_comparison.png'")
        plt.show()


if __name__ == "__main__":
    # 1. Initialize the experiment
    experiment = TokenizerExperiment(sample_size=100000)
    experiment.load_medical_corpus()

    results = {}

    # 2. Baseline: General Purpose Tokenizer (Llama 3)
    logger.info("Loading General Tokenizer (Llama 3)...")
    try:
        # Note: Requires `huggingface-cli login`
        llama_tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B")
        results["Llama 3 (General)"] = experiment.evaluate_tokenizer(
            llama_tokenizer, is_hf_tokenizer=True
        )
    except Exception as e:
        logger.error(f"Could not load Llama 3. Are you logged in to HF? Error: {e}")
        logger.info("Falling back to GPT-2 tokenizer for baseline demonstration.")
        fallback_tokenizer = AutoTokenizer.from_pretrained("gpt2")
        results["GPT-2 (General)"] = experiment.evaluate_tokenizer(
            fallback_tokenizer, is_hf_tokenizer=True
        )

    # 3. The Solution: Train Domain-Specific Tokenizer
    custom_tokenizer = experiment.train_custom_domain_tokenizer(vocab_size=32000)
    results["Custom (Medical)"] = experiment.evaluate_tokenizer(
        custom_tokenizer, is_hf_tokenizer=False
    )

    # 4. Visualize the proof
    experiment.plot_results(results)
