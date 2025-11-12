dataset_path = "/chatbot/benchmark/translation/flores_en_zh_traditional.csv"

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from sacrebleu import corpus_bleu, corpus_chrf

from hirag_prod.configs.functions import get_config_manager, initialize_config_manager
from hirag_prod.resources.functions import (
    get_resource_manager,
    get_translator,
    initialize_resource_manager,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
from dotenv import load_dotenv

load_dotenv("/chatbot/.env", override=True)


def _contains_cjk(text: str) -> bool:
    """Heuristically detect if text contains CJK characters.

    Covers common ranges: CJK Unified Ideographs, Extension A, B, Hiragana,
    Katakana, Hangul. This is sufficient to choose BLEU tokenization.
    """
    for ch in text:
        code = ord(ch)
        if (
            0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
            or 0x3400 <= code <= 0x4DBF  # CJK Extension A
            or 0x20000 <= code <= 0x2A6DF  # CJK Extension B
            or 0x3040 <= code <= 0x309F  # Hiragana
            or 0x30A0 <= code <= 0x30FF  # Katakana
            or 0xAC00 <= code <= 0xD7AF  # Hangul Syllables
        ):
            return True
    return False


def load_translation_dataset(
    csv_path: str = None, split: str = None, max_samples: int = None
) -> Tuple[List[str], List[str], pd.DataFrame]:
    if csv_path is None:
        csv_path = dataset_path

    logger.info(f"Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)

    # Filter by split if specified
    if split is not None:
        original_size = len(df)
        df = df[df["split"] == split]
        logger.info(
            f"Filtered to split '{split}': {len(df)} samples (from {original_size})"
        )

    # Limit number of samples if specified
    if max_samples is not None:
        df = df.head(max_samples)
        logger.info(f"Limited to {max_samples} samples")

    english_texts = df["english"].tolist()
    chinese_references = df["Chinese (Traditional)"].tolist()

    logger.info(f"Loaded {len(english_texts)} translation pairs")

    return english_texts, chinese_references, df


def calculate_bleu_score(predictions: List[str], references: List[str]) -> float:
    """Compute SacreBLEU with automatic tokenization selection.

    For Chinese/Japanese/Korean references, use tokenize='zh' which handles
    CJK tokenization better. Otherwise, fall back to the default '13a'.
    """
    # sacrebleu expects references as list of lists (for multiple references per prediction)
    refs = [[ref] for ref in references]
    # Auto-detect CJK in references
    has_cjk = any(_contains_cjk(r) for r in references)
    tokenize = "zh" if has_cjk else "13a"
    bleu = corpus_bleu(predictions, list(zip(*refs)), tokenize=tokenize)
    return bleu.score


def calculate_chrf_score(
    predictions: List[str], references: List[str], *, word_order: int = 0
) -> float:
    """Compute chrF or chrF++.

    Args:
        predictions: system outputs
        references: reference translations (single reference per sample)
        word_order: 0 for chrF (char-only); 2 for chrF++ (adds word n-grams up to 2)
    """
    refs = [[ref] for ref in references]
    chrf = corpus_chrf(predictions, list(zip(*refs)), word_order=word_order)
    return chrf.score


def evaluate_translations(
    predictions: List[str], references: List[str]
) -> Dict[str, float]:
    if len(predictions) != len(references):
        raise ValueError(
            f"Number of predictions ({len(predictions)}) must match "
            f"number of references ({len(references)})"
        )

    metrics = {
        "bleu": calculate_bleu_score(predictions, references),
        "chrf": calculate_chrf_score(predictions, references, word_order=0),
        "chrfpp": calculate_chrf_score(predictions, references, word_order=2),
        "num_samples": len(predictions),
    }

    return metrics


def print_evaluation_results(metrics: Dict[str, float]) -> None:
    logger.info("=" * 60)
    logger.info("Translation Evaluation Results")
    logger.info("=" * 60)
    logger.info(f"Number of samples: {metrics['num_samples']}")
    logger.info(f"BLEU Score:        {metrics['bleu']:.2f}")
    logger.info(f"chrF Score:        {metrics['chrf']:.2f}")
    if "chrfpp" in metrics and metrics["chrfpp"] is not None:
        logger.info(f"chrF++ Score:      {metrics['chrfpp']:.2f}")
    logger.info("=" * 60)


def save_results_to_json(
    results: Dict, output_path: str = None, include_timestamp: bool = True
) -> str:
    if output_path is None:
        # Generate filename with model name
        model_name = results.get("model_name", "unknown_model")
        # Clean model name for filename (replace slashes and spaces)
        safe_model_name = model_name.replace("/", "_").replace(" ", "_")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = (
            f"/chatbot/logs/translation_eval_{safe_model_name}_{timestamp}.json"
        )

    # Create output directory if it doesn't exist
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Add timestamp if requested
    if include_timestamp:
        results["evaluation_timestamp"] = datetime.now().isoformat()

    # Save to JSON file with proper formatting
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logger.info(f"Results saved to: {output_file}")
    return str(output_file)


async def run_translation_batch(
    texts: List[str], translator, dest: str, batch_size: int = 10
) -> List[str]:
    translations: List[str] = []
    failed_indices: List[int] = []
    total = len(texts)

    logger.info(f"Starting translation of {total} texts...")

    for i in range(0, total, batch_size):
        batch = texts[i : i + batch_size]
        batch_end = min(i + batch_size, total)

        # Translate each text in the batch (isolate errors per item)
        for j, text in enumerate(batch):
            idx = i + j
            try:
                translation = await translator.translate(text, dest=dest)
                translations.append(translation.text)
            except Exception as e:
                # Handle provider safety/mode errors (e.g., data_inspection_failed)
                logger.warning(
                    f"Translation failed for sample #{idx} with error: {e}. Marking as [BLOCKED] and continuing."
                )
                translations.append("[BLOCKED]")
                failed_indices.append(idx)

        logger.info(
            f"Translated {batch_end}/{total} texts ({batch_end/total*100:.1f}%)"
        )

    if failed_indices:
        logger.info(
            f"Translation complete with {len(failed_indices)} blocked/failed items. First few: {failed_indices[:10]}"
        )
    else:
        logger.info("Translation complete without errors!")
    return translations


async def main():
    """Main evaluation function."""
    logger.info("Starting translator evaluation...")

    # Setup environment
    initialize_config_manager(cli_options_dict={"debug": False})
    config_manager = get_config_manager()
    await initialize_resource_manager()
    translator = get_translator()

    try:
        # Log translator configuration
        translator_model_name = config_manager.translator_config.model_name
        logger.info(f"Using translator model: {translator_model_name}")

        # Load dataset (you can adjust split and max_samples as needed)
        english_texts, chinese_references, df = load_translation_dataset(
            split="dev",  # Use dev split for evaluation
            max_samples=100,  # Start with 100 samples, increase as needed
        )

        # ========== Direction 1: EN -> ZH (HK Traditional) ==========
        en_zh_predictions = await run_translation_batch(
            english_texts,
            translator,
            dest="zh-t-hk",
            batch_size=10,
        )

        # Filter out blocked items before evaluation to avoid skewed metrics
        enzh_filtered_preds = []
        enzh_filtered_refs = []
        enzh_blocked_count = 0
        for pred, ref in zip(en_zh_predictions, chinese_references):
            if pred == "[BLOCKED]":
                enzh_blocked_count += 1
                continue
            enzh_filtered_preds.append(pred)
            enzh_filtered_refs.append(ref)

        # Evaluate translations
        logger.info(
            f"[EN->ZH] Evaluating translations on {len(enzh_filtered_preds)} samples (skipped {enzh_blocked_count} blocked items)"
        )
        enzh_metrics = evaluate_translations(enzh_filtered_preds, enzh_filtered_refs)

        # Print results
        logger.info("[EN->ZH] Results:")
        print_evaluation_results(enzh_metrics)

        # Prepare detailed results (save ALL samples, not just examples)
        enzh_detailed_results = {
            "model_name": translator_model_name,
            "direction": "en->zh-t-hk",
            "dataset_info": {
                "split": "dev",
                "num_samples": len(english_texts),
                "evaluated_samples": len(enzh_filtered_preds),
                "blocked_samples": enzh_blocked_count,
            },
            "metrics": enzh_metrics,
            "translations": [
                {
                    "index": i,
                    "source_english": src,
                    "reference_zh_traditional": ref,
                    "prediction_zh_traditional": pred,
                    "blocked": pred == "[BLOCKED]",
                    "included_in_metrics": pred != "[BLOCKED]",
                }
                for i, (src, ref, pred) in enumerate(
                    zip(english_texts, chinese_references, en_zh_predictions)
                )
            ],
        }

        # Save results to JSON
        enzh_output_file = save_results_to_json(enzh_detailed_results)
        logger.info(
            f"[EN->ZH] Evaluation complete! Results saved to {enzh_output_file}"
        )

        # ========== Direction 2: ZH (HK Traditional) -> EN ==========
        zh_en_predictions = await run_translation_batch(
            chinese_references,
            translator,
            dest="en",
            batch_size=10,
        )

        zhen_filtered_preds = []
        zhen_filtered_refs = []
        zhen_blocked_count = 0
        for pred, ref in zip(zh_en_predictions, english_texts):
            if pred == "[BLOCKED]":
                zhen_blocked_count += 1
                continue
            zhen_filtered_preds.append(pred)
            zhen_filtered_refs.append(ref)

        logger.info(
            f"[ZH->EN] Evaluating translations on {len(zhen_filtered_preds)} samples (skipped {zhen_blocked_count} blocked items)"
        )
        zhen_metrics = evaluate_translations(zhen_filtered_preds, zhen_filtered_refs)

        logger.info("[ZH->EN] Results:")
        print_evaluation_results(zhen_metrics)

        zhen_detailed_results = {
            "model_name": translator_model_name,
            "direction": "zh-t-hk->en",
            "dataset_info": {
                "split": "dev",
                "num_samples": len(chinese_references),
                "evaluated_samples": len(zhen_filtered_preds),
                "blocked_samples": zhen_blocked_count,
            },
            "metrics": zhen_metrics,
            "translations": [
                {
                    "index": i,
                    "source_zh_traditional": src,
                    "reference_english": ref,
                    "prediction_english": pred,
                    "blocked": pred == "[BLOCKED]",
                    "included_in_metrics": pred != "[BLOCKED]",
                }
                for i, (src, ref, pred) in enumerate(
                    zip(chinese_references, english_texts, zh_en_predictions)
                )
            ],
        }

        zhen_output_file = save_results_to_json(zhen_detailed_results)
        logger.info(
            f"[ZH->EN] Evaluation complete! Results saved to {zhen_output_file}"
        )

    finally:
        # Cleanup resources
        await get_resource_manager().cleanup()


if __name__ == "__main__":
    asyncio.run(main())
