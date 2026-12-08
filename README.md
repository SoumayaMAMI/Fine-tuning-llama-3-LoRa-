# Fine-tuning-llama-3-LoRa-

Fine-tune `unsloth/Llama-3.2-3B-Instruct` with LoRA on cleaned RecipeNLG recipes, then compare the instruction-tuned base model with its newly trained adapter.

The pipeline prepares complete recipe targets, filters rows without a title, ingredients, or directions, creates reproducible 80/10/10 train/validation/test splits, and evaluates the adapter on the held-out test split. The previous `unsloth/Llama-3.2-3B` adapter is a separate legacy experiment and is not compatible with the Instruct checkpoint.

Run the notebooks in this order:

1. Run `Data_preparation.ipynb`, then commit and push the generated CSV splits in `dataset_splits/` before loading the data in Colab.
2. Run `Model_loading.ipynb` to load those saved splits and the Instruct checkpoint.
3. Run `lora_implementation.ipynb` to attach a fresh adapter; this notebook does not perform training.
4. Run `LoRA_training.ipynb` once on a GPU. It uses a GitHub token to store checkpoints and publish the new adapter.
5. Run `Recipe_LoRA_Evaluation.ipynb` after the new splits and adapter have been published.

The new training requires a fresh GPU run. Existing notebook outputs are cleared where they referred to the old model, datasets, or generations; no training was performed as part of these code changes.
