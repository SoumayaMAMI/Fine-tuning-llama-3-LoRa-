# Fine-tuning-llama-3-LoRa-

Fine-tune `unsloth/Llama-3.2-3B-Instruct` with LoRA on cleaned RecipeNLG recipes, then compare the instruction-tuned base model with its newly trained adapter.

The pipeline prepares complete recipe targets, filters rows without a title, ingredients, or directions, creates reproducible 80/10/10 train/validation/test splits, and evaluates the adapter on the held-out test split. The previous `unsloth/Llama-3.2-3B` adapter is a separate legacy experiment and is not compatible with the Instruct checkpoint.

Run `Data_preparation.ipynb` when you need to create or update the splits, then commit and push the generated CSVs in `dataset_splits/`.

For training, run `LoRA_training.ipynb` by itself in a GPU runtime. It loads the Instruct model and published splits in that same runtime, attaches a fresh adapter, and uses a GitHub token to store checkpoints and publish the adapter. You do not need to run `Model_loading.ipynb` or `lora_implementation.ipynb` first; those notebooks are optional baseline/setup demonstrations with their own runtime state.

Start training in a fresh GPU runtime. The training notebook places the model on the GPU explicitly and stops before training if any model weights were offloaded to disk.

After the adapter and splits are published, run `Recipe_LoRA_Evaluation.ipynb` to compare the base model and adapter without retraining.

The new training requires a fresh GPU run. Existing notebook outputs are cleared where they referred to the old model, datasets, or generations; no training was performed as part of these code changes.
