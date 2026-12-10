# Fine-tuning-llama-3-LoRa-

Fine-tune `unsloth/Llama-3.2-3B-Instruct` with LoRA on cleaned RecipeNLG recipes, then compare the instruction-tuned base model with its newly trained adapter.

The pipeline prepares complete recipe targets, filters rows without a title, ingredients, or directions, creates reproducible 80/10/10 train/validation/test splits, and evaluates the adapter on the held-out test split. The previous `unsloth/Llama-3.2-3B` adapter is a separate legacy experiment and is not compatible with the Instruct checkpoint.

Run `Data_preparation.ipynb` when you need to create or update the splits, then commit and push the generated CSVs in `dataset_splits/`.

For LoRA training, run `LoRA_training.ipynb` by itself in a GPU runtime. It loads the Instruct model and published splits, attaches a fresh adapter, and uses a GitHub token to store checkpoints and publish the adapter. You do not need to run `Model_loading.ipynb` or `lora_implementation.ipynb` first; those notebooks are optional baseline/setup demonstrations with their own runtime state.

For QLoRA training, run `QLoRA_training.ipynb` in a GPU runtime. It uses 4-bit base weights, the same splits and training settings as LoRA, and saves its adapter and metrics locally without requiring a GitHub token. The checkpoints are local to the runtime.

After QLoRA training, run `QLoRA_Evaluation.ipynb` in the same runtime to compare QLoRA answers with the saved LoRA answers and BERTScore results on the same held-out prompts. This separate notebook leaves `Recipe_LoRA_Evaluation.ipynb` unchanged and does not rerun LoRA inference. It plots and saves the training/validation loss curve, and its final cell downloads the log, run summary, comparison CSV, and plot separately; no GitHub token or ZIP is required. Choose `evaluation_results/qlora/` as the download location if prompted, or move the downloaded files there afterward.

The training notebooks require a GPU runtime. No model training was performed as part of these code changes.
