# Fine-tuning-llama-3-LoRa-

Fine-tune `unsloth/Llama-3.2-3B-Instruct` with LoRA on cleaned RecipeNLG recipes, then compare the instruction-tuned base model with its newly trained adapter.

The pipeline prepares complete recipe targets, filters rows without a title, ingredients, or directions, creates reproducible 80/10/10 train/validation/test splits, and evaluates the adapter on the held-out test split. The previous `unsloth/Llama-3.2-3B` adapter is a separate legacy experiment and is not compatible with the Instruct checkpoint.

Run `Data_preparation.ipynb` when you need to create or update the splits, then commit and push the generated CSVs in `dataset_splits/`.

For training, run `LoRA_training.ipynb` by itself in a GPU runtime. It loads the Instruct model and published splits in that same runtime, attaches a fresh adapter, and uses a GitHub token to store checkpoints and publish the adapter. You do not need to run `Model_loading.ipynb` or `lora_implementation.ipynb` first; those notebooks are optional baseline/setup demonstrations with their own runtime state.

Start training in a fresh GPU runtime. The training notebook places the model on the GPU explicitly and stops before training if any model weights were offloaded to disk.

After the adapter and splits are published, run `Recipe_LoRA_Evaluation.ipynb` to compare the base model and adapter without retraining.

For the QLoRA comparison, run `QLoRA_Evaluation_Loss _Curves.ipynb` after the QLoRA adapter and training logs are available in the Colab runtime. It reuses the saved LoRA answers for the same 50 questions as `50qst_Evaluation.ipynb`, generates only the QLoRA answers, and compares LoRA with QLoRA using ROUGE-1/2/L and sentence BLEU. It also compares their training/validation loss curves. The final cell downloads the per-question comparison CSV, summary CSV, loss logs, run summary, and plot individually; no GitHub token or ZIP extraction is needed.

The earlier 20-question BERTScore CSV remains in the results folder as a historical artifact; this evaluation notebook does not load or use it.

For an additional experiment that teaches the adapter to generate a complete recipe from its title alone, run `LoRA_training_title_only.ipynb` in a fresh GPU runtime. It mixes title-only and title-plus-ingredients prompts within the existing train and validation splits, leaves the held-out test split unchanged, and publishes to a separate v2 checkpoint and adapter path. The original training notebook and v1 adapter remain untouched.

After publishing v2, run `Recipe_LoRA_Evaluation_v1_v2.ipynb` to compare the base model and both adapters across both prompt styles. The Gradio demo lets you choose v1 (title plus ingredients) or v2 (title only); v2 becomes available after its adapter is published and pulled into the app checkout.

The new training requires a fresh GPU run. Existing notebook outputs are cleared where they referred to the old model, datasets, or generations; no training was performed as part of these code changes.
