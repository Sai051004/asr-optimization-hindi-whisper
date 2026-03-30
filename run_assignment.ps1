# Run the entire pipeline across the full dataset
# This will perform download, train/val split creation, fine-tuning, evaluation, and error analysis.
# The final report will be written to `reports/final_report.md`

# Make sure to use the virtual environment's Python to avoid ModuleNotFoundErrors
& ".\.venv\Scripts\python.exe" main.py run_all

# If you only want to quickly verify it again on your own:
# python main.py run_all --limit 100 --max_samples 50 --num_train_epochs 0.2
