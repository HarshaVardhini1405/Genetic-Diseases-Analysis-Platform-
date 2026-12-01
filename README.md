# Dataset folder

Place an authorized CSV dataset here locally. Do not commit identifiable genetic data or patient records. The root `.gitignore` excludes data files by default.

Training command:

```bash
python train_model.py --data data/your_dataset.csv --target YOUR_TARGET_COLUMN
```
