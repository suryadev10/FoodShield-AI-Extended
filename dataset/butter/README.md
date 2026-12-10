# Butter Adulteration Dataset (Independent Sixth Category)

Place genuine, labelled butter images here before running the training pipeline:

```text
dataset/butter/
├── pure/                 # Genuine unadulterated butter samples
└── adulterated/          # Adulterated butter samples (or named adulterant subfolders,
                          # e.g., vanaspati/, margarine/, starch/, artificial_colour/)
```

Supported image extensions: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`

## Training & Evaluation

Once genuine labelled images are placed under `dataset/butter/`, train and evaluate the independent Butter model with:

```bash
python -m ml.train_butter_model
```

This writes the trained Butter model bundle to `ml/models/butter_adulteration_model.joblib` without touching any of the five existing protected models (`milk`, `turmeric`, `black_pepper`, `red_chilli`, `cinnamon`).
