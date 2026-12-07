# Dataset acquisition and preparation

Primary source: FETAL_PLANES_DB, Zenodo record 3904280 (Burgos-Artizzu et al., 2020), DOI: 10.5281/zenodo.3904280. The record describes 12,400 routinely acquired maternal-fetal ultrasound still images in six plane classes and includes patient, operator, machine and original Train/Test metadata.

Download and verify the original archive:

```bash
python scripts/download_data.py
```

Convert the flat Images directory and semicolon-delimited metadata CSV into the ImageFolder layout expected by this project:

```bash
python scripts/prepare_dataset.py --data-root data/FETAL_PLANES_ZENODO --output-dir data/splits
python -m deepecho.data --data-dir data/splits
```

The script preserves the original patient-disjoint test patients and holds out complete patients from the original training patients for validation. Never split individual frames/images randomly across train and test. Check the generated counts and class mapping before training.

**Important scope note:** this public dataset is a still-image anatomical-plane classification dataset. It is not a live ultrasound video dataset and may not be the private dataset supplied or expected by DeepEcho. Confirm with the recruiter that public FETAL_PLANES_DB is acceptable for the take-home assessment before presenting results as completion of their exact task. Do not claim clinical readiness.

**Citation:** Burgos-Artizzu, X. P. et al. “Evaluation of deep convolutional neural networks for automatic classification of common maternal fetal ultrasound planes.” Scientific Reports 10, 10200 (2020). DOI: 10.1038/s41598-020-67076-5. Attribute the dataset to its original authors and comply with the source record's license/terms.
