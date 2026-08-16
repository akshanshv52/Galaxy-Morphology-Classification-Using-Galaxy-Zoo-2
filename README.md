# Galaxy Morphology Classification Using Galaxy Zoo 2

## Overview

This project classifies galaxy images into two morphological classes:

- **Smooth**
- **Spiral**

using a **Scikit-learn Random Forest** classifier trained on preprocessed image pixel data from the Galaxy Zoo 2 (GZ2) catalogue.

## Workflow

Galaxy Zoo 2 catalogue → high-confidence labels → balanced sample → image mapping →
10,000 images → image preprocessing → 64×64 grayscale features → train/test split →
Random Forest → evaluation → prediction of a test image.

## Before Running

The notebook reads all data using **relative paths**, so the required files must sit
in a `data/` folder next to the notebook:

```
project/
├── galaxy_morphology_classification_COMPLETE_refined.ipynb
├── README.md
└── data/
    ├── gz2_hart16.csv.gz
    ├── gz2_filename_mapping.csv
    └── images/
        ├── <asset_id>.jpg
        └── ...
```

Required files:

- `data/gz2_hart16.csv.gz` — the main GZ2 catalogue
- `data/gz2_filename_mapping.csv` — mapping between SDSS object IDs and image asset IDs
- `data/images/` — the downloaded JPG image collection, named `<asset_id>.jpg`

Required Python packages:

```
pandas
numpy
scikit-image
scikit-learn
matplotlib
seaborn
```

Install with:

```
pip install pandas numpy scikit-image scikit-learn matplotlib seaborn
```

## Notebook Steps

Each numbered item corresponds to one code cell, in order, in the notebook.

1. **Load the Galaxy Zoo 2 catalogue** — Reads the main GZ2 catalogue into a Pandas DataFrame and checks its size and first rows.
2. **Inspect all columns** — Displays the available catalogue columns so the morphology fields can be identified.
3. **Inspect DataFrame structure** — `info()` shows rows, columns, data types and memory usage.
4. **Check missing values** — Counts missing values in every catalogue column.
5. **Count catalogue objects** — Checks the total number of catalogue rows.
6. **Inspect morphology probabilities** — Displays the key Galaxy Zoo morphology columns used for selecting smooth and spiral galaxies.
7. **Inspect Galaxy Zoo class distribution** — Counts the original `gz2_class` categories.
8. **Select high-confidence smooth and spiral galaxies** — Keeps objects with debiased smooth or spiral fractions ≥ 0.8.
9. **Balance the two classes** — Uses the smaller class size and randomly samples both classes to that same size. `random_state=42` makes the selection reproducible.
10. **Combine the classes** — `pd.concat()` stacks smooth and spiral rows into one DataFrame.
11. **Add the target label and verify balance** — Creates the `morphology` target column and confirms the two classes have equal counts.
12. **Recheck class counts** — A simple validation that the balanced selection contains the expected numbers.
13. **Load the image mapping** — Reads the mapping between SDSS object IDs and image asset IDs.
14. **Inspect selected galaxy IDs and labels** — Checks that the ID and morphology columns look correct.
15. **Inspect the image mapping** — Checks the mapping records before joining.
16. **Rename the mapping ID** — Renames `objid` to `dr7objid` so it matches the catalogue identifier.
17. **Verify the renamed columns** — Confirms the mapping now contains the common merge key.
18. **Match galaxies to image records** — An inner merge keeps only objects whose `dr7objid` appears in both tables.
19. **Validate the matching result** — Checks how many labelled galaxies exist before and after image matching.
20. **Separate matched smooth and spiral galaxies** — Creates two DataFrames from the matched catalogue.
21. **Select 5,000 galaxies from each class** — Creates the final 10,000-object balanced image sample.
22. **Combine the image sample** — Combines 5,000 smooth and 5,000 spiral objects.
23. **Shuffle the 10,000-object sample** — Randomizes row order while keeping the selection reproducible.
24. **Verify the final sample** — Checks the final shape and class balance.
25. **Inspect the sample** — Displays the selected records and confirms that morphology, sample and asset information are present.
26. **Create image filenames** — Builds filenames such as `215011.jpg` from `asset_id`.
27. **Extract image features** — Loads each JPG, converts it to grayscale, resizes it to 64×64, then flattens it into 4,096 numerical features. Missing files are returned as `None` and filtered out.
28. **Check for NaN image pixels** — Removes rows containing invalid numerical pixel values and creates the clean feature matrix and labels.
29. **Train and evaluate Random Forest** — Splits the clean data 80/20, trains a 100-tree Random Forest, predicts the test set, calculates accuracy/precision/recall/F1, and displays a confusion matrix.
30. **Predict one random test image** — Selects a random test image, reshapes its 4,096 features back to 64×64, predicts its morphology, and displays the true and predicted labels.

## Results (Original Run)

The original completed run produced:

- **10,000** balanced image records before image-quality filtering
- **9,998** usable image feature vectors after missing-image filtering
- **4,096** features per image (64 × 64)
- **7,998** training examples
- **2,000** test examples
- Random Forest accuracy: **0.7600**
- Spiral precision: **0.7673**
- Spiral recall: **0.7442**
- Spiral F1: **0.7556**

Confusion matrix:

```
[[778 225]
 [255 742]]
```

These numbers are the results recorded in the original notebook run; rerunning the
notebook may produce different results if the data, image files, library versions,
or random sampling are changed.

The model is learning the Galaxy Zoo labels from processed images. This project
should be described as **machine-learning reproduction/classification of Galaxy
Zoo morphology labels**, not as an independent astronomical confirmation.
