# Fake News Detection Using Machine Learning

**CSC 322 – Machine Learning**

**Authors:** Norah Glennon and Catherine Chen  
**Stonehill College – Fall 2026**

## Project Overview

This project investigates the use of machine learning to detect fake news by comparing Linear Support Vector Machine (SVM) and Random Forest classifiers.

Our work is based on the research paper *Automatic Detection of Fake News* by Pérez-Rosas et al. (2018). We use the Celebrity and FakeNewsAMT datasets from the original study and apply TF-IDF features with unigrams and bigrams to classify articles as fake or legitimate.

Our main research question is: **How does Random Forest compare with Linear SVM when detecting fake news using the same text features?**

We also conduct additional experiments to investigate the effects of feature count, regularization, and decision tree depth on model performance.

## Datasets

We use two datasets from the original research:

- **Celebrity Dataset:** 500 articles, including 250 fake and 250 legitimate articles.
- **FakeNewsAMT Dataset:** 480 articles, including 240 fake and 240 legitimate articles.

The datasets are evaluated separately.

Dataset source: http://lit.eecs.umich.edu/downloads.html

The datasets are not included in this GitHub repository and must be downloaded separately.

## Requirements

The project was developed using Python and Google Colab.

Required Python libraries:

- pandas
- NumPy
- scikit-learn
- Matplotlib

These libraries are generally available in Google Colab.

## Data Organization

After downloading the datasets, upload them to Google Drive using the following folder structure:

```text
MyDrive/
└── fakeNewsDatasets/
    ├── celebrityDataset/
    │   ├── fake/
    │   └── legit/
    └── fakeNewsDataset/
        ├── fake/
        └── legit/
```

Each `fake` and `legit` folder should contain the corresponding news articles as `.txt` files.

The notebook uses the following Google Drive directory:

```python
folder = '/content/drive/MyDrive/fakeNewsDatasets'
```

If the datasets are stored in a different location, update this path before running the notebook.

## How to Run the Project

1. Open `CSC322Project.ipynb` in Google Colab.
2. Download the Celebrity and FakeNewsAMT datasets from the original research resources.
3. Upload the datasets to Google Drive using the folder structure shown above.
4. Run the first code cell to mount Google Drive and authorize access.
5. Verify that the dataset directory is correct.
6. Run the remaining code cells in order to reproduce the experiments and generate the evaluation results.

Some cells generate and download figures or tables used in our project presentation and report.

## Methodology

### Data Preprocessing

Before training the models, we prepare the datasets by removing missing text values, unnecessary whitespace, empty articles, and duplicate text entries.

Each article is assigned a binary label:

- `0` = Legitimate news
- `1` = Fake news

### Feature Extraction

We use Term Frequency-Inverse Document Frequency (TF-IDF) to convert article text into numerical features.

The main feature representation includes:

- Unigrams: individual words
- Bigrams: combinations of two consecutive words

### Machine Learning Models

**Linear SVM**

We use linear Support Vector Machine classifiers to identify patterns that distinguish fake news from legitimate news.

The notebook includes both `SVC(kernel='linear')` experiments and a `LinearSVC` baseline used for the main model comparison.

**Random Forest**

We use a Random Forest classifier consisting of 100 decision trees, with `random_state=42`.

Random Forest combines predictions from multiple decision trees to classify articles.

### Cross-Validation

We evaluate the models using five-fold stratified cross-validation with shuffling and `random_state=42`.

TF-IDF feature extraction is included in the model pipelines so that the vectorizer is fitted on the training portion of each fold.

## Model Evaluation

We compare model performance using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrices
- Training and validation accuracy
- Training and testing time

These metrics allow us to examine both overall classification performance and the types of errors made by each model.

## Additional Experiments

Beyond the baseline model comparison, we conduct several exploratory experiments.

**1. N-gram Comparison**

We compare TF-IDF representations using unigrams alone and unigrams combined with bigrams.

**2. Feature Count Investigation**

We investigate how limiting the number of TF-IDF features affects LinearSVC performance.

**3. SVM Regularization**

We test different regularization parameter values:

`C = [0.001, 0.01, 0.1, 1, 10]`

**4. Random Forest Maximum Depth**

We test different maximum decision tree depths:

`max_depth = [3, 5, 10, 20, None]`

The feature count and hyperparameter tuning experiments in the current notebook are performed on the Celebrity dataset.

These experiments help us investigate overfitting, model complexity, and generalization.

## Main Findings

Random Forest achieved higher baseline accuracy than LinearSVC on both datasets in our project.

On the Celebrity dataset, LinearSVC achieved 71.20% validation accuracy, compared with 74.60% for Random Forest.

On the FakeNewsAMT dataset, the baseline comparison reported 40.42% accuracy for LinearSVC and 56.88% for Random Forest.

Additional experiments on the Celebrity dataset showed that limiting TF-IDF to 1,000 features increased LinearSVC accuracy to 74.40%, while setting the Random Forest maximum tree depth to 20 produced 75.40% accuracy.

These results are based on cross-validation rather than a separate independent test set. The observed improvements therefore require further validation.

## Limitations and Future Work

Our implementation does not exactly reproduce all feature extraction methods used in the original paper.

The datasets are relatively small, and the models may learn patterns that do not generalize well to unseen articles.

Future work could include group-aware cross-validation, additional linguistic features such as readability and punctuation, larger datasets, and independent testing.

## Reference

Pérez-Rosas, V., Kleinberg, B., Lefevre, A., & Mihalcea, R. (2018). *Automatic Detection of Fake News*. Proceedings of COLING 2018.
