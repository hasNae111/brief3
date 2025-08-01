# Spam/Ham Email Classifier

This project is an end-to-end implementation of a text classification pipeline to detect spam emails. The solution includes preprocessing, feature extraction, model training, evaluation, and deployment using Streamlit.

## Table of Contents
- [Project Description](#project-description)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Preprocessing](#preprocessing)
- [Model Training and Evaluation](#model-training-and-evaluation)
- [Streamlit Web App](#streamlit-web-app)
- [How to Run](#how-to-run)
- [Results](#results)
- [License](#license)

## Project Description
This project classifies emails as **spam** or **ham** (non-spam) using natural language processing techniques and supervised machine learning models such as:
- Decision Tree Classifier
- Naive Bayes Classifier
- Support Vector Machine (SVM)

## Project Structure
```
.
├── data/
│   └── spam.csv
├── models/
│   └── best_model.pkl
├── notebooks/
│   └── EDA_and_Training.ipynb
├── app.py
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10+
- scikit-learn 1.4.2
- pandas 2.2.2
- numpy 1.26.4
- matplotlib 3.8.4
- seaborn 0.13.2
- nltk 3.8.1
- wordcloud 1.9.3
- streamlit 1.35.0
- joblib 1.4.2

## Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/yourusername/spam-ham-classifier.git
cd spam-ham-classifier
pip install -r requirements.txt
```

## Preprocessing

1. Lowercasing text
2. Removing punctuation and special characters
3. Tokenization
4. Stopwords removal
5. Stemming

```python
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    tokens = [stemmer.stem(word) for word in tokens]
    return tokens
```

## Feature Extraction

TF-IDF vectorizer is used to transform the cleaned tokens into numerical features.

## Model Training and Evaluation

Models Trained:
- DecisionTreeClassifier
- MultinomialNB
- SVC

Evaluation Metrics:
- Confusion Matrix
- Accuracy
- Precision
- Recall
- F1-score

Validation:
- Cross-validation with 5 folds (option to reduce to 3 for faster training)

Hyperparameter Tuning:
- GridSearchCV used for SVM and Decision Tree classifiers

## Streamlit Web App

An interactive web interface to test the model in real time.

Features:
- Input field for email text
- "Analyze" button to classify as spam or ham
- Visualization of EDA (WordClouds for spam and ham)

Run the app:

```bash
streamlit run app.py
```

## Results

Best performing model: **SVC with optimized hyperparameters**

You can change model or threshold in `app.py` if desired.

## License

MIT License