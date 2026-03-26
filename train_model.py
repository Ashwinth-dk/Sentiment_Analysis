import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

CSV_PATH = 'review.csv'  # file present in Files/ as per user data

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"Training data not found: {CSV_PATH}. Put your dataset in the project root or set CSV_PATH in this script.")

# load data and prepare label (review text + sentiment)
df = pd.read_csv(CSV_PATH)
if 'reviewText' not in df.columns:
    raise ValueError('Expected data column "reviewText"')

if 'overall' in df.columns:
    df['sentiment'] = df['overall'].apply(lambda r: 'positive' if float(r) >= 4.0 else 'negative')
else:
    raise ValueError('Expected data column "overall" for sentiment creation')

X = df['reviewText'].astype(str)
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1,2), stop_words='english', max_df=0.9, min_df=2)),
    ('clf', LogisticRegression(solver='liblinear', class_weight='balanced', max_iter=1000))
])

print('Training model...')
pipeline.fit(X_train, y_train)

print('Evaluating model...')
y_pred = pipeline.predict(X_test)
print('Accuracy:', accuracy_score(y_test, y_pred))
print('Classification report:\n', classification_report(y_test, y_pred))
print('Confusion matrix:\n', confusion_matrix(y_test, y_pred))

os.makedirs('model', exist_ok=True)
joblib.dump(pipeline, 'model/logistic_model.pkl')
print('Model saved to model/logistic_model.pkl')
