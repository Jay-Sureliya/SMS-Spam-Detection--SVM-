import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline

# 1. Load Data
try:
    data = pd.read_csv("data/spam_sms.csv", encoding="latin-1")
except FileNotFoundError:
    print("Error: 'spam_sms.csv' not found. Please make sure the file exists.")
    exit()

X = data["v2"]
y = data["v1"]

# 2. Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Build Pipeline
classifier = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, stop_words='english')),
    ('svm', SVC(kernel="linear", class_weight='balanced'))
])

# 4. Train
print("Training model...")
classifier.fit(X_train, y_train)
print("Model trained!")

# 5. Save the Pipeline
joblib.dump(classifier, "model/spam_classifier.pkl")
print("File saved as 'spam_classifier.pkl'")