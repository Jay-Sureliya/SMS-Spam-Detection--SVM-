import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = pd.read_csv("spam_sms.csv", encoding="latin-1")

X = data[["v2"]]
y = data["v1"]


le = LabelEncoder()
data["v1"] = le.fit_transform(data["v1"])


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


tfidf = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train["v2"])
X_test_tfidf = tfidf.transform(X_test["v2"])


model = SVC(kernel="linear")
model.fit(X_train_tfidf, y_train)


pred = model.predict(X_test_tfidf)

print("Accuracy:", round(accuracy_score(y_test, pred) * 100, 2), "%")
print("\nClassification Report:\n", classification_report(y_test, pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, pred))