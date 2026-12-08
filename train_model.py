import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
data = pd.read_csv("complaints.csv")
x = data["complaint"]
y = data["category"]
print(x)
print(y)
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
print(len(x_train))
print(len(x_test))
vectorizer = TfidfVectorizer()
x_train_tfidf = vectorizer.fit_transform(x_train)
x_test_tfidf = vectorizer.transform(x_test)
print(x_train_tfidf.shape)
print(x_test_tfidf.shape)
model = LogisticRegression()
model.fit(x_train_tfidf,y_train)
predictions = model.predict(x_test_tfidf)
print("Predictions:")
print(predictions)
print("Actuals:")
print(y_test.values)
results = pd.DataFrame({
    "Complaint": x_test,
    "Actual": y_test,
    "Predicted": predictions
})

print(results[results["Actual"] != results["Predicted"]])
accuracy = accuracy_score(y_test,predictions)
print("Accuracy:", accuracy)
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model and vectorizer saved successfully!")
# .\.venv\Scripts\python.exe -m streamlit run app.py