from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import uvicorn

# 1. Load the trained model
try:
    model = joblib.load("model/spam_classifier.pkl")
except:
    print("Model not found! Run train.py first.")
    exit()

# 2. Define Input Format
class Message(BaseModel):
    text: str

# 3. Initialize App
app = FastAPI()

# 4. Define Endpoint
@app.post("/predict")
def predict_spam(message: Message):
    # The pipeline expects a list of text, not a single string
    prediction = model.predict([message.text])[0]
    
    # Logic to return useful info
    is_spam = True if prediction == 'spam' else False
    
    return {
        "result": prediction,
        "is_spam": is_spam,
        "message_received": message.text
    }

# 5. Run Server (If run directly)
if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8000)