# 🚫 SMS Spam Detector (End-to-End NLP Project)

A Machine Learning application that detects whether an SMS message is **Spam** or **Ham (Safe)**. Built with **Scikit-Learn**, **FastAPI**, and **Streamlit**.

## 🚀 Features
- **Machine Learning Pipeline:** Uses `TF-IDF` for vectorization and `Support Vector Classifier (SVC)` for classification.
- **API Backend:** Powered by **FastAPI** for fast and efficient prediction requests.
- **Interactive UI:** A user-friendly web interface built with **Streamlit**.
- **Accurate:** Achieves ~98% accuracy on the SMS Spam Collection dataset.

Exam-Score-Prediction/
│
├── app/
│   ├── backend.py                # FastAPI Backend
│   └── frontend.py                 # Streamlit Frontend
│
├── data/
│   └── Exam_Score_Prediction.csv  # (Create this dummy file first!)
│
├── model/
│   └── exam_score_model.pkl   # Saved Model (Auto-generated)
│
├── src/
│   └── train_model.py         # Training Logic
│
├── requirements.txt           # Dependencies
└── README.md                  # Instructions

🛠️ Installation & Setup
1. Clone the Repository
Bash

git clone [https://github.com/your-username/spam-detector.git](https://github.com/your-username/spam-detector.git)
cd spam-detector
2. Install Dependencies
Make sure you have Python installed. Then run:

Bash

pip install pandas scikit-learn fastapi uvicorn streamlit joblib
3. Train the Model
Run the training script to generate the spam_classifier.pkl file:

Bash

python train_model.py
You should see a message confirming the model has been saved to the model/ folder.

4. Run the Backend (API)
Open a terminal and start the FastAPI server:

Bash

uvicorn backend:app --reload
The API will be live at http://127.0.0.1:8000

5. Run the Frontend (UI)
Open a new terminal and launch the Streamlit app:

Bash

streamlit run frontend.py
The app will open in your browser at http://localhost:8501

📊 Model Performance
Algorithm: Support Vector Machine (Linear Kernel) with class_weight='balanced'

Preprocessing: TF-IDF Vectorizer (Top 5000 features, English Stop Words removed)

Accuracy: ~98.39%