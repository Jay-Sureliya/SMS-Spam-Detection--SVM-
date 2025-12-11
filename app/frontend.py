import streamlit as st
import requests

# Page Config
st.set_page_config(page_title="Spam Detector", page_icon="🚫")

st.title("🚫 SMS Spam Detector")
st.markdown("Enter an SMS message below to check if it's **Spam** or **Safe (Ham)**.")

# Input Area
sms_text = st.text_area("Message Text", height=150, placeholder="Type your message here...")

# Button
if st.button("Check Message"):
    if sms_text:
        try:
            # Send data to Backend
            response = requests.post(
                "http://127.0.0.1:8000/predict", 
                json={"text": sms_text}
            )
            
            if response.status_code == 200:
                data = response.json()
                result = data["result"]
                
                # Display Result
                if data["is_spam"]:
                    st.error(f"🚨 SPAM DETECTED! \n\nAnalysis: This message looks suspicious.")
                else:
                    st.success(f"✅ SAFE MESSAGE (HAM) \n\nAnalysis: This message looks clean.")
            else:
                st.error("Error: Could not connect to backend.")
                
        except requests.exceptions.ConnectionError:
            st.error("🚨 Connection Error! Make sure 'backend.py' is running.")
    else:
        st.warning("Please enter some text first.")