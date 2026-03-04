import streamlit as st
import pickle
import re
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = load_model("model/toxicity_model.h5")

with open("model/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z]", " ", text)
    return text

st.title("🛡️ Comment Toxicity Detection")
st.write("Deep Learning Based Model")

user_input = st.text_area("Enter a comment")

if st.button("Predict"):
    cleaned = clean_text(user_input)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=100)

    prediction = model.predict(padded)[0][0]

    if prediction > 0.5:
        st.error(f"Toxic Comment ⚠️ (Score: {prediction:.2f})")
    else:
        st.success(f"Non-Toxic Comment ✅ (Score: {prediction:.2f})")