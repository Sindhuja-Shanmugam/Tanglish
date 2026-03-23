import streamlit as st
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

MODEL_PATH = "gpt2"
DEVICE = "cpu"

tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
model.to(DEVICE)
model.eval()

st.set_page_config(page_title="Tanglish Text Generator")

st.title("Tanglish Text Generator")
st.write("Trained on real Tanglish data")

prompt = st.text_input("Enter Tanglish prompt")

if st.button("Generate"):
    if prompt.strip():
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_length=60,
                do_sample=True,
                top_k=50,
                top_p=0.95
            )
        result = tokenizer.decode(output[0], skip_special_tokens=True)
        st.success(result)
    else:
        st.warning("Enter some text")
