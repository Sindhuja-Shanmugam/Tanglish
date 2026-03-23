# import torch 
# from transformers import GPT2Tokenizer, GPT2LMHeadModel

# MODEL_PATH = "gpt2"
# DEVICE = "cpu"

# tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
# model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
# model.to(DEVICE)
# model.eval()

# def generate_text(prompt, max_length=50):
#     inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

#     with torch.no_grad():
#         output = model.generate(
#             **inputs,
#             max_length=max_length,
#             do_sample=True,
#             top_k=50,
#             top_p=0.95
#         )

#     return tokenizer.decode(output[0], skip_special_tokens=True)

# if __name__ == "__main__":
#     while True:
#         prompt = input("Enter Tanglish prompt: ")
#         print(generate_text(prompt))


# from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
# from indic_transliteration import sanscript
# from indic_transliteration.sanscript import transliterate
# import torch

# # -----------------------
# # Load English → Tamil Model
# # -----------------------
# model_name = "ai4bharat/indictrans2-en-indic-1B"

# tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
# model = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True)

# def english_to_tamil(text):
#     inputs = tokenizer(text, return_tensors="pt")
#     outputs = model.generate(**inputs, max_length=100)
#     return tokenizer.decode(outputs[0], skip_special_tokens=True)

# def tamil_to_tanglish(text):
#     return transliterate(text, sanscript.TAMIL, sanscript.ITRANS)

# # -----------------------
# # User Input Loop
# # -----------------------
# while True:
#     english_text = input("\nEnter English sentence (or type 'exit'): ")

#     if english_text.lower() == "exit":
#         print("Exiting...")
#         break

#     tamil_output = english_to_tamil(english_text)
#     tanglish_output = tamil_to_tanglish(tamil_output)

#     print("Tamil:", tamil_output)
#     print("Tanglish:", tanglish_output)





from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

# Load NLLB model
model_name = "facebook/nllb-200-distilled-600M"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# Set source language as English
tokenizer.src_lang = "eng_Latn"

while True:
    text = input("Enter English sentence (or exit): ")
    if text.lower() == "exit":
        break

    inputs = tokenizer(text, return_tensors="pt")

    translated_tokens = model.generate(
        **inputs,
        forced_bos_token_id=tokenizer.convert_tokens_to_ids("tam_Taml"),
        max_length=100
    )

    tamil_output = tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]

    # Convert Tamil script → Tanglish (Romanized Tamil)
    tanglish_output = transliterate(
        tamil_output,
        sanscript.TAMIL,
        sanscript.ITRANS
    )

    print("\nTanglish:", tanglish_output)
    print()