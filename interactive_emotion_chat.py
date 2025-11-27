import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, DistilBertTokenizerFast, DistilBertForSequenceClassification
import numpy as np

# -----------------------------
# Load fine-tuned DistilBERT (emotion detector)
# -----------------------------
distilbert_model_path = "./fine_tuned_goemotions"  # Your fine-tuned model path
distilbert_model = DistilBertForSequenceClassification.from_pretrained(distilbert_model_path)
distilbert_tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

id2label = distilbert_model.config.id2label  # label mapping

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
distilbert_model.to(device)

# -----------------------------
# Load fine-tuned GPT-2 (dialogue generator)
# -----------------------------
gpt_model_path = "./fine_tuned_gpt2"
gpt_tokenizer = AutoTokenizer.from_pretrained(gpt_model_path)
gpt_tokenizer.pad_token = gpt_tokenizer.eos_token
gpt_model = AutoModelForCausalLM.from_pretrained(gpt_model_path).to(device)

# -----------------------------
# Conversation history
# -----------------------------
conversation_history = []

def chat_emotion(user_input, emotion):
    global conversation_history

    # Add user input with emotion tag
    conversation_history.append(f"Emotion: {emotion}\nUser: {user_input}")

    # Limit memory to last 10 turns (to avoid hitting GPT-2 context size)
    if len(conversation_history) > 10:
        conversation_history = conversation_history[-10:]

    # Build conversation prompt
    prompt = "\n".join(conversation_history) + "\nAI:"

    inputs = gpt_tokenizer(prompt, return_tensors="pt").to(device)
    outputs = gpt_model.generate(
        **inputs,
        max_new_tokens=80,  # generate continuation only
        pad_token_id=gpt_tokenizer.eos_token_id,
        do_sample=True,
        top_p=0.9,
        temperature=0.8
    )

    reply_text = gpt_tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract latest AI response
    if "AI:" in reply_text:
        reply = reply_text.split("AI:")[-1].strip()
    else:
        reply = reply_text.strip()

    # Save AI reply into history
    conversation_history.append(f"AI: {reply}")

    return reply

# -----------------------------
# Integration loop
# -----------------------------
while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        break

    # Step 1: Predict emotion with DistilBERT
    enc = distilbert_tokenizer(user_input, return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        logits = distilbert_model(**enc).logits
    pred_idx = torch.argmax(logits, dim=1).item()
    emotion = id2label.get(pred_idx, "neutral")

    # Step 2: Generate GPT-2 response with memory + emotion
    reply = chat_emotion(user_input, emotion)

    # Display
    print(f"[Detected Emotion: {emotion}] AI: {reply}\n")
