from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
import torch


dataset = load_dataset("daily_dialog")
small_train =dataset["train"].select(range(1000))

output_file = "dialogues.txt"
with open(output_file, "w", encoding="utf-8") as f:
    for conv in small_train:
        dialogs = conv["dialog"]
        # Iterate over pairs of utterances for User-AI style dialogues
        for i in range(len(dialogs) - 1):
            user_text = dialogs[i].strip()
            ai_text = dialogs[i + 1].strip()
            # Write with desired formatting
            f.write(f"User: {user_text}\nAI: {ai_text}\n\n")

# 3️⃣ Reload as plain text dataset
text_dataset = load_dataset("text", data_files={"train": output_file})

# 4️⃣ Tokenizer
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
tokenizer.pad_token = tokenizer.eos_token

def tokenize_function(batch):
    tokenized = tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized


tokenized_dataset = text_dataset["train"].map(tokenize_function, batched=True, remove_columns=["text"])

# 5️⃣ GPT-2 model
model = AutoModelForCausalLM.from_pretrained("distilgpt2")

# 6️⃣ Training arguments
training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="no",   # no validation loop for now
    save_strategy="epoch",
    fp16=True,
    learning_rate=3e-5,
    lr_scheduler_type="linear",
    warmup_steps=100,
    per_device_train_batch_size=6,
    num_train_epochs=3,
    logging_dir="./logs",
    report_to="none"
)

# 7️⃣ Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset
)

# 8️⃣ Train & Save
trainer.train()
trainer.save_model("./fine_tuned_gpt2")
tokenizer.save_pretrained('./fine_tuned_gpt2')


# 9️⃣ Simple inference function
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

def chat(user_input):
    prompt = f"User: {user_input}\nAI:"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs,
        max_length=100,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=True,
        top_p=0.9,
        temperature=0.8
    )
    reply = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return reply.split("AI:")[-1].strip()