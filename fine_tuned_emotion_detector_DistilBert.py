from datasets import load_dataset
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import numpy as np
import torch

# Load dataset
dataset = load_dataset("go_emotions")

train_dataset =dataset["train"].shuffle(seed=42).select(range(8000))
test_dataset = dataset["test"].shuffle(seed=42).select(range(1000))

# Tokenizer
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

def tokenize(batch):
    return tokenizer(batch["text"], padding=True, truncation=True, max_length=256)

train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset = test_dataset.map(tokenize, batched=True)

# Extract only the first label for single-label classification
train_dataset = train_dataset.map(lambda example: {"labels": example["labels"][0]}, remove_columns=["labels"])
test_dataset = test_dataset.map(lambda example: {"labels": example["labels"][0]}, remove_columns=["labels"])


train_dataset.set_format("torch", columns=["input_ids","attention_mask","labels"])
test_dataset.set_format("torch", columns=["input_ids","attention_mask","labels"])

# Labels
id2label = {i: l for i, l in enumerate(dataset["train"].features["labels"].feature.names)}
label2id = {v: k for k, v in id2label.items()}

# Model
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=28, id2label=id2label, label2id=label2id
)

# Metrics
def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="weighted")
    precision = precision_score(labels, preds, average="weighted")
    recall = recall_score(labels, preds, average="weighted")
    return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall}

# Trainer
training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",   # fixed
    save_strategy="epoch",
    fp16=True,
    learning_rate=3e-5,
    lr_scheduler_type="linear",
    warmup_steps=100,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=2,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=10,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# Train & Evaluate
trainer.train()
metrics = trainer.evaluate()
print(metrics)

trainer.save_model("./fine_tuned_goemotions")

# Prediction function
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

def predict_class_with_confidence(text):
    enc = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=256).to(device)
    with torch.no_grad():
        outputs = model(**enc)
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
    pred = np.argmax(probs)
    return id2label[pred], float(probs[pred])

# Interactive loop
while True:
    user_input = input("Enter what ur feeling rn (or 'quit' to stop): ")
    if user_input.lower() == "quit":
        break
    category, confidence = predict_class_with_confidence(user_input)
    print(f"Predicted class: {category}, Confidence: {confidence:.2f}")