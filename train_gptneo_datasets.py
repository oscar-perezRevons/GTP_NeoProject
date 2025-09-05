from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from datasets import load_dataset

# Carga el dataset JSONL
dataset = load_dataset("json", data_files="datos_turismo.jsonl")

# Une prompt y completion en un solo campo de texto
def combine_fields(example):
    return {"text": example["prompt"] + " " + example["completion"]}

dataset = dataset.map(combine_fields)

# Tokeniza el campo "text"
model_name = "EleutherAI/gpt-neo-125M"
tokenizer = AutoTokenizer.from_pretrained(model_name)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def tokenize_function(example):
    return tokenizer(
        example["text"],
        truncation=True,
        max_length=128,
        padding="max_length"
    )

tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=dataset["train"].column_names)

# Prepara el data collator
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

# Configura los argumentos de entrenamiento
training_args = TrainingArguments(
    output_dir="./gptneo-llm",
    overwrite_output_dir=True,
    num_train_epochs=25,
    per_device_train_batch_size=4,
    save_steps=50,
    save_total_limit=2,
    prediction_loss_only=True,
    fp16=False,
    logging_steps=10,
)

# Carga el modelo base
model = AutoModelForCausalLM.from_pretrained(model_name)

# Trainer moderno con HuggingFace Datasets
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    data_collator=data_collator,
)

# Entrenamiento
trainer.train()

# Guarda el modelo fine-tuned
model.save_pretrained("./gptneo-llm")
tokenizer.save_pretrained("./gptneo-llm")