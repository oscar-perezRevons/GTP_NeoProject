from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.utils.data import DataLoader, Dataset
import torch

prompts = [
    "Usuario: ¿Qué festivales culturales se celebran en La Paz?\nBot:",
    "Usuario: ¿Dónde puedo encontrar hospedaje barato cerca del Mercado de las Brujas?\nBot:",
    "Usuario: ¿Qué rutas de trekking hay en la Cordillera Real?\nBot:",
    "Usuario: ¿Cómo llegar al Valle de la Luna desde el centro?\nBot:",
    "Usuario: ¿Recomiendas visitar museos en El Alto?\nBot:",
]

class PromptDataset(Dataset):
    def __init__(self, prompts, tokenizer, max_length=128):
        self.prompts = prompts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        prompt = self.prompts[idx]
        inputs = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        item = {k: v.squeeze(0) for k, v in inputs.items()}
        return item

model_name = "./gptneo-llm"
tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side='left')
model = AutoModelForCausalLM.from_pretrained(model_name)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

prompt_dataset = PromptDataset(prompts, tokenizer, max_length=128)
prompt_dataloader = DataLoader(prompt_dataset, batch_size=2, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

with torch.no_grad():
    for batch_idx, batch in enumerate(prompt_dataloader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=64,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            top_p=0.95,
            temperature=0.8,
            num_return_sequences=1
        )
        for i, output in enumerate(outputs):
            prompt_idx = batch_idx * prompt_dataloader.batch_size + i
            response_full = tokenizer.decode(output, skip_special_tokens=True)
            # Extrae solo lo generado después de 'Bot:'
            if "Bot:" in response_full:
                response = response_full.split("Bot:")[1].strip()
            else:
                response = response_full
            print(f"Prompt: {prompts[prompt_idx]}")
            print(f"Respuesta del bot: {response}\n")