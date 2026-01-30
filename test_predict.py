import torch
from src.data.tokenizer import SimpleTokenizer
from src.models.classifier import SimpleClassifier
import yaml
import os

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

config = load_config('configs/config.yaml')

# Load Tokenizer
tokenizer = SimpleTokenizer()
if os.path.exists('vocab.json'):
    tokenizer.load('vocab.json')
else:
    print("Error: vocab.json not found")
    exit(1)

# Load Model
model = SimpleClassifier(
    vocab_size=config['data']['vocab_size'],
    embedding_dim=config['model']['embedding_dim'],
    hidden_dim=config['model']['hidden_dim'],
    num_classes=config['model']['num_classes']
)

checkpoint_path = os.path.join(config['training']['save_dir'], 'final_model.pt')
if os.path.exists(checkpoint_path):
    model.load_state_dict(torch.load(checkpoint_path))
    model.eval()
else:
    print("Error: Model checkpoint not found")
    exit(1)

# Keywords match dataset logic
# 0=Other, 1=History, 2=Science, 3=Fiction, 4=Love (Dataset order depends on config keywords)
# Config: keywords_for_labeling: [history, science, fiction, love]
# Dataset logic: index + 1
idx_to_label = {
    0: "Other",
    1: "history",
    2: "science",
    3: "fiction",
    4: "love"
}

test_sentences = [
    "Napoleon was a great general.",
    "Quantum physics is complicated.",
    "She felt deep affection for him.",
    "The science fiction story was set in space.",
    "History teaches us about the past.",
    "Love is a wonderful feeling."
]

print("Predictions:")
for text in test_sentences:
    token_ids = tokenizer.encode(text)
    # Pad to min length required by model? EmbeddingBag handles variable length, but needs offsets.
    # SimpleClassifier forward takes (text, offsets).
    # Wait, Classifier definition: forward(self, text, offsets)
    # But usually Predictor handles this.
    
    # We need to simulate batch of 1
    text_tensor = torch.tensor(token_ids, dtype=torch.long)
    offsets = torch.tensor([0], dtype=torch.long)
    
    with torch.no_grad():
        output = model(text_tensor, offsets)
        probs = torch.softmax(output, dim=1)
        conf, pred = torch.max(probs, 1)
        
        label_idx = pred.item()
        label = idx_to_label.get(label_idx, "Unknown")
        print(f"Text: '{text}' -> {label} ({conf.item():.4f})")
