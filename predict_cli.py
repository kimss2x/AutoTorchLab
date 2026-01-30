import torch
import yaml
import os
import sys
import argparse
from src.data.tokenizer import SimpleTokenizer
from src.models.classifier import SimpleClassifier

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def predict(text, model, tokenizer, device, config):
    model.eval()
    
    # Preprocess
    token_ids = tokenizer.encode(text)
    tensor_in = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0).to(device) # (1, seq_len)
    
    with torch.no_grad():
        outputs = model(tensor_in)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        pred_idx = torch.argmax(probabilities, dim=1).item()
        
    # Map index to label
    keywords = config['data'].get('keywords_for_labeling', [])
    # 0 is 'Other', 1..N are keywords
    if pred_idx == 0:
        label = "Other"
    else:
        label = keywords[pred_idx - 1]
        
    return label, probabilities[0].tolist()

def main():
    parser = argparse.ArgumentParser(description='AutoTorchLab Predictor')
    parser.add_argument('--text', type=str, help='Text to classify')
    parser.add_argument('--interactive', action='store_true', help='Run in interactive mode')
    args = parser.parse_args()

    # Load Config
    config_path = 'configs/config.yaml'
    config = load_config(config_path)
    
    # Load Tokenizer
    tokenizer = SimpleTokenizer()
    vocab_path = "vocab.json"
    if not os.path.exists(vocab_path):
        print("Error: vocab.json not found. Run training first.")
        return
    tokenizer.load(vocab_path)
    
    # Load Model
    device = torch.device(config['training'].get('device', 'cpu'))
    model_conf = config['model']
    model = SimpleClassifier(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=model_conf['embedding_dim'],
        hidden_dim=model_conf['hidden_dim'],
        num_classes=model_conf['num_classes'],
        padding_idx=model_conf.get('padding_idx', 0)
    )
    
    ckpt_path = os.path.join(config['training']['save_dir'], 'final_model.pt')
    if not os.path.exists(ckpt_path):
        print(f"Error: Model checkpoint {ckpt_path} not found.")
        return
        
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.to(device)
    print("Model loaded successfully.")

    keywords = ["Other"] + config['data'].get('keywords_for_labeling', [])

    if args.text:
        label, probs = predict(args.text, model, tokenizer, device, config)
        print(f"\nInput: {args.text}")
        print(f"Prediction: {label}")
        print("Probabilities:")
        for k, p in zip(keywords, probs):
            print(f"  {k}: {p:.4f}")
            
    if args.interactive:
        print("\n--- Interactive Prediction Mode (Type 'exit' to quit) ---")
        while True:
            text = input("\nEnter text: ")
            if text.lower() in ['exit', 'quit']:
                break
            label, probs = predict(text, model, tokenizer, device, config)
            print(f"Prediction: \033[92m{label}\033[0m") # Green color
            print(f"Confidence: {max(probs):.4f}")

if __name__ == '__main__':
    main()
