
import argparse
import torch
import yaml
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from models.gpt import GPT
from tokenizers import Tokenizer

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def generate_text(model, tokenizer, device, prompt, args):
    """Helper function to generate text from a prompt."""
    model.eval()
    
    # Encode
    encoded = tokenizer.encode(prompt)
    input_ids = torch.tensor([encoded.ids], dtype=torch.long).to(device)
    
    # Generate
    with torch.no_grad():
        output_ids = model.generate(
            input_ids, 
            max_new_tokens=args.max_new_tokens, 
            temperature=args.temperature, 
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty
        )
        
    # Decode
    generated_text = tokenizer.decode(output_ids[0].tolist())
    return generated_text

def main():
    parser = argparse.ArgumentParser(
        description="AutoTorchLab Text Generation Script",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Core Setup
    parser.add_argument('--config', type=str, default='configs/pretrain.yaml', help="Path to model configuration file")
    parser.add_argument('--checkpoint', type=str, required=True, help="Path to trained model checkpoint (.pt)")
    
    # Input Mode
    parser.add_argument('--prompt', type=str, default="The history of", help="Single prompt text (ignored if --interactive is set)")
    parser.add_argument('--interactive', action='store_true', help="Enter interactive mode to type multiple prompts")
    
    # Generation Params
    parser.add_argument('--max_new_tokens', type=int, default=50, help="Maximum number of tokens to generate")
    parser.add_argument('--temperature', type=float, default=0.8, help="Sampling temperature (0 = greedy decoding)")
    parser.add_argument('--top_k', type=int, default=50, help="Top-K sampling cutoff")
    parser.add_argument('--top_p', type=float, default=None, help="Nucleus (Top-P) sampling threshold (e.g., 0.9)")
    parser.add_argument('--repetition_penalty', type=float, default=1.0, help="Penalty for repeated tokens (e.g., 1.2)")
    
    # Misc
    parser.add_argument('--seed', type=int, default=None, help="Random seed for reproducibility")
    
    args = parser.parse_args()

    # Set Seed
    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    # Load Config
    config = load_config(args.config)
    device = torch.device(config.get('device', 'cpu'))
    
    # 1. Load Tokenizer
    tokenizer_path = config['data']['tokenizer_path']
    if not os.path.exists(tokenizer_path):
        print(f"Error: Tokenizer not found at {tokenizer_path}")
        return
        
    tokenizer = Tokenizer.from_file(tokenizer_path)
    
    # 2. Load Model
    model_conf = config['model']
    ctx_len = config['data']['context_length']
    vocab_size = config['data']['vocab_size']
    
    print(f"Initializing GPT ({model_conf})...")
    model = GPT(
        vocab_size=vocab_size,
        embed_dim=model_conf['embed_dim'],
        num_layers=model_conf['num_layers'],
        num_heads=model_conf['num_heads'],
        context_length=ctx_len,
        dropout=0.0 # No dropout for inference
    )
    
    print(f"Loading checkpoint from {args.checkpoint}...")
    try:
        state_dict = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state_dict)
    except Exception as e:
        print(f"Failed to load checkpoint: {e}")
        return
        
    model.to(device)
    
    # 3. Interactive Loop or Single Run
    if args.interactive:
        print("\n" + "="*40)
        print(" INTERACTIVE GENERATION MODE")
        print(" Type 'exit' or 'quit' to stop.")
        print("="*40 + "\n")
        
        while True:
            try:
                user_prompt = input("Prompt > ")
            except KeyboardInterrupt:
                break
                
            if user_prompt.lower() in ('exit', 'quit'):
                break
            if not user_prompt.strip():
                continue
                
            result = generate_text(model, tokenizer, device, user_prompt, args)
            print(f"\nResponse:\n{result}\n")
            print("-" * 20)
            
    else:
        # Single run
        print(f"\nPrompt: {args.prompt}")
        print("-" * 40)
        result = generate_text(model, tokenizer, device, args.prompt, args)
        print(result)
        print("-" * 40)

if __name__ == '__main__':
    main()
