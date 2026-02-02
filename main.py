import argparse
import yaml
import logging
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.crawler.simple_crawler import SimpleCrawler
from src.data.processor import DataProcessor
from src.data.tokenizer import SimpleTokenizer
from src.data.dataset import TextClassificationDataset
from src.models.classifier import SimpleClassifier
from src.training.trainer import Trainer
import predict_cli  # Import the prediction logic

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("autotorchlab.log")
    ]
)
logger = logging.getLogger("Main")

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def run_training(config, args):
    # 1. Crawl
    if config.get('crawler') and not args.skip_crawl:
        crawler = SimpleCrawler(config['crawler'])
        crawler.crawl()

    # 2. Process
    if config.get('data'):
        processor = DataProcessor(config['data'])
        processor.process()

    # 3. Tokenize
    processed_file = os.path.join(config['data']['processed_dir'], config['data']['processed_filename'])
    if not os.path.exists(processed_file):
        logger.error(f"Data file {processed_file} not found. Aborting.")
        return

    tokenizer = SimpleTokenizer(vocab_size=config['data'].get('vocab_size', 5000))
    
    # Load or Fit
    vocab_path = "vocab.json"
    if os.path.exists(vocab_path):
        tokenizer.load(vocab_path)
    else:
        # Load texts to fit
        import json
        texts = []
        with open(processed_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    texts.append(item['text'])
        tokenizer.fit(texts)
        tokenizer.save(vocab_path)

    # 4. Dataset
    keywords = config['data'].get('keywords_for_labeling', [])
    dataset = TextClassificationDataset(
        data_path=processed_file, 
        tokenizer=tokenizer, 
        max_length=config['data'].get('max_length', 128),
        keywords=keywords
    )

    if len(dataset) == 0:
        logger.error("Dataset is empty. Check crawling/processing.")
        return

    # 5. Model
    model_conf = config['model']
    model = SimpleClassifier(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=model_conf['embedding_dim'],
        hidden_dim=model_conf['hidden_dim'],
        num_classes=model_conf['num_classes'],
        padding_idx=model_conf.get('padding_idx', 0)
    )

    # 6. Train
    train_conf = config['training']
    trainer = Trainer(train_conf, model, dataset)
    trainer.train()

def main():
    parser = argparse.ArgumentParser(description='AutoTorchLab MVP')
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='Path to configuration file')
    parser.add_argument('--skip-crawl', action='store_true', help='Skip the crawling step')
    parser.add_argument('--mode', type=str, choices=['train', 'predict', 'interactive'], default='train', help='Mode to run: train, predict, or interactive')
    parser.add_argument('--text', type=str, help='Text to predict (only for predict mode)')
    
    args = parser.parse_args()

    # If user just runs `python main.py` without args, we can hint them or default to train. 
    # Current default is 'train' to preserve backward compatibility, but we verify config exists.
    
    config = load_config(args.config)

    if args.mode == 'train':
        logger.info(f"Starting training pipeline with config from {args.config}")
        run_training(config, args)
    elif args.mode in ['predict', 'interactive']:
        # Delegate to predict_cli logic
        # We need to adapt it slightly or re-implement the calling logic here
        logger.info("Starting prediction mode...")
        
        # We can construct a namespace or similar to pass to predict_cli's main logic if it was reusable,
        # but predict_cli.main() parses args itself. 
        # Better to reuse the functions from predict_cli.
        
        # Re-using predict_cli logic directly
        import torch
        
        # Load Tokenizer
        tokenizer = SimpleTokenizer()
        vocab_path = "vocab.json"
        if not os.path.exists(vocab_path):
            logger.error("vocab.json not found. Run training first.")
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
            logger.error(f"Model checkpoint {ckpt_path} not found. Run training first.")
            return
            
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        model.to(device)
        logger.info("Model loaded successfully.")
        
        if args.mode == 'predict' and args.text:
            label, probs = predict_cli.predict(args.text, model, tokenizer, device, config)
            print(f"\nInput: {args.text}")
            print(f"Prediction: {label}")
            print("Probabilities:")
            keywords = ["Other"] + config['data'].get('keywords_for_labeling', [])
            for k, p in zip(keywords, probs):
                print(f"  {k}: {p:.4f}")
        elif args.mode == 'interactive':
            print("\n--- Interactive Prediction Mode (Type 'exit' to quit) ---")
            while True:
                try:
                    text = input("\nEnter text: ")
                    if text.lower() in ['exit', 'quit']:
                        break
                    label, probs = predict_cli.predict(text, model, tokenizer, device, config)
                    print(f"Prediction: {label}")
                    print(f"Confidence: {max(probs):.4f}")
                except KeyboardInterrupt:
                    break
        else:
             print("For predict mode, please provide --text argument.")

if __name__ == '__main__':
    main()
