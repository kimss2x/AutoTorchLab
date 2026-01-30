
import argparse
import os
import sys
import yaml
import logging

# Add src path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data.train_tokenizer import train_tokenizer
from data.lm_dataset import LMDataset
from models.gpt import GPT
from training.lm_trainer import LMTrainer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("pretrain.log")
    ]
)
logger = logging.getLogger("Pretrain")

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/pretrain.yaml')
    parser.add_argument('--small', action='store_true', help='Use small datasets (test_train/valid) if available')
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    # 0. Override paths if small mode and test files exist
    if args.small:
        logger.info("Running in SMALL mode. Checking for test files...")
        test_train = "data/processed/test_train.jsonl"
        test_valid = "data/processed/test_valid.jsonl"
        if os.path.exists(test_train) and os.path.exists(test_valid):
            config['data']['train_path'] = test_train
            config['data']['valid_path'] = test_valid
            logger.info(f"Using test data: {test_train}")
    
    # 1. Train Tokenizer
    tokenizer_path = config['data']['tokenizer_path']
    if not os.path.exists(tokenizer_path):
        logger.info("Training tokenizer...")
        train_tokenizer(
            data_path=config['data']['train_path'],
            vocab_size=config['data']['vocab_size'],
            save_path=tokenizer_path
        )
    else:
        logger.info(f"Using existing tokenizer at {tokenizer_path}")
        
    # 2. Dataset
    ctx_len = config['data']['context_length']
    logger.info("Loading datasets...")
    train_ds = LMDataset(config['data']['train_path'], tokenizer_path, ctx_len)
    valid_ds = LMDataset(config['data']['valid_path'], tokenizer_path, ctx_len)
    
    logger.info(f"Train chunks: {len(train_ds)}, Valid chunks: {len(valid_ds)}")
    
    # 3. Model
    model_conf = config['model']
    logger.info("Initializing model...")
    model = GPT(
        vocab_size=config['data']['vocab_size'],
        embed_dim=model_conf['embed_dim'],
        num_layers=model_conf['num_layers'],
        num_heads=model_conf['num_heads'],
        context_length=ctx_len,
        dropout=model_conf['dropout']
    )
    
    # 4. Train
    trainer = LMTrainer(config, model, train_ds, valid_ds)
    trainer.train()

if __name__ == '__main__':
    main()
