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

def main():
    parser = argparse.ArgumentParser(description='AutoTorchLab MVP')
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='Path to configuration file')
    parser.add_argument('--skip-crawl', action='store_true', help='Skip the crawling step')
    args = parser.parse_args()

    logger.info(f"Loading config from {args.config}")
    config = load_config(args.config)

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
        max_length=config['data'].get('max_length', 128), # Using max_length from data config, wary of high values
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

if __name__ == '__main__':
    main()
