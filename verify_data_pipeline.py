import sys
import os
import yaml
import logging

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.crawler.simple_crawler import SimpleCrawler
from src.data.processor import DataProcessor
from src.data.tokenizer import SimpleTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("VerifyData")

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def main():
    logger.info("Verifying Data Pipeline (Crawler -> Processor -> Tokenizer)")
    config = load_config('configs/config.yaml')

    # 1. Crawler
    if config.get('crawler'):
        logger.info("1. Testing Crawler...")
        crawler = SimpleCrawler(config['crawler'])
        crawler.crawl()
    
    # 2. Processor
    if config.get('data'):
        logger.info("2. Testing Processor...")
        processor = DataProcessor(config['data'])
        processor.process()

    # 3. Tokenizer
    logger.info("3. Testing Tokenizer...")
    processed_file = os.path.join(config['data']['processed_dir'], config['data']['processed_filename'])
    if os.path.exists(processed_file):
        tokenizer = SimpleTokenizer(vocab_size=100)
        # Mock fitting on small data
        with open(processed_file, 'r', encoding='utf-8') as f:
            lines = f.readline()
            if lines:
                import json
                text = json.loads(lines)['text']
                logger.info(f"Sample text: {text[:50]}...")
                tokenizer.fit([text])
                encoded = tokenizer.encode("the of")
                logger.info(f"Encoded 'the of': {encoded}")
    else:
        logger.error("Processed file not found!")

if __name__ == '__main__':
    main()
