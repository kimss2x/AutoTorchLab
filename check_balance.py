import sys
import os
import collections
from src.data.tokenizer import SimpleTokenizer
from src.data.dataset import TextClassificationDataset
import yaml

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

config = load_config('configs/config.yaml')
processed_file = os.path.join(config['data']['processed_dir'], config['data']['processed_filename'])

tokenizer = SimpleTokenizer()
tokenizer.load('vocab.json')

keywords = config['data'].get('keywords_for_labeling', [])
dataset = TextClassificationDataset(
    data_path=processed_file, 
    tokenizer=tokenizer, 
    keywords=keywords
)

print(f"Total samples: {len(dataset)}")
print(f"Keywords: {keywords}")

labels = [dataset[i][1].item() for i in range(len(dataset))]
counts = collections.Counter(labels)

print("\nLabel Distribution:")
for label_idx, count in counts.items():
    if label_idx == 0:
        name = "Other"
    else:
        name = keywords[label_idx - 1]
    print(f"Label {label_idx} ({name}): {count}")
