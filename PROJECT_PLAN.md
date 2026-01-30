# AutoTorchLab: Technical Project Plan

## 1. Project Overview
**AutoTorchLab** is an automated, end-to-end learning framework designed to bridge the gap between raw web data and trained PyTorch models. 

- **Purpose**: To provide a reliable "learning engine baseline" that automates the lifecycle of dataset creation (crawling, cleaning) and model training.
- **Target Users**: AI Researchers, ML Engineers, and Solo Developers who need a controllable, small-scale self-learning system without the complexity of enterprise distributed clusters.
- **Core Philosophy**:
  - **Data-Centric AI**: Quality of data processing is as important as the model architecture.
  - **Modularity**: Components (Crawler, Cleaner, Trainer) are loosely coupled and swappable.
  - **Reproducibility**: Experiments are config-driven and deterministic where possible.

## 2. System Architecture
The system follows a linear pipeline execution flow:

`Web Source` -> **[Crawler]** -> `Raw Data` -> **[Parser/Extractor]** -> **[Cleaner/Deduplicator]** -> `Structured Dataset` -> **[Tokenizer]** -> `Tensor Data` -> **[Training Engine]** -> `Model Artifacts`

### High-Level Flow
1. **Acquisition**: The Crawler fetches raw HTML/Content.
2. **Refinement**: The Data Processor parses, cleans, and deduplicates content.
3. **Representation**: Text is tokenized and chunked into training-ready tensors.
4. **Learning**: The Training Engine loads tensor data and optimizes the model.
5. **Persistence**: Models and logs are saved to the Registry.

## 3. Core Modules

### 3.1 Web Crawler
- **Responsibility**: Fetch web pages respecting `robots.txt` and rate limits.
- **Input**: List of Seed URLs.
- **Output**: Raw HTML/JSON files stored in `data/raw/{timestamp}/`.
- **Design**: Uses `requests` and `BeautifulSoup` (or `Scrapy` if specific concurrency tailored needed). Stores metadata (URL, timestamp) alongside content.

### 3.2 Data Parser / Extractor
- **Responsibility**: Convert raw HTML to clean text; remove boilerplate (navbars, footers).
- **Input**: Raw HTML files.
- **Output**: JSONL files containing `{ "url": "...", "text": "...", "meta": {...} }`.
- **Design**: Uses `trafilatura` or custom heuristic rules to extract main content.

### 3.3 Data Cleaner & Deduplicator
- **Responsibility**: Remove garbage data, duplicate documents, and PII (optional).
- **Input**: Extracted JSONL.
- **Output**: Cleaned JSONL in `data/processed/`.
- **Design**: 
  - **Exact Dedup**: MD5 hash of content.
  - **Near-Dedup**: MinHash + LSH (Locality Sensitive Hashing) for fuzzy matching.
  - **Filtering**: Removal of too short/long texts or texts with high special-character ratios.

### 3.4 Tokenizer & Chunker
- **Responsibility**: Convert text to integers; chunk long texts into context windows (e.g., 512 tokens).
- **Input**: Cleaned Text.
- **Output**: `.pt` or `.bin` files (memory-mapped) for efficient loading.
- **Design**: leveraged `tokenizers` (HuggingFace) library. Supports Training custom BPE tokenizers or using pretrained ones.

### 3.5 Dataset & DataLoader
- **Responsibility**: Efficiently stream data to the GPU.
- **Input**: Tokenized files.
- **Output**: Batches of tensors `(B, T)`.
- **Design**: Custom `torch.utils.data.IterableDataset` to handle datasets larger than RAM.

### 3.6 Training Engine
- **Responsibility**: Manage the training loop, optimizer steps, and validation.
- **Input**: DataLoader, Model, Config.
- **Output**: Trained weights, loss logs.
- **Design**: Pure PyTorch loop for transparency (avoiding heavy abstractions like Lightning initially to ensure "fundamentals"). Features: Gradient Clipping, Learning Rate Scheduling, AMP (Mixed Precision).

### 3.7 Model Registry (Lightweight)
- **Responsibility**: Track available models and experimental results.
- **Design**: A simple file-system based registry structure: `models/{model_name}/{version}/`.

### 3.8 Experiment Logging
- **Responsibility**: Visualize loss curves and metrics.
- **Design**: `TensorBoard` or simple CSV logging. Checkpointing saves `state_dict` + optimizer state + config.

## 4. Initial Learning Models

### 4.1 `NanoTransformer` (Generative)
- **Type**: Decoder-only Transformer (GPT-2 style).
- **Why**: The gold standard for modern NLP; tests the system's ability to learn structure and syntax.
- **Use Case**: Autocompletion, synthetic text generation.

### 4.2 `TextClassifier` (Discriminative)
- **Type**: Simple Bag-of-Embeddings or small LSTM.
- **Why**: Verifies the pipeline's ability to handle labeled data (if available) or self-supervised classification tasks.
- **Use Case**: Topic categorization, sentiment analysis logic.

## 5. Training Workflow
1. **Config Load**: Read `config.yaml` to set hyperparameters (LR, batch_size, model_type).
2. **Data Prep**: Check if data generated; if not, trigger pipeline (optional) or loading existing.
3. **Init**: Initialize Model and Optimizer.
4. **Loop**: 
   - Get Batch -> Forward -> Loss -> Backward -> Clip Grads -> Optimizer Step.
   - Every N steps: Evaluate on Validation Set.
5. **Checkpoint**: Save best model based on val_loss.
6. **Resume**: Ability to load `ckpt.pt` and continue from strict step count.

## 6. Data Quality Strategy
- **Noise Handling**:
  - Regex filters to remove URLs, Emails, and Javascript artifacts.
  - Language detection (keep only English initially, e.g., using `langdetect`).
- **Duplicate Detection**: 
  - Content-based hashing (SHA-256) for exact matches.
  - Jaccard Similarity on n-grams for soft duplicates.
- **Quality Scoring**: Perplexity scoring (filtering out text with high perplexity if a small reference model exists) or simple heuristic rules (avg word length).

## 7. Folder Structure Proposal
```
AutoTorchLab/
├── configs/             # YAML configuration files
│   ├── defaults.yaml
│   └── experiments/
├── data/
│   ├── raw/             # HTML dumps
│   ├── processed/       # Cleaned JSONL
│   └── tokenized/       # Binary tensor data
├── notebooks/           # Jupyter notebooks for analysis/prototyping
├── src/
│   ├── crawler/         # Spider logic
│   ├── data/            # Cleaning, Tokenization, Dataset classes
│   ├── models/          # PyTorch model definitions
│   ├── training/        # Trainer engine, loops
│   └── utils/           # Logging, registry, formatting
├── tests/               # Unit tests
├── main.py              # Entry point CLI
├── requirements.txt
└── README.md
```

## 8. Configuration & Reproducibility
- **Config-Driven**: typically `Hydra` or simple `yaml` loading. All hyperparams must be in the file, not hardcoded.
- **Seeding**: `torch.manual_seed`, `np.random.seed`, `random.seed` set at startup.
- **Versioning**: Each run saves a snapshot of the config used to `models/{run_id}/config_snapshot.yaml`.

## 9. Future Extensions
- **Multi-GPU**: Add `DistributedDataParallel` support.
- **LLM Fine-Tuning**: Adapters (LoRA) for loading larger pretrained models (Llama, etc.).
- **Online Refresh**: Continuous crawling and incremental training.
- **Active Learning**: Model uncertainty queries the crawler for specific topics.

## 10. Summary
This architecture provides a solid, "glass-box" foundation for ML research. By building the crawler and data processing pipeline from scratch alongside the model, AutoTorchLab ensures total control over the "Food" (Data) and the "Body" (Model) of the AI, solving the black-box data problem common in tutorial implementation. It deliberately avoids distributed systems complexity to ensure code readability and ease of debugging on single workstations.
