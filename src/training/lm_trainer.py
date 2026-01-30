
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import logging
from tqdm import tqdm
import math

logger = logging.getLogger(__name__)

class LMTrainer:
    def __init__(self, config, model, train_dataset, valid_dataset):
        self.config = config
        self.model = model
        self.train_dataset = train_dataset
        self.valid_dataset = valid_dataset
        self.device = torch.device(config.get('device', 'cpu'))
        
        # Training params
        training_conf = config['training']
        self.batch_size = training_conf.get('batch_size', 16)
        self.epochs = training_conf.get('epochs', 3)
        self.lr = float(training_conf.get('learning_rate', 3e-4))
        self.save_dir = training_conf.get('save_dir', 'models/checkpoints_lm')
        self.log_interval = training_conf.get('log_interval', 10)
        
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
            
        self.model.to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.lr)
        
    def train(self):
        train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)
        valid_loader = DataLoader(self.valid_dataset, batch_size=self.batch_size, shuffle=False)
        
        logger.info(f"Starting pretraining on {self.device}...")
        logger.info(f"Train steps: {len(train_loader)} per epoch")
        
        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.epochs}")
            for step, (x, y) in enumerate(pbar):
                x, y = x.to(self.device), y.to(self.device)
                
                self.optimizer.zero_grad()
                logits, loss = self.model(x, y)
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                pbar.set_postfix({'loss': f"{loss.item():.4f}"})
                
                if step % self.log_interval == 0:
                    pass # Could log to file/tensorboard here
            
            avg_train_loss = total_loss / len(train_loader)
            val_loss = self.evaluate(valid_loader)
            
            # Perplexity
            try:
                train_ppl = math.exp(avg_train_loss)
                val_ppl = math.exp(val_loss)
            except OverflowError:
                train_ppl = float('inf')
                val_ppl = float('inf')
                
            logger.info(f"Epoch {epoch+1}: Train Loss {avg_train_loss:.4f} (PPL {train_ppl:.2f}) | Val Loss {val_loss:.4f} (PPL {val_ppl:.2f})")
            
            # Save checkpoint
            ckpt_path = os.path.join(self.save_dir, f"gpt_epoch_{epoch+1}.pt")
            torch.save(self.model.state_dict(), ckpt_path)
            
        logger.info("Training complete.")

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        total_loss = 0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            logits, loss = self.model(x, y)
            total_loss += loss.item()
            
        return total_loss / len(loader)
