import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import logging
from tqdm import tqdm

logger = logging.getLogger(__name__)

class Trainer:
    def __init__(self, config, model, dataset):
        self.config = config
        self.model = model
        self.dataset = dataset
        self.device = torch.device(config.get('device', 'cpu'))
        self.batch_size = config.get('batch_size', 16)
        self.epochs = config.get('epochs', 5)
        self.lr = config.get('learning_rate', 0.001)
        self.save_dir = config.get('save_dir', 'models/checkpoints')
        
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
            
        self.model.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

    def train(self):
        # Split dataset
        val_size = int(len(self.dataset) * 0.1) # 10% validation
        train_size = len(self.dataset) - val_size
        train_dataset, val_dataset = random_split(self.dataset, [train_size, val_size])
        
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size)
        
        logger.info(f"Starting training on {self.device}...")
        
        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.epochs}")
            for inputs, labels in pbar:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                pbar.set_postfix({'loss': loss.item()})
            
            avg_loss = total_loss / len(train_loader)
            val_acc = self._evaluate(val_loader)
            
            logger.info(f"Epoch {epoch+1}: Train Loss: {avg_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            # Checkpoint
            torch.save(self.model.state_dict(), os.path.join(self.save_dir, f"epoch_{epoch+1}.pt"))

        # Save final
        torch.save(self.model.state_dict(), os.path.join(self.save_dir, "final_model.pt"))
        logger.info("Training complete.")

    def _evaluate(self, loader):
        self.model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        if total == 0: return 0.0
        return correct / total
