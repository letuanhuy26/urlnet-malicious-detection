import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import csv
import random
import os
import json
import time

# Import our custom URLNet model and Tokenizer
from urlnet_model import URLNet, URLTokenizer

class URLDataset(Dataset):
    """
    PyTorch Dataset wrapper for URL strings and binary labels.
    """
    def __init__(self, urls, labels, tokenizer):
        self.labels = labels
        
        # Pre-transform the URLs to numerical indices for extremely fast training
        print(f"Tokenizing and preparing {len(urls)} URLs...")
        self.char_inputs = [tokenizer.transform_char(url) for url in urls]
        self.word_inputs = [tokenizer.transform_word(url) for url in urls]
        
    def __len__(self):
        return len(self.labels)
        
    def __getitem__(self, idx):
        return (
            torch.tensor(self.char_inputs[idx], dtype=torch.long),
            torch.tensor(self.word_inputs[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.float32)
        )

def load_data_from_csv(csv_path):
    """
    Reads the dataset.csv file using Python's built-in CSV module
    to guarantee zero external dependencies like pandas.
    """
    urls = []
    labels = []
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Please run 'py download_dataset.py' first!"
        )
        
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        for row in reader:
            if len(row) == 2:
                urls.append(row[0])
                labels.append(int(row[1]))
                
    return urls, labels

def calculate_metrics(preds, targets):
    """
    Calculate classification metrics in pure PyTorch (no scikit-learn dependency required).
    """
    preds_binary = (preds >= 0.5).float()
    
    accuracy = (preds_binary == targets).float().mean().item()
    
    TP = ((preds_binary == 1) & (targets == 1)).float().sum().item()
    FP = ((preds_binary == 1) & (targets == 0)).float().sum().item()
    FN = ((preds_binary == 0) & (targets == 1)).float().sum().item()
    
    precision = TP / (TP + FP + 1e-8)
    recall = TP / (TP + FN + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    
    return accuracy, precision, recall, f1

def train_model(csv_path="dataset.csv", epochs=5, batch_size=128, lr=0.001):
    print("=== STEP 1: Loading Dataset ===")
    urls, labels = load_data_from_csv(csv_path)
    
    # Shuffle and Split (80% Train, 20% Validation)
    combined = list(zip(urls, labels))
    random.shuffle(combined)
    urls, labels = zip(*combined)
    
    split_idx = int(0.8 * len(urls))
    train_urls, val_urls = urls[:split_idx], urls[split_idx:]
    train_labels, val_labels = labels[:split_idx], labels[split_idx:]
    
    print(f"Total samples: {len(urls)}")
    print(f"  - Train samples: {len(train_urls)}")
    print(f"  - Validation samples: {len(val_urls)}")
    
    # ====================================================
    # STEP 2: Tokenization & Vocabulary Building
    # ====================================================
    print("\n=== STEP 2: Building Vocabulary ===")
    tokenizer = URLTokenizer(max_char_len=200, max_word_len=20)
    # Fit only on the training URLs to prevent data leakage
    tokenizer.fit(train_urls)
    
    # Save vocabularies for future inference / prediction scripts
    vocab_dir = "weights"
    os.makedirs(vocab_dir, exist_ok=True)
    vocab_path = os.path.join(vocab_dir, "vocab.json")
    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump({
            "char_to_idx": tokenizer.char_to_idx,
            "word_to_idx": tokenizer.word_to_idx
        }, f, indent=4, ensure_ascii=False)
    print(f"Tokenizer vocabularies saved to '{vocab_path}'")
    
    # Create Dataset and DataLoader
    train_dataset = URLDataset(train_urls, train_labels, tokenizer)
    val_dataset = URLDataset(val_urls, val_labels, tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # ====================================================
    # STEP 3: Model Setup
    # ====================================================
    print("\n=== STEP 3: Initializing URLNet Model ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}")
    
    model = URLNet(
        char_vocab_size=len(tokenizer.char_to_idx),
        word_vocab_size=len(tokenizer.word_to_idx),
        char_embed_dim=32,
        word_embed_dim=32,
        char_seq_len=200,
        word_seq_len=20,
        filter_sizes=[3, 4, 5, 6],
        num_filters=256,
        fc_dim=512,
        dropout_rate=0.5
    ).to(device)
    
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # ====================================================
    # STEP 4: Training Loop
    # ====================================================
    print("\n=== STEP 4: Starting Model Training ===")
    best_val_f1 = 0.0
    
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_preds = []
        train_targets = []
        
        start_time = time.time()
        for char_inputs, word_inputs, targets in train_loader:
            char_inputs, word_inputs = char_inputs.to(device), word_inputs.to(device)
            targets = targets.to(device).unsqueeze(1)
            
            optimizer.zero_grad()
            outputs = model(char_inputs, word_inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * char_inputs.size(0)
            train_preds.append(outputs.detach().cpu())
            train_targets.append(targets.cpu())
            
        epoch_time = time.time() - start_time
        train_loss /= len(train_dataset)
        train_preds = torch.cat(train_preds, dim=0)
        train_targets = torch.cat(train_targets, dim=0)
        
        # Calculate Train Metrics
        train_acc, train_prec, train_rec, train_f1 = calculate_metrics(train_preds, train_targets)
        
        # Validation Loop
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_targets = []
        
        with torch.no_grad():
            for char_inputs, word_inputs, targets in val_loader:
                char_inputs, word_inputs = char_inputs.to(device), word_inputs.to(device)
                targets = targets.to(device).unsqueeze(1)
                
                outputs = model(char_inputs, word_inputs)
                loss = criterion(outputs, targets)
                
                val_loss += loss.item() * char_inputs.size(0)
                val_preds.append(outputs.cpu())
                val_targets.append(targets.cpu())
                
        val_loss /= len(val_dataset)
        val_preds = torch.cat(val_preds, dim=0)
        val_targets = torch.cat(val_targets, dim=0)
        
        # Calculate Validation Metrics
        val_acc, val_prec, val_rec, val_f1 = calculate_metrics(val_preds, val_targets)
        
        print(f"Epoch {epoch}/{epochs} ({epoch_time:.1f}s):")
        print(f"  [Train] Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | F1: {train_f1:.4f}")
        print(f"  [Val  ] Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f}")
        
        # Save the model if it outperforms previous best validation F1 score
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            model_path = os.path.join(vocab_dir, "urlnet_best.pth")
            torch.save(model.state_dict(), model_path)
            print(f"  ⭐ New best validation F1! Saved model checkpoint to '{model_path}'")
            
    print("\nTraining completed successfully!")
    print(f"Best Validation F1-Score: {best_val_f1:.4f}")

if __name__ == "__main__":
    # Standard hyperparameter configuration
    train_model(
        csv_path="dataset.csv",
        epochs=5,
        batch_size=128,
        lr=0.001
    )
