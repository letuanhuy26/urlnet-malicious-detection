import torch
import torch.nn as nn
import torch.nn.functional as F
import re

class URLNet(nn.Module):
    """
    PyTorch Implementation of URLNet:
    "URLNet: Learning a URL Representation with Deep Learning for Malicious URL Detection"
    (arXiv:1802.03162)
    
    This model extracts and fuses features from both Character-level and Word-level 
    representations of a URL using 1D Convolutional Neural Networks.
    """
    def __init__(self, 
                 char_vocab_size, 
                 word_vocab_size, 
                 char_embed_dim=32, 
                 word_embed_dim=32, 
                 char_seq_len=200, 
                 word_seq_len=200, 
                 filter_sizes=[3, 4, 5, 6], 
                 num_filters=256, 
                 fc_dim=512, 
                 dropout_rate=0.5):
        super(URLNet, self).__init__()
        
        self.char_seq_len = char_seq_len
        self.word_seq_len = word_seq_len
        
        # ----------------------------------------------------
        # 1. Character-level CNN Branch
        # ----------------------------------------------------
        self.char_embedding = nn.Embedding(
            num_embeddings=char_vocab_size, 
            embedding_dim=char_embed_dim, 
            padding_idx=0
        )
        
        # 1D Convolution layers for Character branch with multiple filter sizes
        self.char_convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=char_embed_dim, 
                out_channels=num_filters, 
                kernel_size=fs
            ) for fs in filter_sizes
        ])
        
        # ----------------------------------------------------
        # 2. Word-level CNN Branch
        # ----------------------------------------------------
        self.word_embedding = nn.Embedding(
            num_embeddings=word_vocab_size, 
            embedding_dim=word_embed_dim, 
            padding_idx=0
        )
        
        # 1D Convolution layers for Word branch with multiple filter sizes
        self.word_convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=word_embed_dim, 
                out_channels=num_filters, 
                kernel_size=fs
            ) for fs in filter_sizes
        ])
        
        # ----------------------------------------------------
        # 3. Feature Fusion & Classifier
        # ----------------------------------------------------
        # Total channels after concatenating all max-pooled filter outputs
        # from both Char-CNN and Word-CNN
        total_conv_features = (len(filter_sizes) * num_filters) * 2
        
        self.fc1 = nn.Linear(total_conv_features, fc_dim)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(fc_dim, 1)
        
    def forward(self, char_inputs, word_inputs):
        """
        Args:
            char_inputs: Tensor of shape (batch_size, char_seq_len) containing character indices
            word_inputs: Tensor of shape (batch_size, word_seq_len) containing word indices
        Returns:
            prob: Sigmoid output representing the probability of the URL being malicious (shape: [batch_size, 1])
        """
        # ====================================================
        # Character Branch Feature Extraction
        # ====================================================
        # [batch_size, char_seq_len] -> [batch_size, char_seq_len, char_embed_dim]
        char_embeds = self.char_embedding(char_inputs)
        # Conv1d expects shape: [batch_size, channel (embed_dim), length (seq_len)]
        char_embeds = char_embeds.permute(0, 2, 1)
        
        char_pooled_outputs = []
        for conv in self.char_convs:
            # Conv output shape: [batch_size, num_filters, length_after_conv]
            c = F.relu(conv(char_embeds))
            # Global Max Pooling along the sequence dimension
            # Max Pool output shape: [batch_size, num_filters]
            p = F.max_pool1d(c, kernel_size=c.size(2)).squeeze(2)
            char_pooled_outputs.append(p)
            
        # Concatenate all char features: [batch_size, len(filter_sizes) * num_filters]
        char_feats = torch.cat(char_pooled_outputs, dim=1)
        
        # ====================================================
        # Word Branch Feature Extraction
        # ====================================================
        # [batch_size, word_seq_len] -> [batch_size, word_seq_len, word_embed_dim]
        word_embeds = self.word_embedding(word_inputs)
        # Permute for Conv1d: [batch_size, embed_dim, seq_len]
        word_embeds = word_embeds.permute(0, 2, 1)
        
        word_pooled_outputs = []
        for conv in self.word_convs:
            c = F.relu(conv(word_embeds))
            p = F.max_pool1d(c, kernel_size=c.size(2)).squeeze(2)
            word_pooled_outputs.append(p)
            
        # Concatenate all word features: [batch_size, len(filter_sizes) * num_filters]
        word_feats = torch.cat(word_pooled_outputs, dim=1)
        
        # ====================================================
        # Feature Fusion & Fully Connected Classifier
        # ====================================================
        # Combine char and word features: [batch_size, total_conv_features]
        fused_feats = torch.cat((char_feats, word_feats), dim=1)
        
        x = F.relu(self.fc1(fused_feats))
        x = self.dropout(x)
        logits = self.fc2(x)
        
        # Output probability (Benign vs Malicious)
        prob = torch.sigmoid(logits)
        return prob

class URLTokenizer:
    """
    Helper tokenizer to build vocabulary and convert URL strings 
    into numerical sequences of indices for characters and words.
    """
    def __init__(self, max_char_len=200, max_word_len=200):
        self.max_char_len = max_char_len
        self.max_word_len = max_word_len
        
        # Initialize vocabularies with a padding token <PAD> at index 0
        self.char_to_idx = {"<PAD>": 0, "<UNK>": 1}
        self.word_to_idx = {"<PAD>": 0, "<UNK>": 1}
        
    def tokenize_words(self, url: str):
        # Splitting URL by common delimiters
        delimiters = r'[/.?=&_\-]'
        words = re.split(delimiters, url)
        # Filter out empty strings
        return [w for w in words if w]

    def fit(self, urls):
        """
        Build character and word vocabularies from a list of URLs
        """
        for url in urls:
            # Update character vocabulary
            for char in url:
                if char not in self.char_to_idx:
                    self.char_to_idx[char] = len(self.char_to_idx)
            
            # Update word vocabulary
            words = self.tokenize_words(url)
            for word in words:
                if word not in self.word_to_idx:
                    self.word_to_idx[word] = len(self.word_to_idx)
                    
        print(f"Char vocabulary size: {len(self.char_to_idx)}")
        print(f"Word vocabulary size: {len(self.word_to_idx)}")
        
    def transform_char(self, url: str):
        indices = []
        for char in url[:self.max_char_len]:
            indices.append(self.char_to_idx.get(char, 1)) # 1 is <UNK>
            
        # Pad sequence if needed
        if len(indices) < self.max_char_len:
            indices += [0] * (self.max_char_len - len(indices)) # 0 is <PAD>
        return indices

    def transform_word(self, url: str):
        words = self.tokenize_words(url)
        indices = []
        for word in words[:self.max_word_len]:
            indices.append(self.word_to_idx.get(word, 1)) # 1 is <UNK>
            
        # Pad sequence if needed
        if len(indices) < self.max_word_len:
            indices += [0] * (self.max_word_len - len(indices)) # 0 is <PAD>
        return indices

# Simple Test
if __name__ == "__main__":
    # Sample URLs for demonstration
    sample_urls = [
        "https://www.google.com/search?q=pytorch",
        "http://paypal-login-secure-update.xyz/verify-account",
        "https://github.com/Antimalweb/URLNet"
    ]
    
    # Initialize tokenizer and fit on samples
    tokenizer = URLTokenizer(max_char_len=50, max_word_len=10)
    tokenizer.fit(sample_urls)
    
    # Transform URLs
    char_tensors = torch.tensor([tokenizer.transform_char(u) for u in sample_urls])
    word_tensors = torch.tensor([tokenizer.transform_word(u) for u in sample_urls])
    
    print("\nTransformed Char Shape:", char_tensors.shape)
    print("Transformed Word Shape:", word_tensors.shape)
    
    # Initialize URLNet
    model = URLNet(
        char_vocab_size=len(tokenizer.char_to_idx),
        word_vocab_size=len(tokenizer.word_to_idx),
        char_embed_dim=16,
        word_embed_dim=16,
        char_seq_len=50,
        word_seq_len=10,
        filter_sizes=[3, 4, 5],
        num_filters=64,
        fc_dim=128
    )
    
    # Forward pass
    with torch.no_grad():
        output = model(char_tensors, word_tensors)
        print("\nModel Output Probabilities:")
        for url, prob in zip(sample_urls, output):
            print(f"URL: {url} | Malicious Prob: {prob.item():.4f}")
