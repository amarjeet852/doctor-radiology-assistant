#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Image Captioning Training Script with Spatial Attention (ROCOv2)
Show, Attend and Tell style attention mechanism
Compatible with Windows + Linux
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from PIL import Image
from collections import Counter
import pandas as pd
from torch.amp import autocast, GradScaler
import gc

def clean_memory():
    """Release unused memory from CUDA + Python garbage."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    print("Memory cleaned!")

# ==============================
# Config
# ==============================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

BASE_PATH = r"C:\Users\anmol\Documents\MIC(DL)\ROCOv2-dataset"
TRAIN_IMG_DIR = os.path.join(BASE_PATH, "train")
TEST_IMG_DIR = os.path.join(BASE_PATH, "test")
VALID_IMG_DIR = os.path.join(BASE_PATH, "valid")

TRAIN_CSV = os.path.join(BASE_PATH, "train_captions.csv")
TEST_CSV = os.path.join(BASE_PATH, "test_captions.csv")
VALID_CSV = os.path.join(BASE_PATH, "valid_captions.csv")

EMBED_SIZE = 256
HIDDEN_SIZE = 512
ATTENTION_DIM = 512
EPOCHS = 10
BATCH_SIZE = 16  # Reduced to prevent CUDA memory crash
VOCAB_SIZE_LIMIT = 15000

# ==============================
# Dataset + Vocab (unchanged)
# ==============================
class CaptionDataset(Dataset):
    def __init__(self, dataframe, img_folder, transform=None, vocab=None):
        self.df = dataframe
        self.img_folder = img_folder
        self.transform = transform
        self.vocab = vocab

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row["ID"]
        img_path = os.path.join(self.img_folder, img_name)

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        caption_tokens = str(row["Caption"]).lower().split()
        caption_ids = [self.vocab["<start>"]] + \
                      [self.vocab.get(token, self.vocab["<unk>"]) for token in caption_tokens] + \
                      [self.vocab["<end>"]]

        caption = torch.tensor(caption_ids, dtype=torch.long)
        return image, caption


def collate_fn(batch):
    images, captions = zip(*batch)
    images = torch.stack(images, dim=0)
    captions = pad_sequence(captions, batch_first=True, padding_value=vocab["<pad>"])
    return images, captions

# ==============================
# Spatial Attention Module
# ==============================
class SpatialAttention(nn.Module):
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super().__init__()
        self.encoder_dim = encoder_dim
        self.decoder_dim = decoder_dim
        self.attention_dim = attention_dim
        
        # Linear layers for attention computation
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
        
    def forward(self, encoder_out, decoder_hidden):
        """
        encoder_out: (batch_size, num_pixels, encoder_dim) - (batch, 49, 2048)
        decoder_hidden: (batch_size, decoder_dim)
        """
        batch_size = encoder_out.size(0)
        num_pixels = encoder_out.size(1)
        
        # Compute attention energies
        encoder_att = self.encoder_att(encoder_out)  # (batch, num_pixels, attention_dim)
        decoder_att = self.decoder_att(decoder_hidden)  # (batch, attention_dim)
        
        # Vectorized attention computation
        # Expand decoder_att to match spatial dimensions
        decoder_att_expanded = decoder_att.unsqueeze(1).expand(batch_size, num_pixels, -1)  # (batch, num_pixels, attention_dim)
        
        # Combine attention energies
        att_energies = self.full_att(self.relu(encoder_att + decoder_att_expanded))  # (batch, num_pixels, 1)
        att_weights = self.softmax(att_energies.squeeze(2))  # (batch, num_pixels)
        
        # Compute context vector using vectorized operations
        # att_weights: (batch, num_pixels), encoder_out: (batch, num_pixels, encoder_dim)
        att_weights_expanded = att_weights.unsqueeze(2)  # (batch, num_pixels, 1)
        context = torch.sum(att_weights_expanded * encoder_out, dim=1)  # (batch, encoder_dim)
        
        return context, att_weights

# ==============================
# Encoder with Spatial Features
# ==============================
class EncoderCNN(nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        modules = list(resnet.children())[:-1]  # Remove final FC layer
        self.resnet = nn.Sequential(*modules)
        
        # Output spatial feature map (7x7x2048) and project to embed_size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))
        self.embed = nn.Linear(2048, embed_size)
        
        # Freeze all ResNet layers initially
        for param in self.resnet.parameters():
            param.requires_grad = False
        
        # Unfreeze only layer4
        for name, param in self.resnet.named_parameters():
            if "layer4" in name:
                param.requires_grad = True

    def forward(self, images):
        features = self.resnet(images)  # (batch, 2048, 7, 7)
        features = self.adaptive_pool(features)  # (batch, 2048, 7, 7)
        features = features.permute(0, 2, 3, 1)  # (batch, 7, 7, 2048)
        features = features.view(features.size(0), -1, features.size(-1))  # (batch, 49, 2048)
        return features

# ==============================
# Decoder with Attention
# ==============================
class DecoderRNN(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, attention_dim, encoder_dim=2048):
        super().__init__()
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.encoder_dim = encoder_dim
        
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.attention = SpatialAttention(encoder_dim, hidden_size, attention_dim)
        self.lstm = nn.LSTM(embed_size + encoder_dim, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)
        
        # Initialize weights
        self.init_weights()
        
    def init_weights(self):
        """Initialize weights with Xavier uniform."""
        self.embed.weight.data.uniform_(-0.1, 0.1)
        self.fc.bias.data.fill_(0)
        self.fc.weight.data.uniform_(-0.1, 0.1)
        
    def forward(self, encoder_out, captions, hidden=None):
        """
        encoder_out: (batch_size, num_pixels, encoder_dim)
        captions: (batch_size, seq_len)
        hidden: (1, batch_size, hidden_size)
        """
        batch_size = captions.size(0)
        seq_len = captions.size(1)
        
        # Embed captions
        embeddings = self.embed(captions)  # (batch, seq_len, embed_size)
        
        # Initialize hidden state if not provided
        if hidden is None:
            h0 = torch.zeros(1, batch_size, self.hidden_size).to(captions.device)
            c0 = torch.zeros(1, batch_size, self.hidden_size).to(captions.device)
            hidden = (h0, c0)
        
        outputs = []
        for t in range(seq_len):
            # Get context vector from attention
            # Ensure hidden[0] has correct shape (batch_size, hidden_size)
            hidden_state = hidden[0][-1] 
            context, att_weights = self.attention(encoder_out, hidden_state)  # (batch, encoder_dim)
            
            # Combine embedding with context
            lstm_input = torch.cat([embeddings[:, t, :], context], dim=1)  # (batch, embed_size + encoder_dim)
            
            # LSTM step
            output, hidden = self.lstm(lstm_input.unsqueeze(1), hidden)
            output = self.fc(output.squeeze(1))  # (batch, vocab_size)
            outputs.append(output)
            
        return torch.stack(outputs, dim=1), hidden, att_weights

# ==============================
# Training Functions
# ==============================
def main():
    # Load data
    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    valid_df = pd.read_csv(VALID_CSV)

    for df in [train_df, test_df, valid_df]:
        df["ID"] = df["ID"].astype(str) + ".jpg"

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    # Vocabulary
    all_captions = train_df["Caption"].tolist()
    tokens = [word.lower() for caption in all_captions for word in str(caption).split()]
    word_counts = Counter(tokens)

    global vocab
    vocab = {"<pad>": 0, "<start>": 1, "<end>": 2, "<unk>": 3}
    i = 4
    for word, count in word_counts.most_common(VOCAB_SIZE_LIMIT - 4):
        vocab[word] = i
        i += 1

    VOCAB_SIZE = len(vocab)
    print(f"Final vocab size: {VOCAB_SIZE}")

    train_dataset = CaptionDataset(train_df, TRAIN_IMG_DIR, transform, vocab)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=True
    )

    print(f"Total training batches: {len(train_loader)}")

    # Models
    encoder = EncoderCNN(EMBED_SIZE).to(DEVICE)
    decoder = DecoderRNN(EMBED_SIZE, HIDDEN_SIZE, VOCAB_SIZE, ATTENTION_DIM).to(DEVICE)

    # Load previous attention model if exists
    CHECKPOINT_PATH = "caption_model_attention.pth"
    if os.path.exists(CHECKPOINT_PATH):
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        print("Loading previous attention model...")
        
        encoder.load_state_dict(checkpoint["encoder"], strict=False)
        
        # -----------------------
        # SMART VOCAB EXPANSION LOADING
        # -----------------------
        print("Loading decoder with smart vocab expansion...")

        decoder_dict = decoder.state_dict()
        pretrained_dict = checkpoint["decoder"]

        # 1. Copy all matching layers first
        filtered_dict = {
            k: v for k, v in pretrained_dict.items()
            if k in decoder_dict and v.shape == decoder_dict[k].shape
        }

        decoder_dict.update(filtered_dict)

        # 2. Handle embedding expansion
        old_embed = pretrained_dict["embed.weight"].to(DEVICE)
        new_embed = decoder_dict["embed.weight"]

        num_old, dim = old_embed.shape
        num_new = new_embed.shape[0]

        # 3. Safety check
        if num_old > num_new:
            raise ValueError("New vocab is smaller than old vocab - cannot expand")

        # Copy old embeddings and initialize new ones
        with torch.no_grad():
            new_embed[:num_old] = old_embed
            if num_new > num_old:
                new_embed[num_old:] = torch.randn(num_new - num_old, dim).to(DEVICE) * 0.02

        decoder_dict["embed.weight"] = new_embed

        # 4. Handle FC layer expansion
        old_fc_weight = pretrained_dict["fc.weight"].to(DEVICE)
        old_fc_bias = pretrained_dict["fc.bias"].to(DEVICE)

        new_fc_weight = decoder_dict["fc.weight"]
        new_fc_bias = decoder_dict["fc.bias"]

        # Copy old weights and initialize new ones
        with torch.no_grad():
            new_fc_weight[:num_old] = old_fc_weight
            new_fc_bias[:num_old] = old_fc_bias

            if num_new > num_old:
                new_fc_weight[num_old:] = torch.randn(num_new - num_old, new_fc_weight.shape[1]).to(DEVICE) * 0.02
                new_fc_bias[num_old:] = torch.zeros(num_new - num_old).to(DEVICE)

        decoder_dict["fc.weight"] = new_fc_weight
        decoder_dict["fc.bias"] = new_fc_bias

        # Load updated weights
        decoder.load_state_dict(decoder_dict)

        print("Smart vocab expansion applied:")
        print(f"Old vocab: {num_old}, New vocab: {num_new}")
        print("Old embeddings preserved, new words initialized properly")
        print("Previous model weights loaded successfully (partial load allowed)")
    
    # Training continuation log
    print("Continuing training from previous model...")
    print(f"New vocab size: {VOCAB_SIZE}")
    print(f"Training for {EPOCHS} additional epochs")
    print("⚠️ Vocabulary expanded — embedding and output layers partially reinitialized")

    criterion = nn.CrossEntropyLoss(ignore_index=vocab["<pad>"])
    params = list(decoder.parameters()) + [p for p in encoder.parameters() if p.requires_grad]
    optimizer = optim.Adam(params, lr=5e-5)
    
    # Add learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    # Mixed precision disabled to prevent CUDA crashes
    # scaler = GradScaler()

    # Training loop
    for epoch in range(1, EPOCHS + 1):
        encoder.train()
        decoder.train()
        running_loss = 0.0

        print(f"\nStarting Epoch {epoch}...")
        for batch_idx, (images, caps) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}")):
            images, caps = images.to(DEVICE, non_blocking=True), caps.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()

            # Forward pass without mixed precision
            encoder_out = encoder(images)  # (batch, 49, 2048)
            outputs, hidden, att_weights = decoder(encoder_out, caps[:, :-1])  # predict next word

            # Loss calculation
            min_len = min(outputs.size(1), caps[:, 1:].size(1))
            outputs = outputs[:, :min_len, :]
            targets = caps[:, 1:][:, :min_len]

            loss = criterion(outputs.reshape(-1, VOCAB_SIZE), targets.reshape(-1))

            # Backward pass
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(params, 5.0)

            # Optimizer step
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch}/{EPOCHS}] | Loss: {avg_loss:.4f}")
        
        # Step scheduler with average loss
        scheduler.step(avg_loss)
        clean_memory()

    torch.save({
        "encoder": encoder.state_dict(),
        "decoder": decoder.state_dict(),
        "optimizer": optimizer.state_dict(),
        "vocab": vocab
    }, "caption_model_attention.pth")
    print("Attention model saved as caption_model_attention.pth")

if __name__ == "__main__":
    torch.multiprocessing.freeze_support()
    main()
    clean_memory()
    print("Attention model training complete!")
