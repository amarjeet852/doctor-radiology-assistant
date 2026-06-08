import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from dataset import CustomDataset, collate_fn

# ==============================
# Spatial Attention Module
# ==============================
class SpatialAttention(nn.Module):
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super().__init__()
        self.encoder_dim = encoder_dim
        self.decoder_dim = decoder_dim
        self.attention_dim = attention_dim
        
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
        
    def forward(self, encoder_out, decoder_hidden):
        batch_size = encoder_out.size(0)
        num_pixels = encoder_out.size(1)
        
        encoder_att = self.encoder_att(encoder_out)
        decoder_att = self.decoder_att(decoder_hidden)
        decoder_att = decoder_att.unsqueeze(1).expand_as(encoder_att)
        
        att = self.full_att(self.relu(encoder_att + decoder_att))
        att_weights = self.softmax(att.squeeze(2))
        
        context = torch.bmm(att_weights.unsqueeze(1), encoder_out)
        context = context.squeeze(1)
        
        return context, att_weights

# ==============================
# Encoder with Spatial Features
# ==============================
class EncoderCNN(nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        from torchvision import models
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        modules = list(resnet.children())[:-1]
        self.resnet = nn.Sequential(*modules)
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
        features = self.resnet(images)
        features = self.adaptive_pool(features)
        features = features.permute(0, 2, 3, 1)
        features = features.view(features.size(0), -1, features.size(-1))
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
        
        self.init_weights()
        
    def init_weights(self):
        self.embed.weight.data.uniform_(-0.1, 0.1)
        self.fc.bias.data.fill_(0)
        self.fc.weight.data.uniform_(-0.1, 0.1)
        
    def forward(self, encoder_out, captions, hidden=None):
        batch_size = captions.size(0)
        seq_len = captions.size(1)
        
        embeddings = self.embed(captions)
        
        if hidden is None:
            h0 = torch.zeros(1, batch_size, self.hidden_size).to(captions.device)
            c0 = torch.zeros(1, batch_size, self.hidden_size).to(captions.device)
            hidden = (h0, c0)
        
        outputs = []
        for t in range(seq_len):
            context, att_weights = self.attention(encoder_out, hidden[0])
            lstm_input = torch.cat([embeddings[:, t, :], context], dim=1)
            output, hidden = self.lstm(lstm_input.unsqueeze(1), hidden)
            output = self.fc(output.squeeze(1))
            outputs.append(output)
            
        return torch.stack(outputs, dim=1), hidden, att_weights

# ==============================
# Fine-tuning Setup
# ==============================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

# Load attention model checkpoint
CHECKPOINT_PATH = "caption_model_attention.pth"
checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
print("Loaded attention model checkpoint")

# Extract vocab
vocab = checkpoint["vocab"]
vocab_size = len(vocab)

# Model initialization
encoder = EncoderCNN(embed_size=256).to(DEVICE)
decoder = DecoderRNN(embed_size=256, hidden_size=512, vocab_size=vocab_size, attention_dim=512).to(DEVICE)

# Load weights
encoder.load_state_dict(checkpoint["encoder"])
decoder.load_state_dict(checkpoint["decoder"])
print("Loaded attention model weights")

# Print trainable parameters
print(f"Total encoder parameters: {sum(p.numel() for p in encoder.parameters())}")
print(f"Trainable encoder parameters: {sum(p.numel() for p in encoder.parameters() if p.requires_grad)}")
print(f"Total decoder parameters: {sum(p.numel() for p in decoder.parameters())}")

print("\n=== Trainable Encoder Parameters ===")
for name, param in encoder.named_parameters():
    if param.requires_grad:
        print(name)
print("===================================\n")

# Optimizer setup
criterion = nn.CrossEntropyLoss(ignore_index=0)

trainable_params = []
trainable_params.extend(decoder.parameters())
for param in encoder.parameters():
    if param.requires_grad:
        trainable_params.append(param)

print(f"Total trainable parameters: {sum(p.numel() for p in trainable_params)}")
optimizer = optim.Adam(trainable_params, lr=5e-5)

# Dataset setup
BASE_PATH = r"C:\Users\anmol\Documents\MIC(DL)\ROCOv2-dataset"
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

train_dataset = CustomDataset(
    img_dir=os.path.join(BASE_PATH, "train"),
    caption_file=os.path.join(BASE_PATH, "train_captions.csv"),
    vocab=vocab,
    transform=transform
)

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=32,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=0,
    pin_memory=True
)

print(f"Dataset size: {len(train_dataset)}")
print(f"Batch size: 32, Number of batches: {len(train_loader)}")

# ==============================
# Fine-tuning loop
# ==============================
num_epochs = 10
for epoch in range(num_epochs):
    encoder.train()
    decoder.train()
    total_loss = 0

    for imgs, captions in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        imgs, captions = imgs.to(DEVICE), captions.to(DEVICE)

        # Forward pass with attention
        encoder_out = encoder(imgs)
        outputs, hidden, att_weights = decoder(encoder_out, captions[:, :-1])

        # Handle sequence length mismatch
        min_len = min(outputs.size(1), captions[:, 1:].size(1))
        outputs = outputs[:, :min_len, :]
        targets = captions[:, 1:][:, :min_len]

        loss = criterion(outputs.reshape(-1, vocab_size), targets.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")

# ==============================
# Save Fine-tuned Attention Model
# ==============================
torch.save({
    "encoder": encoder.state_dict(),
    "decoder": decoder.state_dict(),
    "optimizer": optimizer.state_dict(),
    "vocab_size": vocab_size,
    "vocab": vocab
}, "caption_finetuned_attention.pth")

print("Fine-tuned attention model saved: caption_finetuned_attention.pth")
print("Attention fine-tuning completed!")
