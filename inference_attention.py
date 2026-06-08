import os
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import pandas as pd
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import evaluate

# ==============================
# Config
# ==============================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

BASE_PATH = r"C:\Users\anmol\Documents\MIC(DL)\ROCOv2-dataset"
TEST_IMG_DIR = os.path.join(BASE_PATH, "test")
TEST_CSV = os.path.join(BASE_PATH, "test_captions.csv")

CHECKPOINT_PATH = "caption_model_attention.pth"

# ==============================
# Model Classes with Attention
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
        """
        encoder_out: (batch_size, num_pixels, encoder_dim) - (batch, 49, 2048)
        decoder_hidden: (batch_size, decoder_dim)
        """
        batch_size = encoder_out.size(0)
        num_pixels = encoder_out.size(1)
        
        # Compute attention energies
        encoder_att = self.encoder_att(encoder_out)  # (batch, num_pixels, attention_dim)
        decoder_att = self.decoder_att(decoder_hidden)  # (batch, attention_dim)
        
        # Use simple broadcasting approach - more reliable
        decoder_att = decoder_att.unsqueeze(1) + encoder_att  # (batch, num_pixels, attention_dim)
        
        
        # Combine and compute attention scores
        att = self.full_att(self.relu(encoder_att + decoder_att))  # (batch, num_pixels, 1)
        att_weights = self.softmax(att.squeeze(2))  # (batch, num_pixels)
        
        # Compute context vector using element-wise multiplication and sum
        # att_weights: (batch, num_pixels), encoder_out: (batch, num_pixels, encoder_dim)
        context = (att_weights.unsqueeze(2) * encoder_out).sum(dim=1)  # (batch, encoder_dim)
        context = context.squeeze(1) if context.dim() > 2 else context  # Ensure 2D
        # print(f"Debug: Final context.shape = {context.shape}")  # Add debug for context
        
        return context, att_weights

class EncoderCNN(nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        from torchvision import models
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        modules = list(resnet.children())[:-1]
        self.resnet = nn.Sequential(*modules)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))
        self.embed = nn.Linear(2048, embed_size)

    def forward(self, images):
        features = self.resnet(images)  # (batch, 2048, 7, 7)
        features = self.adaptive_pool(features)  # (batch, 2048, 7, 7)
        features = features.permute(0, 2, 3, 1)  # (batch, 7, 7, 2048)
        features = features.view(features.size(0), -1, features.size(-1))  # (batch, 49, 2048)
        return features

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
            # Ensure both tensors are 2D for concatenation
            embeddings_t = embeddings[:, t, :]  # (batch, embed_dim)
            context_2d = context.mean(dim=1)  # (batch, encoder_dim) - average over spatial dimensions
            
            lstm_input = torch.cat([embeddings_t, context_2d], dim=1)  # (batch, embed_dim + encoder_dim)
            output, hidden = self.lstm(lstm_input.unsqueeze(1), hidden)
            output = self.fc(output.squeeze(1))
            outputs.append(output)
            
        return torch.stack(outputs, dim=1), hidden, att_weights

# ==============================
# Load Checkpoint
# ==============================
checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
vocab = checkpoint["vocab"]
vocab_size = len(vocab)

encoder = EncoderCNN(embed_size=256).to(DEVICE)
decoder = DecoderRNN(embed_size=256, hidden_size=512, vocab_size=vocab_size, attention_dim=512).to(DEVICE)

encoder.load_state_dict(checkpoint["encoder"])
decoder.load_state_dict(checkpoint["decoder"])
encoder.eval()
decoder.eval()

print("Attention model loaded successfully!")

# Reverse vocab
inv_vocab = {idx: word for word, idx in vocab.items()}

# ==============================
# Image Transform
# ==============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ==============================
# Attention Beam Search Caption Generator
# ==============================
def generate_caption(image_path, beam_width=5, max_len=50):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        encoder_out = encoder(image)

    sequences = [([vocab["<start>"]], 0.0, None)]

    min_len = 8
    temperature = 0.8

    for _ in range(max_len):
        all_candidates = []

        for seq, score, hidden in sequences:

            if seq[-1] == vocab["<end>"]:
                all_candidates.append((seq, score, hidden))
                continue

            current_word = torch.tensor([[seq[-1]]]).to(DEVICE)
            embeddings = decoder.embed(current_word)

            if hidden is None:
                h = torch.zeros(1, 1, decoder.hidden_size).to(DEVICE)
                c = torch.zeros(1, 1, decoder.hidden_size).to(DEVICE)
                hidden = (h, c)

            context, _ = decoder.attention(encoder_out, hidden[0].squeeze(0))

            lstm_input = torch.cat([embeddings.squeeze(1), context], dim=1)

            output, new_hidden = decoder.lstm(lstm_input.unsqueeze(1), hidden)
            output = decoder.fc(output.squeeze(1))

            # Temperature scaling
            output = output / temperature

            log_probs = torch.log_softmax(output, dim=1)
            topk = torch.topk(log_probs, beam_width)

            for idx, prob in zip(topk.indices[0], topk.values[0]):

                token = idx.item()

                # Prevent early <end>
                if token == vocab["<end>"] and len(seq) < min_len:
                    continue

                # Repetition penalty
                penalty = -1.2 if token in seq else 0

                # Encourage diversity
                unique_bonus = len(set(seq)) * 0.05

                candidate = (
                    seq + [token],
                    score + prob.item() + penalty + unique_bonus,
                    (new_hidden[0].clone(), new_hidden[1].clone())
                )

                all_candidates.append(candidate)

        # Length-normalized sorting
        sequences = sorted(
            all_candidates,
            key=lambda x: x[1] / ((len(x[0]) + 1) ** 0.7),
            reverse=True
        )[:beam_width]

        # Early stopping
        if all(seq[-1] == vocab["<end>"] for seq, _, _ in sequences):
            break

    best_seq = sequences[0][0]

    caption = [inv_vocab.get(idx, "<unk>") for idx in best_seq]
    caption = [w for w in caption if w not in ["<start>", "<end>", "<pad>"]]

    return " ".join(caption)

# ==============================
# Load Test Captions
# ==============================
test_df = pd.read_csv(TEST_CSV)
test_df["ID"] = test_df["ID"].astype(str) + ".jpg"

def get_true_captions(image_name):
    rows = test_df[test_df["ID"] == image_name]
    return rows["Caption"].tolist()

# ==============================
# Qualitative Evaluation
# ==============================
def evaluate_samples(num_samples=5, beam_width=5):
    samples = test_df.sample(n=num_samples, random_state=42)

    for _, row in samples.iterrows():
        img_name = row["ID"]
        img_path = os.path.join(TEST_IMG_DIR, img_name)

        generated = generate_caption(img_path, beam_width=5)
        true_caps = get_true_captions(img_name)

        print("\n============================")
        print(f"Image: {img_name}")
        print(f"Generated: {generated}")
        print("True Captions:")
        for cap in true_caps:
            print(f" - {cap}")

# ==============================
# Quantitative Evaluation
# ==============================
def evaluate_full(num_samples=None, beam_width=5):
    smooth_fn = SmoothingFunction().method1
    bertscore = evaluate.load("bertscore")

    preds, refs = [], []
    bleu_scores = []

    df = test_df if num_samples is None else test_df.sample(n=num_samples, random_state=42)

    for _, row in df.iterrows():
        img_name = row["ID"]
        img_path = os.path.join(TEST_IMG_DIR, img_name)

        pred = generate_caption(img_path, beam_width=5)
        true_list = get_true_captions(img_name)

        preds.append(pred)
        refs.append(true_list[0])

        bleu = sentence_bleu([true_list[0].split()], pred.split(), smoothing_function=smooth_fn)
        bleu_scores.append(bleu)

    print(f"\nAverage BLEU: {sum(bleu_scores)/len(bleu_scores):.4f}")

    bert_results = bertscore.compute(predictions=preds, references=refs, lang="en")
    print(f"Average BERTScore (F1): {sum(bert_results['f1'])/len(bert_results['f1']):.4f}")

# ==============================
# Run
# ==============================
if __name__ == "__main__":
    print("\nShowing qualitative samples:")
    evaluate_samples(num_samples=5, beam_width=5)

    print("\nRunning quantitative evaluation (50 samples):")
    evaluate_full(num_samples=50, beam_width=5)
