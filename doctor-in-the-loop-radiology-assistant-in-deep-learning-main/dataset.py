import os
import torch
from torch.utils.data import Dataset
import pandas as pd
from PIL import Image

class CustomDataset(Dataset):
    def __init__(self, img_dir, caption_file, vocab, transform=None):
        self.img_dir = img_dir
        self.captions = pd.read_csv(caption_file)
        self.vocab = vocab
        self.transform = transform

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        img_name = os.path.join(self.img_dir, str(self.captions.iloc[idx, 0]) + ".jpg")
        image = Image.open(img_name).convert("RGB")
        caption = self.captions.iloc[idx, 1]

        if self.transform:
            image = self.transform(image)

        # Convert words to indices
        caption_tensor = torch.tensor(
            [self.vocab.get(token, self.vocab["<unk>"]) for token in caption.split()]
        )
        return image, caption_tensor


def collate_fn(batch):
    images, captions = zip(*batch)
    images = torch.stack(images, 0)
    captions = torch.nn.utils.rnn.pad_sequence(
        captions, batch_first=True, padding_value=0  # assumes <pad>=0
    )
    return images, captions
