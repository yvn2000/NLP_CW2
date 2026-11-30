# Diagnostic: dev loss of the part4 checkpoint. Written with help from Claude (Anthropic).
import torch
from model import GPT, GPTConfig
from utils import batch_iter, read_corpus
from vocab import Vocab

vocab = Vocab.load("vocab/vocab.json")
model = GPT(GPTConfig.from_yaml("model_config_xlarge.yaml"))
model.load_state_dict(torch.load("../part4/nmt.model", map_location="cpu"))
model.eval()
dev = read_corpus("../multi30k_data/val.en", "../multi30k_data/val.de", "vocab/spm.model")

total, n = 0.0, 0
with torch.inference_mode():
    for src, tgt in batch_iter(dev, batch_size=64):
        inputs, targets = vocab.src.to_input_tensor(src, tgt)
        total += model(input_ids=inputs, targets=targets).loss.item()
        n += 1
print(f"Dev loss of part4 checkpoint: {total / n:.2f}")