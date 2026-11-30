# Diagnostic: try every head count that divides 288 and translate with greedy decoding.
# Written with help from Claude (Anthropic).
import sentencepiece as spm
import torch
from model import GPT, GPTConfig
from vocab import Vocab

sentence = "Two boys are lying in the grass and are looking up."
vocab = Vocab.load("vocab/vocab.json")
sp = spm.SentencePieceProcessor()
sp.load("vocab/spm.model")
state_dict = torch.load("../part4/nmt.model", map_location="cpu")
inputs = vocab.src.to_input_tensor([sp.encode_as_pieces(sentence)])

for n_head in [1, 2, 3, 4, 6, 8, 9, 12, 16, 18, 24, 32]:
    config = GPTConfig.from_yaml("model_config_xlarge.yaml")
    config.n_head = n_head
    model = GPT(config)
    model.load_state_dict(state_dict)
    model.eval()
    with torch.inference_mode():
        out = model.generate(input_ids=inputs, max_decoding_time_steps=30)
    ids = out.sequences[0][inputs.size(1):]
    text = "".join(vocab.src.id2word[i.item()] for i in ids).replace("▁", " ").strip()
    print(f"n_head={n_head:<3} {text}")