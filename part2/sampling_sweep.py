"""Part IV (MSc): sweep Top-K / Top-p / temperature sampling on Part III example 3.

Loads the pretrained Part 4 checkpoint ONCE and translates the example sentence for
every combination of top-k, top-p and temperature suggested in the brief. Each
combination is re-seeded with 42 before generating, exactly like predict.py, so a
row here gives the same output as running predict.py with those flags
(predict.py additionally draws a large attention heatmap, which is skipped here).

Written with help from Claude (Anthropic).

Run from inside the part2 folder, e.g.:
    python sampling_sweep.py --checkpoint-path ../part4/nmt.model --model-config model_config_xlarge.yaml
"""

import argparse
import csv
import itertools
from collections import defaultdict
from pathlib import Path

import sentencepiece as spm
import torch

from model import GPT, GPTConfig
from vocab import Vocab

# Part III, example 3. Gold: "Zwei Jungen liegen im Gras und schauen nach oben."
SENTENCE = "Two boys are lying in the grass and are looking up."

# Value ranges suggested in the coursework brief
TOP_KS = [5, 10, 20, 30, 40, 50]
TOP_PS = [0.7, 0.8, 0.9, 0.95, 0.99]
TEMPERATURES = [0.5, 0.8, 1.0]


def translate(model, inputs, vocab, seed, max_steps, **generate_kwargs) -> str:
    """Generate one translation and turn the token ids back into text (as predict.py does)."""
    torch.manual_seed(seed)
    output = model.generate(
        input_ids=inputs, max_decoding_time_steps=max_steps, **generate_kwargs
    )
    new_ids = output.sequences[0][inputs.size(1):]
    text = "".join(vocab.src.id2word[i.item()] for i in new_ids)
    return text.replace("</s>", "").replace("▁", " ").strip()


def says_up(text: str) -> bool:
    """True if the translation says 'looking UP' ('oben') rather than 'down' ('unten')."""
    return "oben" in text and "unten" not in text


def main(args):
    vocab = Vocab.load(args.vocab_file)
    model = GPT(GPTConfig.from_yaml(args.model_config))
    model.load_state_dict(torch.load(args.checkpoint_path, map_location="cpu"))
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    model = model.to(device).eval()

    sp = spm.SentencePieceProcessor()
    sp.load(str(args.sentence_piece_model_file))
    inputs = vocab.src.to_input_tensor([sp.encode_as_pieces(args.sentence)], device=device)

    seeds = [int(s) for s in args.seeds.split(",")]
    rows = []

    with torch.inference_mode():
        greedy = translate(model, inputs, vocab, seed=42, max_steps=args.max_steps, do_sample=False)
        print(f"Source : {args.sentence}")
        print(f"Greedy : {greedy}   (says 'up': {says_up(greedy)})\n")

        for temperature, top_k, top_p in itertools.product(TEMPERATURES, TOP_KS, TOP_PS):
            for seed in seeds:
                text = translate(
                    model, inputs, vocab, seed=seed, max_steps=args.max_steps,
                    do_sample=True, temperature=temperature, top_k=top_k, top_p=top_p,
                )
                rows.append(dict(temperature=temperature, top_k=top_k, top_p=top_p,
                                 seed=seed, output=text, says_up=says_up(text)))
                print(f"T={temperature:<4} k={top_k:<3} p={top_p:<5} seed={seed:<3} "
                      f"up={str(says_up(text)):<5} | {text}")

    # Save every result so you can pick examples for your answer
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_file, "w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Summary: how sensitive is the output to each hyperparameter?
    print(f"\nSaved {len(rows)} results to {args.output_file}")
    print(f"Distinct outputs: {len({r['output'] for r in rows})} out of {len(rows)}")
    print(f"Says 'up' (error fixed): {sum(r['says_up'] for r in rows)} out of {len(rows)}")
    for name in ["temperature", "top_k", "top_p"]:
        groups = defaultdict(list)
        for r in rows:
            groups[r[name]].append(r)
        print(f"\nBy {name}:")
        for value, group in sorted(groups.items()):
            n_up = sum(r["says_up"] for r in group)
            n_distinct = len({r["output"] for r in group})
            print(f"  {name}={value:<5} says 'up' {n_up:>2}/{len(group):<3} "
                  f"distinct outputs {n_distinct}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-path", type=Path, default=Path("..", "part4", "nmt.model"))
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--vocab-file", type=Path, default=Path("vocab", "vocab.json"))
    parser.add_argument("--sentence-piece-model-file", type=Path, default=Path("vocab", "spm.model"))
    parser.add_argument("--sentence", type=str, default=SENTENCE)
    parser.add_argument("--max-steps", type=int, default=70)
    parser.add_argument(
        "--seeds", type=str, default="42",
        help="Comma-separated seeds, e.g. '42,1,2,3,4' to sample each setting several times.",
    )
    parser.add_argument("--output-file", type=Path, default=Path("outputs", "sampling_sweep.csv"))
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
