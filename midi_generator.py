import os
import json
import argparse
import numpy as np
import tensorflow as tf
import midi_encoder as me

# Transformers ## Transformers ## Transformers ## Transformers #
from transformers import GPT2Config, TFGPT2LMHeadModel
from tqdm import tqdm
# Transformers ## Transformers ## Transformers ## Transformers #

from train_generative import build_generative_model


GENERATED_DIR = './generated'
os.makedirs(GENERATED_DIR, exist_ok=True)


def load_sentiment_steering(model, trained_dir="./trained"):
    # Loads sentiment direction w  and converts it
    # -> then returns (w_hidden, w_vocab) as tf tensor
    w_path = os.path.join(trained_dir, "sentiment_direction_w.npy")
    # (D)
    w_hidden = np.load(w_path).astype(np.float32)  
    # GPT2 LM head: logits = h @ W^T (+ b)
    # w_vocab = w_hidden @ W^T
    # (vocab, D)
    W = model.get_output_embeddings().weight  
    # In TF, weight might be a tf.Variable; ensure tensor
    # (vocab, D)
    W = tf.convert_to_tensor(W)      
    # (D)
    w_hidden_tf = tf.convert_to_tensor(w_hidden)
    # (vocab)  == W @ w_hidden    
    w_vocab = tf.linalg.matvec(W, w_hidden_tf)
    return w_hidden_tf, w_vocab

def sample_next(logits, k=5, temperature=1.0):
    # logits are tokens to predict
    logits = logits / temperature  # temperature = 1
    values, indices = tf.math.top_k(logits, k=k)
    probs = tf.nn.softmax(values)
    idx = tf.random.categorical(tf.math.log([probs]), 1)[0,0]
    return int(indices[idx])


def _get_gpt2_projection(model):
    # checks
    _ = model(tf.constant([[0]], dtype=tf.int32), training=False)
    E = None
    # look for token embedding variable by name
    for v in model.weights:
        name = v.name.lower()
        if ("wte" in name or "word_embeddings" in name) and ("embedding" in name):
            # (V, D)
            E = v
            break
    if E is None:
        # Broader fallback: first 2D weight with vocab_size in one dim
        V = model.config.vocab_size
        for v in model.weights:
            if len(v.shape) == 2 and (v.shape[0] == V or v.shape[1] == V):
                E = v
                break
    if E is None:
        raise AttributeError
    E = tf.convert_to_tensor(E)
    # If not (V, D) ->
    if E.shape[0] != model.config.vocab_size:
        # (V, D)
        E = tf.transpose(E)
    # (D, V) (transposed E)
    W = tf.transpose(E)  
    b = tf.zeros((model.config.vocab_size,), dtype=W.dtype)
    return W, b




def load_sentiment_w_hidden(trained_dir="./trained", filename="sentiment_w_hidden.npy"):
    w_path = os.path.join(trained_dir, filename)
    # (D)
    w_hidden = tf.constant(np.load(w_path).astype(np.float32)) 
    return w_hidden


def generate_midi(model,char2idx,idx2char, init_text="\n", end_token="\n",
    max_tokens=3_000,k=10, sentiment=None, alpha=0.05,trained_dir="./trained",
    w_filename="sentiment_w_hidden.npy", steer_layer_idx=-3, banned_tokens=("<UNK>",)):
    # Add extremely long waits as banned tokens
    # it is a lazy fix, otherwise we would need to do it in preprocessing
    # which we did not chnge as it requires hthe creation of virtual enironment
    # on wsl with music21 5.6 and python3.7 to properly preprocess data
    V = model.config.vocab_size
    banned_tokens = list(banned_tokens)  # to list if was a tuple
    banned_tokens += [f"w_{i}" for i in range(10, 121) if f"w_{i}" in char2idx]
    banned_tokens = tuple(banned_tokens)
    # allow only ids whose strings ares NOT banned
    valid_id_list = [i for i, tok in idx2char.items() if tok not in set(banned_tokens)]
    valid_ids = tf.constant(sorted(valid_id_list), dtype=tf.int32)
    allowed = tf.reduce_sum(tf.one_hot(valid_ids, depth=V, dtype=tf.float32), axis=0) > 0  # (V,)

    init_tokens = [tok for tok in init_text.split(" ") if tok and tok in char2idx]
    input_ids = [char2idx[tok] for tok in init_tokens] or [0]
    input_ids = tf.expand_dims(input_ids, axis=0)

    w_hidden = None
    if sentiment is not None:
        w_hidden = load_sentiment_w_hidden(trained_dir=trained_dir, filename=w_filename)

    W, b = _get_gpt2_projection(model)

    generated = []
    max_ctx = model.config.n_positions

    for num in tqdm(range(max_tokens), desc="Generating"):
        outputs = model(input_ids, training=False, output_hidden_states=True, return_dict=True)
        # (1, D)
        h_last = outputs.hidden_states[steer_layer_idx][:, -1, :]  
        # if sentiment is not none - we add it via + alpha*s*w
        if sentiment is not None:
            h_last = h_last + (float(sentiment) * alpha) * tf.cast(w_hidden[None, :], h_last.dtype)
            # (1, V)
        logits = tf.matmul(h_last, W) + b[None, :]  
        # mask disallowed ids
        logits_1d = logits[0]
        logits_1d = tf.where(allowed, logits_1d, tf.constant(-1e9, dtype=logits_1d.dtype))
        logits = tf.expand_dims(logits_1d, axis=0)
        # next id sampled
        next_id = int(sample_next(logits[0], k))
        next_token = idx2char[next_id]
        generated.append(next_token)
        # eraly stoppinf (if "\n" currently)
        if next_token == end_token:
            print(f"Stopped early, generated {num} tokens")
            break
        input_ids = tf.concat([input_ids, [[next_id]]], axis=1)
        if input_ids.shape[1] > max_ctx:
            input_ids = input_ids[:, -max_ctx:]
    return init_text + " " + " ".join(generated)








if __name__ == "__main__":

    # Parse arguments
    parser = argparse.ArgumentParser(description='midi_generator.py')
    parser.add_argument('--model', type=str, default="trained", help="Checkpoint dir.")
    parser.add_argument('--ch2ix', type=str, default="trained/char2idx.json", help="JSON file with char2idx encoding.")
    parser.add_argument('--embed', type=int, default=256, help="Embedding size.")
    parser.add_argument('--layers', type=int, default=4, help="Transformer layers.")
    parser.add_argument('--n_heads', type=int, default=4, help="Transformer heads.")
    parser.add_argument('--seqinit', type=str, default="\n", help="Sequence init.")
    parser.add_argument('--max_tokens', type=int, default=2000, help="Max tokens.")
    parser.add_argument('--sent', type=int, default=None, help="Optional sentiment: 1=pos, -1=neg")
    parser.add_argument('--name', type=str, default="generatedTest", help="Composition name (to save it)")
    opt = parser.parse_args()

    # Load char2idx and idx2char
    with open(opt.ch2ix) as f:
        char2idx = json.load(f)
    idx2char = {idx:char for char,idx in char2idx.items()}

    # Calculate vocab_size from char2idx dict
    vocab_size = len(char2idx)

    model = build_generative_model(
        vocab_size=vocab_size,
        embed_dim=opt.embed,
        n_layers=opt.layers,
        n_heads=opt.n_heads,
        dropout=0.0
    )
    model.load_weights(tf.train.latest_checkpoint(opt.model))


    # Generate MIDI text
    # midi_txt = generate_midi(model, char2idx, idx2char, init_text="\n", end_token="\n", max_tokens=10_000, k=10,sentiment=opt.sent)
    # midi_txt = generate_midi(
    #     model, char2idx, idx2char,
    #     init_text="\n",
    #     end_token="\n",
    #     max_tokens=opt.max_tokens,
    #     k=8,
    #     sentiment=opt.sent,
    #     alpha=1.0,
    #     trained_dir="./trained",
    #     w_filename="sentiment_w_hidden.npy",
    #     steer_layer_idx = -1
    # )
    midi_txt = generate_midi(model, 
                             char2idx, 
                             idx2char, 
                             max_tokens=opt.max_tokens, 
                             k=10,
                             sentiment=opt.sent, 
                             steer_layer_idx=-1
                            )
    print(midi_txt)

    me.write(midi_txt, os.path.join(GENERATED_DIR, f"{opt.name}.mid"))