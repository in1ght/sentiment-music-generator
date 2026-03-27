import os
import json
import argparse
import numpy      as np
import tensorflow as tf

import midi_encoder as me

# Transformers ## Transformers ## Transformers ## Transformers #
from transformers import GPT2Config, TFGPT2LMHeadModel
from tqdm import tqdm
from tqdm import trange
# Transformers ## Transformers ## Transformers ## Transformers #

# Directory where the checkpoints will be saved
TRAIN_DIR = "./trained"
os.makedirs(TRAIN_DIR, exist_ok=True)

def generative_loss(labels, logits):
    return tf.keras.losses.sparse_categorical_crossentropy(labels,logits,from_logits=True)

def build_generative_model(vocab_size, embed_dim, n_layers, n_heads, dropout):
    # GPT Transformer for symbolic music
    config = GPT2Config( vocab_size=vocab_size,n_positions=2048,
        n_ctx=2048, n_embd=embed_dim, n_layer=n_layers, n_head=n_heads,
        resid_pdrop=dropout, embd_pdrop=dropout, attn_pdrop=dropout)
    return TFGPT2LMHeadModel(config)

def build_char2idx(train_vocab, test_vocab, phrases_vocab):
    if phrases_vocab:
        vocab = list(train_vocab | test_vocab | phrases_vocab)
    else:
        vocab = list(train_vocab | test_vocab)
    # Special tokens <UNK> - althought I try not to use them later not to
    # overcomplicate the model with additional checks
    vocab.extend(["<UNK>"])
    vocab = sorted(set(vocab))
    char2idx = {char: i for i, char in enumerate(vocab)}
    with open(os.path.join(TRAIN_DIR, "char2idx.json"),"w") as f:
        json.dump(char2idx, f)
    return char2idx, len(vocab)

def build_dataset(text, char2idx, seq_length, batch_size, buffer_size=10000):
    text_as_int = np.array([char2idx[c] for c in text.split(" ")])
    char_dataset = tf.data.Dataset.from_tensor_slices(text_as_int)

    sequences = char_dataset.batch(seq_length+1, drop_remainder=True)

    dataset = sequences.map(__split_input_target)
    dataset = dataset.shuffle(buffer_size).batch(batch_size, drop_remainder=True)

    return dataset

def train_generative_model(model,train_dataset,test_dataset, epochs,learning_rate,patience=2):
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    @tf.function
    def train_step(x, y):
        with tf.GradientTape() as tape:
            outputs = model(x, training=True)  # no attention_mask
            loss_per_token = generative_loss(y, outputs.logits)
            loss = tf.reduce_mean(loss_per_token)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    @tf.function
    def eval_step(x, y):
        outputs = model(x, training=False)
        loss_per_token = generative_loss(y, outputs.logits)
        loss = tf.reduce_mean(loss_per_token)
        return loss

    best_val_loss = tf.constant(float("inf"))
    no_improve_epochs = 0

    for epoch in range(epochs):
        tbar = tqdm(train_dataset, desc=f"Epoch {epoch+1}/{epochs}", leave=False)
        train_losses = []
        for x, y in tbar:
            loss = train_step(x, y)
            train_losses.append(loss)
        val_losses = []
        for x_val, y_val in test_dataset:
            val_loss = eval_step(x_val, y_val)
            val_losses.append(val_loss)
        avg_val_loss = tf.reduce_mean(val_losses)
        tbar.set_postfix(val_loss=float(avg_val_loss))
        print( f"Epoch {epoch+1}/{epochs} | "
            f"val loss:\t{avg_val_loss:.4f} | "
            f"train loss:\t{tf.reduce_mean(train_losses):.4f}")
        # Earl stopping triggers?
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= patience:
                print(f"early stopping triggered on epoch number {epoch+1}")
                break
        model.save_weights(os.path.join(TRAIN_DIR, f"generative_ckpt_{epoch+1}"))


def __split_input_target(chunk):
    return chunk[:-1], chunk[1:]

if __name__ == "__main__":

    # Parse arguments
    parser = argparse.ArgumentParser(description='train_generative.py')
    parser.add_argument('--train', type=str, required=True, help="Train dataset.")
    parser.add_argument('--test' , type=str, required=True, help="Test dataset.")
    parser.add_argument('--model', type=str, required=False, help="Checkpoint dir.")
    parser.add_argument('--embed', type=int, default=256, help="Embedding size.")
    parser.add_argument('--layers', type=int, default=2, help="Transformers layers.")
    parser.add_argument('--batch', type=int, default=64, help="Batch size.")
    parser.add_argument('--epochs', type=int, default=10, help="Epochs.")
    parser.add_argument('--seqlen', type=int, default=100, help="Sequence lenght.")
    parser.add_argument('--lrate', type=float, default=0.0001, help="Learning rate.")
    parser.add_argument('--drop', type=float, default=0.0, help="Dropout.")
    parser.add_argument('--n_heads', type=int, default=4)
    opt = parser.parse_args()

    # Load data
    train_text, train_vocab = me.load(opt.train)
    test_text, test_vocab = me.load(opt.test)

    # Vocab
    char2idx, vocab_size = build_char2idx(train_vocab, test_vocab)


    # Dataset
    train_dataset = build_dataset(
        train_text, char2idx, opt.seqlen, opt.batch
    )
    test_dataset = build_dataset(
        test_text, char2idx, opt.seqlen, opt.batch
    )

    # Model
    model = build_generative_model(
        vocab_size, opt.embed, opt.layers, opt.n_heads, opt.drop
    )

    if opt.model:
        print("Loading weights")
        model.load_weights(tf.train.latest_checkpoint(opt.model))

    # Train
    # pad_id = char2idx["<PAD>"]
    train_generative_model(model, train_dataset, test_dataset,opt.epochs, opt.lrate)
