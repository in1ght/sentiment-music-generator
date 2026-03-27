import os
import csv
import json
import pickle
import argparse
import numpy as np
import tensorflow as tf
import midi_encoder as me
from tqdm import tqdm

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from train_generative import build_generative_model
from sklearn.linear_model import LogisticRegression


# Transformers ## Transformers ## Transformers ## Transformers #
from transformers import GPT2Config, TFGPT2LMHeadModel
# Transformers ## Transformers ## Transformers ## Transformers #

# Directory where trained model will be saved
TRAIN_DIR = "./trained"

def preprocess_sentence(text, front_pad='\n ', end_pad=''):
    text = text.replace('\n', ' ').strip()
    text = front_pad+text+end_pad
    return text

def encode_sentence(model, text, char2idx, layer_idx=-1, pool="last"):
    text = preprocess_sentence(text)
    # drop unknown tokens - we decided on using no <UNK> tokens
    tokens = [char2idx[c] for c in text.split(" ") if c in char2idx]
    if len(tokens) == 0:
        tokens = [0]
    #(1,T)
    input_eval = tf.expand_dims(tokens, 0)
    outputs = model( input_eval, training=False, output_hidden_states=True,return_dict=True)
    # 1,T,D)
    h = outputs.hidden_states[layer_idx]  
    #(1,D)
    if pool == "mean":
        emb = tf.reduce_mean(h, axis=1)   
    else:
        emb = h[:,-1,:] ## (1, D)                
    return emb.numpy().squeeze(0) # (D)



def build_dataset_clsf(datapath, generative_model, char2idx, layer_idx=-1,pool="last",cache_tag=None):
    xs, ys = [], []
    data_dir = os.path.dirname(datapath)
    # if not provided -> we make a cache tag that changes when we change anthd
    if cache_tag is None:
        # use config if available -> it keeps cache stable per model
        try:
            cfg = generative_model.config
            cache_tag = f".hs{cfg.n_embd}.L{cfg.n_layer}.H{cfg.n_head}.layer{layer_idx}.pool{pool}"
        except Exception:
            # exception -> no notifications, warning?
            cache_tag = f".layer{layer_idx}.pool{pool}"
    with open(datapath, "r") as csv_file:
        data=csv.DictReader(csv_file)
        for row in tqdm(data, desc="Encoding dataset"):
            label = int(row["label"])
            filepath = row["filepath"]
            phrase_path = os.path.join(data_dir, filepath) +".mid"
            encoded_path =os.path.join(data_dir, filepath) +cache_tag +".npy"
            if os.path.isfile(encoded_path):
                encoding = np.load(encoded_path)
            else:
                text, _ =me.load(phrase_path, transpose_range=1,stretching_range=1)
                encoding = encode_sentence(generative_model,text,char2idx,layer_idx=layer_idx,pool=pool)
                np.save(encoded_path, encoding)
            xs.append(encoding)
            ys.append(label)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys)

def train_classifier_model( train_dataset, test_dataset, C=2**np.arange(-8, 1).astype(float), penalties=("l1", "l2"),seed=42):
    trX, trY = train_dataset
    teX, teY = test_dataset
    # -1/+1 -> 0/1 for metrics
    trY01 = (trY > 0).astype(int)
    teY01 = (teY > 0).astype(int)
    best = {
        "score": -np.inf,
        "C": None,
        "penalty": None,
        "model": None,}
    # hyperparameter search over 1 - penalty, 2 - C
    for penalty in penalties:
        solver = "liblinear"
        for i, c in enumerate(tqdm(C, desc=f"Search {penalty}", leave=False)):
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(
                    C=float(c), penalty=penalty,
                    solver=solver, class_weight="balanced",
                    random_state=seed + i,max_iter=3000))])
            model.fit(trX, trY01)
            probs = model.predict_proba(teX)[:, 1]
            bal_acc = balanced_accuracy_score(teY01, (probs >= 0.5).astype(int))
            auc = roc_auc_score(teY01, probs)
            # selection criterion -> roc_auc_score 
            score = auc
            if score > best["score"]:
                best.update({"score": score,"C": c, "penalty": penalty, "model": model})
    sent_classifier = best["model"]
    # final evaluation
    probs = sent_classifier.predict_proba(teX)[:, 1]
    preds =(probs >=0.5).astype(int)
    # times 100 for printing out, no other reason
    acc = sent_classifier.score(teX, teY01) *100.0
    bal_acc = balanced_accuracy_score(teY01, preds) *100.0
    auc = roc_auc_score(teY01, probs) *100.0
    print(f"Best penalty={best['penalty']} C={best['C']} | "
          f"Acc={acc:.2f}% BalAcc={bal_acc:.2f}% AUC={auc:.2f}%")
    with open(os.path.join(TRAIN_DIR, "classifier_ckpt.p"), "wb") as f:
        pickle.dump(sent_classifier, f)
    # save steering direction of lr for further use as np
    lr = sent_classifier.named_steps["lr"]
    w_hidden = lr.coef_.squeeze(0).astype(np.float32)
    b = float(lr.intercept_.squeeze())
    np.save(os.path.join(TRAIN_DIR,"sentiment_w_hidden.npy"),w_hidden)
    np.save(os.path.join(TRAIN_DIR,"sentiment_b.npy"), np.array([b],dtype=np.float32))
    # We will then use exactl this np
    return acc, bal_acc, auc, best["penalty"], best["C"]

if __name__ == "__main__":

    # Parse arguments
    parser = argparse.ArgumentParser(description='train_classifier.py')
    parser.add_argument('--train', type=str, required=True, help="Train dataset.")
    parser.add_argument('--test' , type=str, required=True, help="Test dataset.")
    parser.add_argument('--model', type=str, required=True, help="Checkpoint dir.")
    parser.add_argument('--ch2ix', type=str, required=True, help="JSON file with char2idx encoding.")
    parser.add_argument('--embed', type=int, required=True, help="Embedding size.")
    parser.add_argument('--layers', type=int, required=True, help="LSTM layers.")
    opt = parser.parse_args()

    # Load char2idx dict from json file
    with open(opt.ch2ix) as f:
        char2idx = json.load(f)

    # Calculate vocab_size from char2idx dict
    vocab_size = len(char2idx)

    # Rebuild generative model from checkpoint
    generative_model = build_generative_model(
        vocab_size=vocab_size,
        embed_dim=opt.embed,
        n_layers=opt.layers,
        n_heads=4,
        dropout=0.0
    )
    generative_model.load_weights(tf.train.latest_checkpoint(opt.model))

    # Build dataset from encoded labelled midis
    train_dataset = build_dataset_clsf(opt.train, generative_model, char2idx)
    test_dataset  = build_dataset_clsf(opt.test, generative_model, char2idx)

    # Train model
    acc = train_classifier_model(train_dataset, test_dataset)
    print("Test Accuracy:", acc)
