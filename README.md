# Transformed-based Sentiment-Aware Music Generator

This project generates MIDI music with controllable emotional tone (positive or negative) using a GPT-2-based transformer.

The detailed documentation about the model is displayed in the paper attached to this repository.

## TL;DR

![alt text](images/model_pipeline.png)

A GPT-2-based music generation system that produces MIDI melodies conditioned on sentiment (positive/negative).

- Uses transformer architecture (GPT-2) for sequence generation
- Controls emotional tone using logistic regression
- Trained on video game MIDI dataset ([VGMIDI](https://github.com/lucasnfe/vgmidi))


## Examples of generated pieces

- Positive sentiment -> upbeat, faster tempo, faster rhythm and melody change [**Positive-sentiment piece (listen)**](https://raw.githubusercontent.com/in1ght/Transformed-based-Sentiment-Aware-Music-Generator/main/generated/PositiveSentiment.wav).

- Negative sentiment → slower, lower pitch, sad feeling [**Negative-sentiment piece (listen)**](https://raw.githubusercontent.com/in1ght/Transformed-based-Sentiment-Aware-Music-Generator/main/generated/NegativeSentiment.wav) 
  
## Novelty

Sentiment Control During the Generation Process:

**This method steers GPT-2 generated melodies toward a target sentiment.**

It is accomplished via a trained logistic regression classifier that utilizes a subset of the data. 

A small simplified version (detailed documentation is in the PDF in this repository):

$$ h_t = h_t^{(L)} + \alpha s w $$

- $w$: sentiment direction
- $s$: positive (+1) or negative (−1)
- $\alpha$: strength of control

## Motivation

Nowadays, there is a huge demand for music that can enhance specific parts of the games. For example, to emphasize the feeling of starting a new journey or, in contrast, to showcase the mourning feeling because of the death of an in-game character. To tackle this problem, generalized models have been introduced that are fully autonomous from human input. That encourages users to listen to many melodies to find one that evokes the specific emotion required for that moment. To tackle this problem, I introduce a sentiment-aware generator that takes sentiment into account, simplifying the music search required for generation.

## Set-up

To generate a piece, use the following code **after setting up an environment**:

```bash
python midi_generator.py --model trained --ch2ix trained/char2idx.json --embed 256 --layers 4 --n_heads 4 --seqinit "`n" --max_tokens 1000 --sent 1 --name generatedPiecePositive
```

This code will generate with a positive sentiment. To generate a negative, change the `sent` value from 1 to -1.

```bash
python midi_generator.py --model trained --ch2ix trained/char2idx.json --embed 256 --layers 4 --n_heads 4 --seqinit "`n" --max_tokens 1000 --sent -1 --name generatedPieceNegative
```

To train a new model, we recommend using the attached IPython notebook and running it from start to finish, following the instructions. It was designed to be instructive to use, as it was initially intended to serve as a Jupyter notebook for instructional purposes at the University.

## File Structure
```
└── music_generation/
    ├── Yoko_generator.ipynb                    # Jupyter notebook to generate a composition
    ├── report.pdf                              # Paper describing the method
    ├── environment.yaml                        # Conda environment file
    ├── README.md                               # <= You are here
    ├── LICENSE                                 # MIT License
    ├── vgmidi/                                 # VGMIDI dataset (download separately)
    ├── images/                                 # Images used in README or documentation
    │   └── model_pipeline.png                  # Pipeline diagram of the model    

    ├── generate/                               # Generated MIDI examples
    │   ├── NegativeSentiment.mid
    │   └── PositiveSentiment.mid

    ├── trained/                                # Trained models and checkpoints
    │   ├── checkpoint                          # Pointer to current checkpoint
    │   ├── classifier_ckpt.p                   # Logistic regression classifier model
    │   ├── char2idx.json                       # Character-to-index dictionary
    │   ├── sentiment_b.npy                     # Logistic regression bias
    │   ├── sentiment_w_hidden.npy              # Logistic regression weights
    │   ├── generative_ckpt_1.index
    │   ├── generative_ckpt_1.data-00000-of-00001
    │   ├── ...
    │   └── generative_ckpt_5.data-00000-of-00001

    ├── train_generative.py                     # Script to train GPT-2 generative model
    ├── train_classifier.py                     # Script to train logistic regression classifier
    ├── midi_generator.py                       # Generate MIDI with optional sentiment control
    └── midi_encoder.py                         # Encode MIDI files to text representation
```

## Conda Environment

**tsamug**
```bash
conda env create -f environment.yaml --solver=classic
conda activate tsamug
```
The virtual environment on WSL was used to enable the use of TensorFlow on a GPU. This is not a necessary step, but it is advised for a performance boost. 

## Download Data

As mentioned earlier, the dataset [VGMIDI](https://github.com/lucasnfe/vgmidi) was used, comprising piano arrangements in MIDI format from video game soundtracks. The dataset is split into two categories: 

-Manually-labeled data following Russell’s Circumplex Model of Affect (95 MIDI labeled piano pieces), characterizing emotions along valence and arousal.

-Unlabeled data that we use for generative model training (728 non-labeled pieces). Used for initial model training, which has no explicit control/knowledge over sentiment. 

We used the VGMIDI 0.1, which can be downloaded as follows:
```
wget https://github.com/lucasnfe/vgmidi/archive/0.1.zip
```
To make sure the paths will match in the rest of this tutorial. Rename the dataset directory from vgmidi-0.1 to vgmidi and make sure the vgmidi directory is inside the music-sentneuron directory.

## Data preprocessing

**Note:** The notebook assumes preprocessed data is present in the same folder.

To process the MIDI data with the model, it must first be processed in a specific way so that the MIDI data is represented by a text file. To do so, we need a specific environment set in specific libraries of a specific version; otherwise, the data will not be preprocessed correctly. 

**Required libraries versions for the data preprocessing:**

**music21**
```music21==5.7.2```

**numpy**
```numpy==1.19```

**Python**
```Python 3.7```

The code required:

```
python3.7 midi_encoder.py --path vgmidi/unlabelled/train --transp 10 --stretch 10
python3.7 midi_encoder.py --path vgmidi/unlabelled/test --transp 10 --stretch 10
```

This will create a `.txt` file for each `.mid` file in the train and test directories. In the train directory, there should be a `Tetris_EnterYourName.txt` file that starts with:
```
t_134 w_4 v_124 d_eighth_0 n_62 w_4 n_61 n_64 w_4 n_60 n_65 w_4 ...
```
Ensure that these `.txt` files exist and have the exact same structure as the example, and that they are not empty, before proceeding.

## Project Information

### Contact

For questions, please open an issue or contact `r.chervinskyy@gmail.com`

### License

This project is licensed under the MIT License.