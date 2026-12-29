# GPT from Scratch

A character-level generative language model built from scratch using PyTorch. The project explores the internal architecture of GPT by implementing a decoder-only Transformer, training it on the Tiny Shakespeare dataset, and generating text autoregressively.

The entire implementation is developed and trained in a Kaggle notebook without pretrained models or external LLM APIs.

![GPT implementation in Kaggle](assets/img1.webp)

## Features

- Custom character-level tokenizer and training data pipeline.
- Bigram language model as a baseline.
- Causal multi-head self-attention implemented from scratch.
- Learnable token and positional embeddings.
- Transformer blocks with feed-forward networks, residual connections and LayerNorm.
- Autoregressive text generation with temperature and top-k sampling.
- Model evaluation using validation loss and character-level perplexity.
- Model checkpoint saving and inference.

## Model Architecture

```text
Input Text
    ↓
Character Tokenizer
    ↓
Token + Positional Embeddings
    ↓
Decoder-only Transformer Blocks
    ├── Causal Multi-Head Self-Attention
    ├── Feed-Forward Network
    └── Residual Connections + LayerNorm
    ↓
Language Modeling Head
    ↓
Next-Token Prediction
    ↓
Autoregressive Text Generation
```

## Training and Evaluation

The model learns to predict the next character using cross-entropy loss and the AdamW optimizer. Training and validation loss are tracked to assess learning and generalization, while the Bigram model provides a simple comparison baseline.

![Training and validation loss curves](assets/img2.webp)

## Attention Visualization

The attention heatmap visualizes how individual characters attend to previous positions in a sequence. Causal masking prevents the model from accessing future tokens during next-token prediction.

![Causal self-attention heatmap](assets/img3.webp)

## Tech Stack

- Python
- PyTorch
- Matplotlib
- Kaggle Notebooks
- Tiny Shakespeare Dataset

## Project Structure

```text
GPT-from-Scratch/
├── assets/
│   ├── img1.webp
│   ├── img2.webp
│   └── img3.webp
├── GPT-from-Scratch.ipynb
└── README.md
```

## Run the Project

1. Open the project notebook in Kaggle.
2. Enable a GPU accelerator.
3. Execute the notebook cells sequentially to prepare the dataset, train the models, visualize attention and generate text.

<!-- Add the link to the published Kaggle notebook here. -->

## Learning Outcomes

- Understanding how GPT learns language through next-token prediction.
- Implementing the mathematical foundations of self-attention and causal masking.
- Building and training a decoder-only Transformer from randomly initialized weights.
- Evaluating language models and understanding the influence of sampling parameters on generated text.

This is a small educational language model designed to learn character-level writing patterns, rather than a general-purpose conversational assistant.

## Reference

Inspired by Andrej Karpathy's [Let's Build GPT from Scratch](https://www.youtube.com/watch?v=kCc8FmEb1nY) and the [Attention Is All You Need](https://arxiv.org/abs/1706.03762) paper.

## Author

Rutuja Darade
