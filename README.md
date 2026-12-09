# TransformerLab

Decoder-only Transformer architecture and optimization experiments from CS781 Assignment 3 (IIT Kanpur), by Preet Patel. Course scaffolding and LLM usage declaration are retained in the notebook. This is an academic experiment archive, not a standalone pretrained model.

## Scope

- Scratch causal decoder and BPE tokenizer
- Multi-head, grouped-query, multi-query and multi-head latent attention (MLA)
- Sinusoidal and rotary positional embeddings (RoPE), length and frequency ablations
- SGD, RMSProp, AdamW and Muon with Newton–Schulz orthogonalization
- Native PyTorch causal Transformer comparison

```mermaid
flowchart TD
 A[Tokenized corpus] --> B[Scratch causal decoder]
 B --> C[Attention variants]
 C --> D[Positional encoding experiments]
 D --> E[Optimizer comparisons]
 B --> F[Native PyTorch baseline]
 E --> G[Perplexity and timing analysis]
 F --> G
```

## Recorded results

| Attention | Parameters | Held-out PPL | Theoretical FP32 cache bytes/token |
|---|---:|---:|---:|
| MHA | 5203456 | 284.345 | 8192 |
| GQA | 4810240 | 285.850 | 2048 |
| MQA | 4744704 | 281.253 | 1024 |
| MLA | 5072384 | 282.560 | 2048 |

RoPE reduced perplexity from 329.648 to 292.811 at length 64 in the matched positional experiment. Freezing the fast frequency half increased PPL to 344.9608. Scratch attention matched PyTorch attention to 1.192e-7 maximum absolute error. In a separate CUDA timing test, scratch and built-in models took 138.55 and 121.59 ms/step respectively.

These are saved notebook observations, not independently reproduced results or general performance guarantees.

## Repository layout and reproduction

`notebook.ipynb` is the original experiment sequence with saved outputs and personal identifiers redacted. Root Python files are the final versions of notebook writefile cells. `snapshots/q1`, `snapshots/q2`, and `snapshots/q3` preserve successive attention/model implementations; MLA is in the Q2 snapshot, not the final root implementation.

Review the notebook before running. Install indicative dependencies with `pip install -r requirements.txt` in an isolated environment. The original Kaggle/course setup, common.py, download_data.py, corpus, checkpoints and autograders are required for full reproduction and are not included. Dependencies are unpinned. Source syntax was checked; training and imports were not tested.

## Attribution and sharing

CS781 course assignment, IIT Kanpur. See the notebook for original instructions, references and LLM usage declaration. Keep private unless the instructor permits publication; no license is asserted over course materials or corpus.
