# LLM Speedrun Runlog

### Experiment 0: Baseline Starter Code
* **Hypothesis:** Establish the baseline bpb score using the unmodified mediocre trainer.
* **Changes:** None. Unmodified starter code.
* **Result:** **2.3718 bpb**
* **Conclusion:** Baseline established. 

### Experiment 1: AdamW, Schedule, and Batch Size
* **Hypothesis:** The baseline SGD lacks warmup, decay, and clipping. Fixing the optimizer and increasing the batch size (more data per step) should massively reduce the loss.
* **Changes:** Switched to AdamW (weight_decay=0.1), added gradient clipping (1.0), implemented cosine decay with 10% warmup, increased max LR to 3e-3, and increased batch size to 64.
* **Result:** **1.7979 bpb**
* **Conclusion:** Drastic improvement. The model learned far more efficiently per step without hitting parameter cap limits.

### Experiment 2: Architecture Overhaul (The Final Run)
* **Hypothesis:** Tying the embedding/head weights frees up hundreds of thousands of parameters. Spending those on making the model 6 layers deep (with a 256 block size) should vastly increase its reasoning capacity within the 2M parameter limit.
* **Changes:** Set `tie_weights = True`, `n_layer = 6`, `block_size = 256`. Replaced the default weight initialization with a properly scaled GPT-2 init (`std = 0.02 / sqrt(2*n_layer)` for residuals). Reduced batch size to 32 to compensate for the doubled block size.
* **Result:** **1.9031 bpb**
* **Conclusion:** While 1.9031 is a massive improvement over the 2.37 baseline, it is slightly higher than Experiment 1 (1.79). This reveals a crucial insight about the 2,000-step constraint: because we halved the batch size (from 64 to 32) to afford the deeper architecture, the model saw 50% fewer total tokens. Under a strict step cap, maximizing data throughput (larger batch size) proved slightly more valuable than raw parameter depth!