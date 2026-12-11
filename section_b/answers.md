# Section B answers

Model in the question: hidden size d = 2048, 28 layers, 16 query heads, 8 key/value heads, head size 128, MLP size 6,144, LoRA rank r = 16, alpha = 32. LoRA is applied to q, k, v, o, gate, up and down, with no biases. These dimensions are the same as Qwen3-1.7B, the model fine-tuned in this section, so the answer to Q1 can be checked against the output of `print_trainable_parameters()` in `train.py`.

## Q1. Trainable LoRA parameters

A LoRA adapter on a linear layer with input size `d_in` and output size `d_out` adds two matrices, A of shape (r, d_in) and B of shape (d_out, r). Its parameter count is therefore r(d_in + d_out).

The projection sizes follow from the head counts. The query projection outputs 16 × 128 = 2,048 values. The key and value projections each output 8 × 128 = 1,024 values, because grouped-query attention uses fewer key/value heads. The output projection maps 16 × 128 = 2,048 back to 2,048.

| Module | d_in | d_out | r(d_in + d_out) |
|---|---|---|---|
| q_proj | 2,048 | 2,048 | 16 × 4,096 = 65,536 |
| k_proj | 2,048 | 1,024 | 16 × 3,072 = 49,152 |
| v_proj | 2,048 | 1,024 | 16 × 3,072 = 49,152 |
| o_proj | 2,048 | 2,048 | 16 × 4,096 = 65,536 |
| gate_proj | 2,048 | 6,144 | 16 × 8,192 = 131,072 |
| up_proj | 2,048 | 6,144 | 16 × 8,192 = 131,072 |
| down_proj | 6,144 | 2,048 | 16 × 8,192 = 131,072 |
| **Per layer** | | | **622,592** |

Total over 28 layers: 622,592 × 28 = **17,432,576** trainable parameters, about 17.4 M. This is roughly 1% of the 1.7 B parameters in the base model.

## Q2. Scaling factors

The LoRA update is ΔW = s · B A.

- Standard LoRA: s = alpha / r = 32 / 16 = **2**.
- rsLoRA: s = alpha / √r = 32 / √16 = 32 / 4 = **8**.

With standard scaling, the size of the update shrinks as r grows when alpha is held fixed, so larger ranks learn slowly. rsLoRA divides by √r instead, which keeps the update's magnitude stable across ranks (Kalajdzievski, 2023). At r = 16 the rsLoRA factor is four times the standard one, so a learning rate tuned for standard LoRA would have to be reduced if rsLoRA were switched on.

## Q3. Why scores are divided by √d_k

Assume the entries of q and k are independent, with mean 0 and variance 1. The dot product is q·k = Σ_{i=1}^{d_k} q_i k_i. Each term q_i k_i has mean 0 and variance E[q_i²]E[k_i²] = 1. The terms are independent, so their variances add:

Var(q·k) = d_k, and the standard deviation is √d_k.

For d_k = 128 the standard deviation is √128 ≈ **11.31**.

Scores with a spread of about 11 push softmax into saturation. One key then takes almost all the weight, and the gradients through softmax become very small for every other key. Dividing by √d_k brings the standard deviation of the scores back to 1 whatever the head size, so the softmax stays in a range where it still trains well.

## Q4. Zero initialisation of B, and merge_and_unload()

B is set to zero and A is initialised randomly (Kaiming-uniform in PEFT). The product B A is therefore zero at step 0, and the adapted model computes exactly the same function as the pre-trained model. Training starts from the base model's behaviour, and no random noise is added to its outputs. Only one of the two matrices can be zero. If both were zero, the gradient with respect to each would also be zero (∂L/∂B depends on A, and ∂L/∂A depends on B), and the adapter would never move. With A random and B zero, the gradient for B is non-zero at the first step and ΔW grows from zero.

`merge_and_unload()` folds each adapter into its base weight, W ← W + (alpha/r) · B A. It then removes the LoRA modules and returns a plain model with the original architecture. The merged model has no extra matrix multiplications at inference and can be saved or served as an ordinary checkpoint. The trade-off is that the adapter can no longer be switched off or swapped. Merging into a quantised (4-bit) base also requires dequantising first, and it can add a small rounding error. `predict.py` merges the adapter after loading for exactly this reason, which makes generation faster.
