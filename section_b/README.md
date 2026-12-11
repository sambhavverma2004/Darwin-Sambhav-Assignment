# Section B: Hinglish order-complaint extraction with LoRA

Sambhav Verma, 23AI045

The task is to turn a customer message (English or Hinglish, 30 to 120 words) into JSON with `intent`, `sentiment`, `order_id`, `product_name`, `city` and `amount_inr`, using null for any field the message does not state. The base model is **Qwen3-1.7B**, fine-tuned with LoRA (r = 16, alpha = 32, all attention and MLP projections) in fp16 on a free Colab T4.

Hugging Face adapter: **https://huggingface.co/samhustler/qwen3-1.7b-hinglish-order-extract-lora**

## Install

Python 3.11. On Colab, torch comes preinstalled.

```bash
pip install -r requirements.txt
```

## Files

| File | Purpose |
|---|---|
| `data/train.jsonl`, `val.jsonl`, `test.jsonl` | 1,500 / 200 / 200 rows, `{"id", "input", "output"}` |
| `data/hard_test.jsonl` | 40 rows written and labelled by hand, outside the template distribution |
| `gen_data.py` | Generator for the dataset (`python gen_data.py --out data`) |
| `common.py` | Prompt, JSON parsing and output normalisation, shared by all scripts |
| `train.py` | LoRA fine-tuning, loss curve, optional push to the Hugging Face Hub |
| `predict.py` | `python predict.py --model-dir <folder or HF repo> --input test.jsonl --output preds.jsonl` |
| `evaluate.py` | Valid-JSON share, field F1, exact match, per-field accuracy, error listing |
| `colab_train.ipynb` | The full T4 run: base eval, training, push, eval of the model loaded back from HF |
| `scratch.py`, `test_scratch.py` | Masked scaled dot-product attention from scratch, with tests |
| `answers.md` | Q1–Q4 with working |
| `results/` | `metrics.json` (all four evaluations) and `loss_curve.png` from the Colab run |

## How the data was made

The data is synthetic and built from templates, with no LLM involved. Each row's labels are drawn first: intent uniformly over the 8 labels; sentiment from intent-dependent weights; and order id, product, city and amount each present with probability 0.75, 0.75, 0.6 and 0.55. The message is then assembled from slot-filled pieces in English or Hinglish (40% Hinglish): an optional greeting, a complaint sentence for the intent, sentences for each present field in random order, filler sentences until a random target length between 30 and 120 words, and a closing sentence that carries the sentiment. A null field is never mentioned, so every label is grounded in the text by construction. Order ids take 6 formats (`ORD123`, `ORD-123`, `#123`, `OD123`, `SM-123`, bare digits); a leading `#` is dropped in the label. Amounts appear in 6 formats (`Rs 450`, `Rs. 450`, `₹450`, `₹ 450`, `450 rupees`, `INR 450`). Train, validation and test come from different random seeds, and no message text appears in more than one split.

Checks. An automatic check over all 1,900 rows confirms that every non-null string label appears verbatim in its message, every non-null amount appears as a number in the text, no row without an amount label mentions a currency, and all lengths fall within 30 to 120 words. 100 random rows were also read by hand (ids in `data/manual_check_ids.json`). In those 100 rows no label disagreed with the text. The reading did find these weaknesses, which limit how far the test scores carry over to real messages:

- Some amounts are unrealistic for groceries (for example ₹19,870 for one dishwash gel), because amounts are drawn independently of the product.
- When no product is named, a generic phrase is used, which sometimes gives broken grammar ("my items was missing", "jo order kiya tha ka payment").
- Filler sentences are not always relevant to the intent (for example "I already shared photos" in a payment message).
- About 10% of complaints end with a polite thank-you and are labelled positive. This label is debatable, since the message is still a complaint.
- Bare-digit order ids can look like amounts. The model has to use the surrounding words ("order", "Rs") to tell them apart.

The templates and vocabulary are also limited (50 products, 25 cities, about 3 to 4 complaint patterns per intent per language). A high score on this test set therefore measures fit to this generator more than robustness. Messages with typos, Devanagari script or more than one complaint are the obvious next test.

## How the models were tested

Both models use the same prompt (`common.SYSTEM`, a system message that lists the fields and labels), the Qwen3 chat template with thinking switched off, and greedy decoding with at most 128 new tokens. `predict.py` parses the first JSON object in the reply, coerces it into the schema and writes one line per input row in the same order. A row that cannot be parsed is written with all fields null. `predict.py` also writes a sidecar file, `<output>.raw.jsonl`, with the raw text, which `evaluate.py` uses for the valid-JSON share.

- **Valid JSON**: the reply parses as a JSON object with all 6 keys.
- **Field F1**: micro F1 over the 6 fields. A correct non-null prediction is a true positive. A wrong non-null prediction is a false positive, and also a false negative if the gold value is non-null. A null prediction for a non-null gold value is a false negative. Correct nulls are not counted. Strings are compared after lower-casing and collapsing spaces. Amounts are compared as numbers.
- **Exact match**: all 6 fields equal.

The fine-tuned model was tested by loading it **from the Hugging Face repo**, which is the same command the graders will use. `predict.py` sees `adapter_config.json` in the repo, loads the base model named in it, attaches the adapter and merges it.

```bash
# base model, no fine-tuning
python predict.py --model-dir Qwen/Qwen3-1.7B --input data/test.jsonl --output results/base_preds.jsonl
python evaluate.py --gold data/test.jsonl --pred results/base_preds.jsonl --name base

# fine-tune (fp16, T4) and push the adapter
HF_TOKEN=... python train.py --model Qwen/Qwen3-1.7B --train data/train.jsonl --val data/val.jsonl --out lora-out --push-to samhustler/qwen3-1.7b-hinglish-order-extract-lora

# fine-tuned model, loaded from the Hub
python predict.py --model-dir samhustler/qwen3-1.7b-hinglish-order-extract-lora --input data/test.jsonl --output results/ft_preds.jsonl
python evaluate.py --gold data/test.jsonl --pred results/ft_preds.jsonl --name finetuned --errors 8

# from-scratch attention tests
python -m pytest -q test_scratch.py
```

Training settings: 2 epochs, learning rate 2e-4 with cosine decay and 10 warm-up steps, batch 8 × gradient accumulation 2, maximum length 384, LoRA dropout 0.05, seed 42. The loss is computed only on the answer tokens. Base weights are in fp16 and the LoRA weights in fp32 under fp16 autocast, because the T4 has no bf16. This gives 17,432,576 trainable parameters, as worked out in answers.md Q1.

## Results (test set, 200 rows)

Both models use the same prompt and greedy decoding. The fine-tuned model was loaded from the Hugging Face repo, not from a local folder.

**Template test set (200 rows, same generator as training)**

| Model | Valid JSON | Field F1 | Exact match | intent | sentiment | order_id | product | city | amount |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B base | 1.00 | 0.796 | 0.280 | 0.745 | 0.59 | 0.98 | 0.78 | 0.94 | 0.87 |
| + LoRA (this work) | 1.00 | 1.000 | 1.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

**Hard test set (40 rows written by hand, `data/hard_test.jsonl`)**

| Model | Valid JSON | Field F1 | Exact match | intent | sentiment | order_id | product | city | amount |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B base | 1.00 | 0.845 | 0.425 | 0.90 | 0.75 | 0.975 | 0.75 | 0.95 | 0.85 |
| + LoRA (this work) | 1.00 | 0.846 | 0.425 | 0.90 | 0.65 | 0.975 | 0.775 | 0.975 | 0.95 |

The perfect score on the template test set should not be read as solving the task. The training and validation loss fall to almost zero by step 50 of 188 (`results/loss_curve.png`), so the model learned the generator's templates quickly. The test set comes from the same templates with a different seed, so it measures fit to the generator. To check how the model handles messages it has not seen in this form, I wrote 40 messages by hand. They contain typos, Devanagari script, products and cities absent from training, amounts written with commas (₹1,249), neighbourhood names next to city names, and numbers that are not amounts ("12 trays", "2 ghante"). On these, fine-tuning gives no gain in field F1 (0.845 to 0.846) or exact match (0.425 for both). It does improve amount extraction (0.85 to 0.95), product and city, but it makes sentiment worse (0.75 to 0.65). With 40 rows, one row is 2.5 points, so only the amount and sentiment changes are larger than noise.

The main lesson is that the synthetic data was too uniform. A better next step would be LLM-written or paraphrased training messages, sentiment that is not carried by one closing sentence, and an early stop at about step 50 to limit memorisation.

Loss curve: `results/loss_curve.png`.

## Five errors and why

The fine-tuned model makes no errors on the template test set, so these come from the hard set (`evaluate.py --errors 10`, output saved in the Colab notebook). Gold values are shown first.

1. **hard-010**, "refund ka kya hua? 10 din ho gaye ... customer care pe koi phone nahi uthata. bahut bekar experience." Sentiment: gold negative, predicted **positive**. In training, Hinglish negative sentiment appears only in a few fixed closing sentences ("Bahut bekaar service hai yaar"). Here the spelling ("bekar") and the phrasing differ, so the model has no cue it recognises. Predicting positive rather than neutral suggests it does not understand the phrase at all.
2. **hard-000, hard-004, hard-012**, complaints with no closing sentence ("2 ghante se wait kr rha hu", "I was charged ₹1,249 twice"). Sentiment: gold negative, predicted **neutral**. The model learned that sentiment lives in the final sentence of the template. When the anger is in the body of the message and the last sentence is factual, it falls back to neutral. This is why sentiment accuracy dropped from 0.75 for the base model to 0.65.
3. **hard-006**, "Received Pepsi instead of the Coca-Cola 750ml I ordered." Product: gold Coca-Cola 750ml, predicted **Pepsi**. Every wrong-item template in training names only the ordered item. This message names the received item first, and the model takes the first product it sees. It never had to learn to tell the ordered item from the received one.
4. **hard-009**, "the app shows delivered for order SM-90213 but I never got anything ... This is in Andheri, Mumbai." Intent: gold missing_item, predicted **late_delivery**. City: gold Mumbai, predicted **Andheri**. "Never got anything" is close to the late-delivery templates, and the label itself is arguable (the whole order is missing, not one item). The city error comes from a neighbourhood placed before the city, a pattern never seen in training, where the city always stands alone.
5. **hard-001 and hard-008**, product predicted as "Kurkure masala munch **packet**" and "Fortune rice bran oil **can**". These are span-boundary errors: the model keeps the container word. In training, product names are taken from a closed list and never followed by such words. The exact-match metric counts these as fully wrong, although a person would accept them. A softer string match would score them as correct.

Two labels in the hard set are debatable and count against the model: hard-005 (product null, but the message mentions eggs while cancelling the order) and hard-009 (missing_item versus late_delivery). Even after discounting them, the sentiment and wrong-item errors remain real weaknesses.

## From-scratch attention (`scratch.py`)

`sdpa(q, k, v, causal=False, key_padding_mask=None)` is 26 lines of plain PyTorch. It computes scores as q·kᵀ/√d, builds one boolean mask from the causal upper triangle and the key padding mask (broadcast over heads and queries), and fills masked scores with the dtype's lowest value instead of −inf. A query row whose keys are all masked therefore gives zeros instead of NaN. The softmax runs in float32 for stability. `test_scratch.py` has 8 tests: comparison with `torch.nn.functional.scaled_dot_product_attention` for plain, causal, padded and combined masks; seq_q ≠ seq_k; padded values having no effect on the output; a fully masked row; gradient flow; and fp16 and fp64 inputs. All 8 pass.
