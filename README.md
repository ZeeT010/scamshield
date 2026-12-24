# ScamShield

Detects scam SMS and WhatsApp messages in English, Hindi and Hinglish.
This is the first version: the data and a simple baseline model.

## Results

Test messages, none of them used in training. The model catches scams; ordinary
marketing spam counts as "not a scam".

| Test set | Model | Precision | Recall | F1 | False alarms |
|---|---|---|---|---|---|
| Real messages (1,000) | Keyword rule | 87.7% | 68.2% | 0.767 | 9.6% |
| | Trained on real only | 93.9% | 89.2% | 0.915 | 5.8% |
| | Trained on real + AI-written | 90.1% | 91.4% | 0.908 | 10.0% |
| AI-written messages (473) | Keyword rule | 61.3% | 77.0% | 0.683 | 43.0% |
| | Trained on real only | 59.5% | 83.3% | 0.694 | 50.2% |
| | Trained on real + AI-written | 86.3% | 99.1% | 0.922 | 13.9% |

Adding AI-written messages helps a lot on Indian-style messages, and costs a few more
false alarms on real ones.

## What these numbers don't show

- **No proof on real Hindi or Hinglish.** Those messages are AI-written, in training and
  in the test. Real ones are needed before claiming it works on them.
- **The real score is flattering.** Most real scams come from one collection and most real
  safe messages from another, so a model can gain by telling the collections apart. Inside
  the collection with both (`imc2025`), 39% of its 80 non-scam messages were false alarms.
- Some language groups have only 12 to 50 test messages, so their scores are rough.

## How it works

1. `scamshield.data` joins both datasets, hides links and numbers (each dataset writes them
   differently), ignores the sender field (it gives away the AI-written rows), and removes
   near-copies so none sit in both training and test.
2. `scamshield.baseline` trains TF-IDF with logistic regression. Settings and the alert
   threshold are chosen on validation messages, never on the test.

```
pip install -r requirements.txt
set PYTHONPATH=src
python -m scamshield.data
python -m scamshield.baseline
pytest
```

The data files go in `data/raw/kavach` and `data/raw/indian_scam_sms`.

## Data

Both are CC BY 4.0. Messages were filtered, relabelled as scam or not, and de-duplicated.

- [Kavach India Scam SMS](https://huggingface.co/datasets/rajehsravi332/kavach-india-scam-sms).
  Its real messages come from Agarwal et al. (ACM IMC 2025), Mishra and Soni (Mendeley Data,
  2022) and Nahapetyan et al. (IEEE S&P 2024).
- [Indian Scam SMS (synthetic, audited)](https://huggingface.co/datasets/Ridham115/indian-scam-sms-synthetic-audited).

## Next

- [ ] Collect and label real Hindi and Hinglish messages
- [ ] Fine-tune a multilingual model and compare it with this baseline
- [ ] Explain each warning using official safety advice

Built with Claude Code as my AI coding assistant.
