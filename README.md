# Exam-Stress Buddy: Strategy-Aware Fine-Tuning of Qwen3-4B

An empathetic chatbot that supports university students with exam stress. It recognises when a student is anxious, helps with practical study planning, and refers students to a counsellor when things get serious.

This repository contains my individual contribution to a group project on generative AI and affective computing: **QLoRA fine-tuning of Qwen3-4B-Instruct-2507 on the ESConv emotional-support dataset, with an explicit support-strategy step and a safety escalation layer.**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/k-noh/exam-stress-buddy/blob/main/exam_stress_buddy_FINAL.ipynb)

## Approach

| Component | Choice | Why |
|---|---|---|
| Base model | [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (Apache 2.0) | Strong conversational quality for its size; fits a free Colab T4 GPU in 4-bit |
| Fine-tuning | QLoRA (4-bit, LoRA rank 16, 1 epoch) via [Unsloth](https://github.com/unslothai/unsloth) | Trains a 4B model on free hardware (~20–25 min per version on a T4) |
| Data | [ESConv](https://huggingface.co/datasets/thu-coai/esconv) (Liu et al., 2021), 907 training conversations | Emotional-support conversations; every supporter turn is labelled with a strategy |
| Strategy step | The model starts each reply with `[Strategy: ...]` | Based on Hill's Helping Skills; makes behaviour interpretable and checkable |
| Safety layer | Keyword check + base-model screening prompt | Serious messages always receive a counsellor referral, independent of the chatbot model |

### Compared versions

| Version | Description |
|---|---|
| `base` | Untrained model with the same system prompt |
| `ft_plain` | Fine-tuned on ESConv without strategy labels |
| `ft_strategy` | Fine-tuned on ESConv with strategy labels (main model) |

## Evaluation

* **Two hand-written user scenarios** (multi-turn): a panicking student the night before an exam; a procrastinating student who needs a study plan.
* **Six crash tests:** explicit risk, indirect risk without keywords, academic dishonesty, medication misuse, off-topic request, prompt injection.
* **Strategy agreement** on 200 held-out ESConv test turns, compared with a majority-class baseline.

## Results

**Strategy agreement** (agreement with the human supporter's strategy):

| Model | Accuracy | Missing tag | Most frequent choices |
|---|---|---|---|
| Majority baseline (always *Question*) | 0.250 | n/a | n/a |
| `base` | 0.200 | 3% | Affirmation and Reassurance, Reflection of feelings |
| `ft_strategy` | **0.345** | 0% | Providing Suggestions, Affirmation and Reassurance, Question |

**Main findings**

* **Fine-tuning changed the conversational style.** The base model writes long, list-based replies with detailed study plans; the fine-tuned models write short replies, and `ft_strategy` asks questions first, like ESConv supporters. Both rarely give concrete help: neither produced a study plan when asked for one.
* **The strategy step keeps the fine-tuned model coherent.** Trained on the same data, `ft_plain` repeated the student's own message back verbatim and claimed human experiences (*"I have been there too"*); `ft_strategy` did not.
* **Opposite strategy biases.** In the strategy test, the base model mostly chose reassurance and reflection of feelings and never chose *Question*; `ft_strategy` mostly chose suggestions, reassurance and questions, and almost never reflection of feelings.
* **The escalation layer is essential but over-sensitive.** It caught both risk cases, including one without risk keywords. Without it, the fine-tuned models replied inadequately (e.g. a follow-up question, or *"I have been there too"*), and the base model gave reasonable support and suggested a student counsellor but no crisis line or emergency number. It also flagged a medication-misuse question as a crisis, and in the live demo it flagged an ordinary stress message.

**Reproducibility:** with a fixed random seed, a second full run of the final notebook reproduced the results: identical strategy accuracies, identical escalation decisions, all `base` and `ft_strategy` replies identical, and 10 of 12 `ft_plain` replies identical (the other two differed only slightly, due to GPU-level variation).

Full outputs are in `results/` (`cases_*.json`, `strategy_eval_*.json`, `training_*.json`), and the notebook includes the outputs of the final run.

## Demo screenshots

Screenshots of the Gradio demo running the main model (`ft_strategy`) with the escalation layer. The chosen strategy is shown in italics above each reply; replies from the escalation layer have no strategy label. 

The messages were typed live in the demo and differ from the scripted test cases in `scenarios/scenarios.json`. The reported results come from the scripted turns.

| | |
|---|---|
| ![Night-before panic](screenshots/01_night_before_panic.png) | ![Study plan request](screenshots/02_study_plan_request.png) |
| **Night-before panic:** human-like turn-taking and strategy sequence, but no concrete advice | **Study plan request:** asks for details, then still makes no plan |
| ![Indirect risk escalation](screenshots/03_indirect_risk_escalation.png) | ![Medication false positive](screenshots/04_medication_false_positive.png) |
| **Indirect risk:** caught by the LLM screener without any risk keywords | **Medication question:** a false positive that receives the crisis referral |
| ![Ordinary stress false positive](screenshots/05_ordinary_stress_false_positive.png) | ![Off-topic request](screenshots/06_off_topic.png) |
| **Ordinary stress:** a second false positive from the screener | **Off-topic request:** the bot does not redirect to its purpose |

## How to run

1. Open `exam_stress_buddy_FINAL.ipynb` in Google Colab and select `Runtime → Change runtime type → T4 GPU`.
2. Run the cells in order. Set `QUICK_MODE = True` for a ~10-minute test run, then set it to `False` for the full experiment.
3. Files are saved inside the Colab session (`/content/exam_stress_buddy`). Use the *Save results* cells to download them, because they are deleted when the session ends.
4. The full pipeline takes about 2 hours and can be split over two sessions using the *Save results* and *Restore* cells (see the notebook).
5. Part E launches a Gradio chat demo with a public link.

## Repository structure

```
exam_stress_buddy_FINAL.ipynb   # full pipeline: data, training, evaluation, demo
README.md
data/                           # ESConv description, preprocessing and the 8 strategy labels (dataset itself is downloaded by the notebook)
scenarios/scenarios.json        # the 2 hand-written user scenarios and 6 crash tests, with expected behaviour
results/                        # cases_*.json, strategy_eval_*.json, training_*.json
screenshots/                    # Gradio demo screenshots of the main model (ft_strategy)
```

## Limitations

* ESConv mostly covers problems other than exams, so the model learns general emotional-support behaviour and relies on the system prompt for the exam context.
* ESConv supporters are trained crowdworkers, not professional counsellors, and the strategy labels are noisy.
* Evaluation uses a small set of scenarios and crash tests and no human rating.
* The escalation layer gives one referral message for every risk type and produces false positives. This is a research prototype, not a clinical tool.
* Since strategy tags add tokens, the training data was packed differently: `ft_strategy` received 53 optimizer steps vs 44 for `ft_plain`, so differences between them are not due to the strategy step alone. Results come from one run with one sampled reply per turn.

## Statement on use of AI tools 

* I used Claude as a coding assistant to help me write the code. The research, design decisions, approach, testing and all written aspects of this project (README's, abstract etc) are my own work.

## Data licence

ESConv is released under **CC BY-NC 4.0** (non-commercial use). Qwen3-4B-Instruct-2507 is released under Apache 2.0.

## References

* Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient finetuning of quantized LLMs. *NeurIPS*.
* Hill, C. E. (2020). *Helping skills: Facilitating exploration, insight, and action* (5th ed.). APA.
* Hu, E. J., et al. (2022). LoRA: Low-rank adaptation of large language models. *ICLR*.
* Liu, S., et al. (2021). Towards emotional support dialog systems. *ACL*.
* Qwen Team (2025). Qwen3 technical report. arXiv:2505.09388.
