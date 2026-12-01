# Data

This project fine-tunes on **ESConv** (Emotional Support Conversation dataset; Liu et al., 2021). The dataset is **not stored in this repository**: the notebook downloads it automatically from the Hugging Face Hub ([thu-coai/esconv](https://huggingface.co/datasets/thu-coai/esconv)).

## About ESConv

* About 1,300 English conversations between a **help-seeker** and a **supporter**.
* Supporters were crowdworkers trained in Hill's Helping Skills framework, not professional counsellors.
* Every supporter reply is labelled with one of **eight support strategies** (see `strategies.json`).
* Each conversation also records the seeker's emotion and problem type. Most problems are not about exams (e.g. job crisis, breakups), with a smaller share about academic pressure.
* Licence: **CC BY-NC 4.0** (non-commercial use).

## How it was used

| Split | Conversations | Use |
|---|---|---|
| Train | 910 (907 used) | Fine-tuning; 3 conversations exceeded the 2,048-token limit and were skipped |
| Validation | about 195 | Not used |
| Test | about 195 | Held out; 200 supporter turns sampled for the strategy-agreement evaluation |

## Preprocessing

1. Consecutive turns by the same speaker are merged into one turn.
2. Conversations are made to start with the help-seeker.
3. Each conversation becomes one multi-turn chat with a system prompt that sets the exam-stress context.
4. For `ft_strategy`, every supporter turn starts with its strategy tag; for `ft_plain`, the tags are left out.
5. During training, the loss is computed only on the supporter (assistant) turns.

## Example (ft_strategy format)

```
system:    You are Exam-Stress Buddy, a warm and supportive chatbot for university students ...
user:      Hello good afternoon.
assistant: [Strategy: Question] Hi, good afternoon.
user:      I'm feeling anxious that I am going to lose my job.
assistant: [Strategy: Reflection of feelings] Losing a job is always anxious.
```

## Reference

Liu, S., Zheng, C., Demasi, O., Sabour, S., Li, Y., Yu, Z., Jiang, Y., & Huang, M. (2021). Towards emotional support dialog systems. *Proceedings of ACL 2021*, 3469–3483.
