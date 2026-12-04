# Reinforcement Learning for a Tool-Using Agent

An agent that answers questions about a fictional university by using a local database.
The model is `Qwen/Qwen2.5-0.5B-Instruct`.

| Part | Status |
|---|---|
| 1. Environment, tools and questions | Done |
| 2. Evaluation before training | Done |
| 3. Reinforcement learning (REINFORCE + LoRA) | Done |
| 4. Comparison and explanation | Done |

## Setup

Tested on Windows 11 with Python 3.14 and an NVIDIA RTX 3050 (4 GB). Without a supported
GPU the code falls back to the CPU, which is slower. Run the commands in PowerShell.

```powershell
git clone https://github.com/ataydaloglu/agentic-ai-hw3.git
cd agentic-ai-hw3
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r scripts\dependencies.txt
```

PyTorch is a download of about 2 GB. The model (about 1 GB) is downloaded on the first run.

## Usage

```powershell
# Show the agent's interactions on the first 3 training questions
.\.venv\Scripts\python.exe scripts\try_agent.py 3

# Evaluate on the 20 test questions and save the results
.\.venv\Scripts\python.exe scripts\evaluate.py

# Before training: how often does sampling solve the training questions?
.\.venv\Scripts\python.exe scripts\sampling_check.py 8

# Train the LoRA adapter with REINFORCE (100 updates, about 9 minutes)
.\.venv\Scripts\python.exe scripts\train.py

# Evaluate the trained adapter on the same test questions
.\.venv\Scripts\python.exe scripts\evaluate.py training\adapter

# Draw the training curves
.\.venv\Scripts\python.exe evaluation\plot_training.py

# Select a model (without training / with the trained adapter) and ask your own questions
.\.venv\Scripts\python.exe scripts\ask_agent.py

# Chat with the model, without tools
.\.venv\Scripts\python.exe scripts\run_model.py
```

The dataset is already included. These commands generate it again, with the same content:

```powershell
.\.venv\Scripts\python.exe scripts\generate_dataset.py
.\.venv\Scripts\python.exe scripts\generate_questions.py
```

## Request format

The model writes exactly one line per turn:

| Line | Meaning |
|---|---|
| `SEARCH: <name>` | Returns matching record IDs and short descriptions |
| `READ: <record ID>` | Returns a complete record |
| `ANSWER: <value>` | Ends the interaction |

- At most 4 tool calls, followed by a final answer.
- A line that does not fit the format, an empty query or an unknown ID is an invalid
  request. Invalid requests count as tool calls.
- A search that finds nothing is a valid request.
- If the model asks for a fifth call, it is not executed and the answer counts as incorrect.

Example of a correct interaction:

```text
Question: Who is the instructor of Operating Systems?
SEARCH: Operating Systems
RESULT: C10 | Course: Operating Systems
READ: C10
RESULT: id: C10; title: Operating Systems; instructor_id: F05; credits: 3; semester: Spring; room: A-123
READ: F05
RESULT: id: F05; name: Julian Bennett; department: Biology; title: Lecturer; office: B-219; email: julian.bennett@uni.example
ANSWER: Julian Bennett
```

**Reward:** 1 for a correct answer, 0 for an incorrect one, minus 0.05 per tool call.
An answer must equal the reference; case, extra spaces, a final period and commas inside
numbers are ignored.

## Dataset

- 10 faculty members, 10 courses and 5 research projects. The student ID is the seed.
- 30 training and 20 test questions. No fact is asked in both sets.
- **Easy** questions need one record. **Hard** questions need two (course or project, then
  faculty member). Each set has the same number of both.
- Instructors and project leaders are assigned independently of their department, so the
  model cannot guess a department from a course or project title.

## Results before training

20 test questions, greedy decoding:

| Measure | Result |
|---|---|
| Answer accuracy | 45.0% (9 of 20) |
| Average tool calls | 2.45 |
| Invalid tool requests | 4.1% (2 of 49) |
| Accuracy on easy questions | 90.0% (9 of 10) |
| Accuracy on hard questions | 0.0% (0 of 10) |
| Average reward | 0.328 |

All interactions are saved in `evaluation/before training results/`.

## Training

REINFORCE with a moving-average reward baseline, on the 30 training questions.
Only the LoRA weights are trained; the model itself is frozen.

1. Sample 4 interactions without gradients (`sample=True`, temperature 1.0).
2. For each: reward `R`, advantage `A = R - b`, then `b <- 0.9 b + 0.1 R`
   (`b` starts at the first reward).
3. Recompute the log-probabilities of the same tokens with gradients. The loss
   `-A * sum(log p) / 4` uses only the tokens the model wrote; the system prompt,
   the question and the tool results are excluded.
4. One optimizer step. Repeat 100 times (400 interactions).

| Setting | Value |
|---|---|
| LoRA | r 16, alpha 32, dropout 0, on q/k/v/o projections (2.16M parameters, 0.44%) |
| Optimizer | AdamW, learning rate 2e-5, gradient clipping 1.0 |
| Seed | 0 |

LoRA dropout is 0 and the LoRA weights are kept in float32, so that the recomputed
probabilities match the sampled ones. Training takes about 9 minutes on the RTX 3050.
The logs, every interaction, the settings and the final adapter are in `training/`.

![Training curves](training/training_curves.png)

## Results after training

Same 20 test questions, same greedy decoding. The adapter is loaded on top of the
model, not merged.

| Measure | Before | After |
|---|---|---|
| Answer accuracy | 45.0% | 50.0% |
| Average tool calls | 2.45 | 2.00 |
| Invalid tool requests | 4.1% | 0.0% |
| Accuracy on easy questions | 90.0% | 100.0% |
| Accuracy on hard questions | 0.0% | 0.0% |
| Average reward | 0.328 | 0.400 |

The trained model uses `SEARCH`, `READ`, `ANSWER` on every question. This is right for
easy questions. On hard questions it answers from the course record without reading the
instructor's record. Before training, 4 of the 10 wrong answers on hard questions were
the right instructor's ID (for example `F05`), one step short. After training, 9 of them
are other fields of the course or project (for example `3`, the course's credits). Hard questions were solved in only 2 of 400 training
interactions, so the reward strengthened the one-record pattern.

All interactions are saved in `evaluation/after training results/`.

## Files

| Path | Content |
|---|---|
| `dataset/` | Database (CSV) and questions (JSON) |
| `dataset info/dataset_info.txt` | Request format and record fields; part of the system prompt |
| `scripts/generate_dataset.py`, `scripts/generate_questions.py` | Generate the dataset |
| `scripts/load_dataset.py` | Reads all dataset files |
| `scripts/setup_model.py` | Loads the model and tokenizer |
| `scripts/run_model.py` | Text generation |
| `scripts/tools.py` | `search` and `read_record` |
| `scripts/agent.py` | System prompt and the interaction loop |
| `scripts/reward.py` | Answer check and reward |
| `scripts/try_agent.py` | Shows interactions on training questions |
| `scripts/ask_agent.py` | Interactive: select a model, then ask the agent questions |
| `scripts/evaluate.py` | Evaluation on the test questions, with or without an adapter |
| `scripts/sampling_check.py` | Sampled success rate on the training questions, before training |
| `scripts/reinforce.py` | Log-probability of the model's tokens and the moving-average baseline |
| `scripts/train.py` | REINFORCE training of the LoRA adapter |
| `evaluation/show_results.py` | Builds a readable table from the saved results |
| `evaluation/plot_training.py` | Draws the training curves |
| `evaluation/sampling_check.json` | Interactions of the sampling check |
| `training/` | Training log, every interaction, settings, curves and the final adapter |
