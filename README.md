# Reinforcement Learning for a Tool-Using Agent

An agent that answers questions about a fictional university by using a local database.
The model is `Qwen/Qwen2.5-0.5B-Instruct`.

| Part | Status |
|---|---|
| 1. Environment, tools and questions | Done |
| 2. Evaluation before training | Done |
| 3. Reinforcement learning (REINFORCE + LoRA) | Not started |
| 4. Comparison and explanation | Not started |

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
| `scripts/evaluate.py` | Evaluation on the test questions |
| `evaluation/show_results.py` | Builds a readable table from the saved results |
