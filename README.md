# Makoto

*Makoto (誠): sincerity, truth.*

Give Makoto a machine learning paper. It picks out one main claim, writes an experiment to test it, runs that experiment on your own GPU, and reports whether the claim held up, along with the code that produced the answer.

Five agents do the work: a Reader extracts the claim, an Engineer writes the experiment, a Runner runs it in a sandbox, an Auditor checks it, and a Lead decides what happens next. The Engineer never sees the number it is meant to hit. The verdict is worked out by plain code, not by a model.

![The Makoto app, showing a finished run that reproduced the fastText result on AG News](docs/app.png)

*Two real runs of the same paper. The first failed because of a badly chosen batch size. The second got a corrected setup, by sending the claim back with feedback before approving it.*

## Setup

You need:

- Linux with an NVIDIA GPU that has at least 4 GB of memory
- Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- [uv](https://docs.astral.sh/uv/), and Python 3.11 or later
- An API key for Google Gemini, Anthropic or OpenAI
- About 15 GB of free disk space for the sandbox image

```sh
git clone https://github.com/vector15-05/Makoto.git
cd Makoto
uv sync                      # add --extra anthropic or --extra openai for those providers
cp .env.example .env         # then fill in a model and its key
uv run makoto build-image    # downloads several GB the first time
uv run makoto doctor         # checks everything above
```

To look around first, `uv run makoto demo` needs no key, no GPU and no Docker.

## Usage

`uv run makoto` opens an app where you can start, watch, approve, stop and resume runs, and read reports. Runs go on if you close it.

The same things work as commands:

| Command | Purpose |
| --- | --- |
| `makoto run <paper>` | Start with an arXiv ID, or a PDF or text file |
| `makoto resume <run-id>` | Continue a run that was interrupted |
| `makoto list` | Show past runs and verdicts |
| `makoto report <run-id>` | Print a report |
| `makoto demo` | Run a scripted example |
| `makoto doctor` | Check Docker, the GPU, the image and the model settings |
| `makoto build-image` | Build the sandbox image |
| `makoto bench <file>` | Run a benchmark |
| `makoto mcp` | Let other tools read runs |

After reading the paper, a run stops and shows you the claim, the target number, the assumptions and the budget. **Read them with care:** no code is written until you approve, and a wrong assumption here is the most common reason for a wrong verdict. You can also send the claim back with feedback.

Everything about a run is kept in `runs/<run-id>/`, including the code, the logs and `report.md`.

### Verdicts

| Verdict | Meaning |
| --- | --- |
| `reproduced` | The mean over all seeds meets the target, or falls short by no more than the tolerance |
| `partly_reproduced` | It falls short by up to three times the tolerance |
| `not_reproduced` | It falls short by more than that. **This does not prove the paper wrong.** |
| `inconclusive` | Fewer than two seeds worked, or the audit did not pass |

### Reading runs from Claude Code

```sh
claude mcp add makoto -- uv run --directory /path/to/Makoto makoto mcp
```

This adds four tools that can only read: `list_runs`, `get_spec`, `get_report` and `get_logs`. Runs can't be started or approved through it. Only the report shows the target number.

## Limits

- One claim per run, and a few seeds. That is not strong statistical evidence.
- Only small experiments fit in 4 GB: small networks, small text classifiers, tabular and graph models. Large models and ImageNet do not.
- Papers leave out details, so Makoto has to assume some. The report lists every assumption.
- The agents make mistakes. In the first real test, a badly chosen batch size made a sound result look wrong, and the Auditor missed it. See the benchmark below.
- Hiding the target covers the number in its usual forms. It can't catch a description such as "just over 98%", and a model may remember a famous result from its training.
- Only the packages in the sandbox image can be used.

## Security

Generated code only ever runs in Docker: as a normal user, with no extra rights, a read-only system, no environment variables or keys, and limits on memory, time, processes and disk. The experiment has no network. `makoto demo` is the one exception, because its code ships with Makoto.

What this doesn't cover:

- **Docker is not a perfect boundary.** A flaw in Docker, the Linux kernel or the NVIDIA driver could let code out. Don't use Makoto on papers from people you wouldn't trust at all, or on a machine that holds something critical.
- **`prepare.py` has network access**, because it downloads data. It can also reach other devices on your local network. No keys or files of yours are visible to it.
- **The text of the paper is sent to your model provider,** and so are the generated code and logs.
- Text in a paper could try to instruct the agents. They are told to ignore that, but no prompt can guarantee it.

Keys are read from the environment or `.env`, and are never written to a run folder.

## Benchmark

`uv run makoto bench bench/papers.yaml` runs four small papers whose answers are known. In two of them, the text was altered so that the claim is false. This catches a system that always says "reproduced". The benchmark approves its own runs, and only makes sure that the intended claim is tested: it gives no help with the experiment itself. It can be stopped, and continues when you run the same command again.

| Paper | Claim tested | Expected |
| --- | --- | --- |
| [Graph convolutional networks](https://arxiv.org/abs/1609.02907) | 81.5% accuracy on Cora | reproduced |
| [Fashion-MNIST](https://arxiv.org/abs/1708.07747) | A random forest reaches 0.873 accuracy | reproduced |
| [fastText](https://arxiv.org/abs/1607.01759) | 97.5% accuracy on AG News (altered; the paper says 92.5%) | not reproduced |
| [Deep learning with linear SVMs](https://arxiv.org/abs/1306.0239) | 0.37% error on MNIST (altered; the paper says 0.87%) | not reproduced |

[bench/papers.yaml](bench/papers.yaml) says how each expected answer was checked without Makoto.

### Results

The first full benchmark is still running, so there are no results to report yet.

## Development

```sh
uv run pytest                 # no GPU, Docker or key needed
uv run pytest -m docker       # also: -m gpu, -m api
uv run ruff check
```
