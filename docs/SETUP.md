# Local setup

The laptop submits and inspects Kaggle jobs. The prepared dataset and long training runs stay on Kaggle. New collaborators should first read [project context](PROJECT_CONTEXT.md) and [run status](RUN_STATUS.md).

## Official CLI in its own environment

From a clone or fork, using Python 3.11 or newer on Windows PowerShell:

```powershell
python -m venv .tools/kaggle-cli
& .\.tools\kaggle-cli\Scripts\python.exe -m pip install -r requirements-kaggle-cli.txt
& .\.tools\kaggle-cli\Scripts\kaggle.exe auth login
```

Complete the browser login with your own Kaggle account. Prefix the remaining `kaggle` commands with that executable path if it is not on PATH. The explicit six dependency covers a missing dependency in the current CLI upload helper. Authentication files remain in the user's Kaggle configuration directory, outside Git.

Follow [KAGGLE_CLI.md](KAGGLE_CLI.md) to check private input access and generate submission folders. Do not rerun preparation: the complete verified version is `redaabid/iot-prepare-cli/1`.

## Optional local model development

Use a separate Python 3.11+ environment with PyTorch and `requirements-common.txt`. A CPU PyTorch build is enough for the synthetic tests:

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& .\.venv\Scripts\python.exe -m pip install -r requirements-common.txt
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Choose a PyTorch build compatible with the chosen Python version. Tests use temporary synthetic data and do not establish benchmark performance. On Kaggle, use the supplied GPU image and its working PyTorch installation; the notebooks print versions and actual devices before training.

Raw data, temporary caches, checkpoints and credentials belong in ignored local/runtime directories. Do not commit them. The original submitted proposal is retained unchanged in `docs/proposal/`.
