# AIML Capstone • Zomato Order Intelligence

## Native Windows setup

Open PowerShell in the project root with 64-bit Python 3.12 installed. The first line installs virtualenv for this interpreter. The CPU wheel is pinned explicitly. Run the three install commands in order when creating a new environment.

```powershell
py -3.12 -m pip install --user virtualenv
py -3.12 -m virtualenv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\ruff.exe --version
```

The CPU index is needed for the first Torch install. The remaining packages use the standard index. The dependency list covers Parts A–E, including a local embedding model and cross-encoder through sentence-transformers. Select model weights when implementing Part D.

## Ruff

In VS Code, install the recommended Python and Ruff extensions and select the project interpreter at `.venv\Scripts\python.exe`. Saving a Python file applies formatting, import sorting and available safe lint fixes. From PowerShell, use these read-only checks after adding your first source file.

```powershell
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
```

Use `.\.venv\Scripts\ruff.exe format .` to apply formatting from any editor. Ruff excludes the instructor-supplied generator so it can later be committed verbatim.
