# Contributing to Echo

Thank you for your interest in Echo. Contributions of code, documentation, evaluation and sign
language expertise are all welcome. Feedback from Deaf signers and interpreters is especially
valuable.

By participating, you agree to follow the [code of conduct](CODE_OF_CONDUCT.md).

## Ways to contribute

- **Report a bug** using the bug report template. Include your browser, device and the sign language
  you were using.
- **Suggest a feature** using the feature request template. Describe the conversation or task it
  would help with.
- **Improve recognition** by proposing datasets, evaluation methods or model changes. Every model
  change must be evaluated on signers who do not appear in its training data.
- **Improve documentation**, including corrections to how signs or sign languages are described.

## Development setup

```bash
git clone https://github.com/Yuvraj07singh/ECHO.git
cd ECHO
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install pytest ruff
```

Most tests need the trained models. To fetch them from the `deploy` branch:

```bash
git fetch --depth 1 origin deploy
git checkout origin/deploy -- models
git restore --staged models
```

Without the models, those tests are skipped and the reason is shown.

## Making a change

1. Create a branch from `main`, for example `fix/caption-overflow` or `feature/isl-numbers`.
2. Make your change, with tests for new behaviour.
3. Run the checks:

   ```bash
   python -m pytest
   ruff check echo tests scripts
   ruff format echo tests scripts
   ```

4. If you change JavaScript or CSS, bump the `?v=` asset version in every `web/*.html` file so that
   browsers fetch the new files.
5. Open a pull request and complete the template.

## Guidelines

### Code

- Python follows the Ruff configuration in `pyproject.toml` (formatting, import order and lint).
- Prefer clear names and short functions. Comment the reason for a decision, not what the code does.
- Keep the browser code dependency-free: plain JavaScript, no build step.

### Commit messages

Write the summary line in the imperative mood and describe the effect, for example
`Spell mode: letters appear as you fingerspell`. Use the body to explain why the change was made and
how it was verified.

### Models and data

- Report accuracy on held-out signers, and state the test set. Do not report training-set figures.
- Record every dataset's licence. Models trained on non-commercial data must set
  `"non_commercial": true` in their `.json` sidecar.
- Treat downloaded data as untrusted. Load pickles only through `echo/data/safe_pickle.py`, keep each
  dataset in its own directory, and run scripts that read downloaded files with `python -I`.
- Never commit datasets, model files, credentials or personal recordings. The `.gitignore` excludes
  them; check `git status` before committing.

### Accessibility

Echo is used by Deaf and hard-of-hearing people. Interface changes must keep text contrast at WCAG AA
or better (4.5:1 for body text), give every control an accessible name, and work on a 390-pixel-wide
phone screen without horizontal scrolling.

## Reporting security issues

Do not open a public issue for a vulnerability. Follow [SECURITY.md](SECURITY.md).

## License

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE).
