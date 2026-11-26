# Git Workflow

## Repository replacement safety

Do not delete the old GitHub repository until:
1. the new local project opens in PyCharm;
2. the test suite passes;
3. the new GitHub repository has been created and pushed;
4. the new repository has been cloned to a separate folder and verified.

## Initial branch

Use `main` for the clean, tested foundation.

## Improvement branch

After the foundation is committed and pushed, create a separate branch for research improvements:

```bash
git switch -c research/improvements
```

Use this branch for changes such as DEC, contrastive learning, user-context modelling, temporal evidence, and advanced evaluation.

## Commit conventions

Use short, descriptive English commit messages:
- `chore: initialize clean project structure`
- `test: add sequence construction tests`
- `feat: add BiLSTM autoencoder baseline`
- `fix: prevent preprocessing leakage`
- `docs: document evaluation protocol`

Do not commit datasets, checkpoints, caches, credentials, or local IDE settings.
