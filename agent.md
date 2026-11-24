# agent.md — rules for AI agents working in this repo

Read this before doing anything. Reply in Korean. Code comments in Korean (the course requires comments).

## Project
- Course: 컴퓨터비전응용 (2026). Team project: **binary image classification on our own data**.
- Required (course handout): collect two-class data (smartphone photos/videos recommended), find the best model with systematic experiments and show why the chosen method is reasonable, build a **local** web app or Windows program (no server), live demo = **video shot on the spot** goes in and a result comes out. Code comments required. PPT + report. Careful README. Hosted on GitHub.
- Schedule: 11-23 three-line idea, 11-30 proposal + implementation, 12-7 midterm presentation, 12-14 final presentation + demo (graded).
- Topic (decided 2026-11-23): **is the leaf green?** Label 0 = green covers ≥ 80% of the leaf area (background excluded), label 1 = < 80%. Plan: `docs/잎_초록색_이진분류_팀플_기획안.docx`. Possible later extension (team's call): "normal autumn colour vs. other discolouration".
- Data layout (not committed): `data/직접촬영/{0_초록색잎,1_초록색아닌잎}/` = our own phone photos, **top priority and the source for val/test** (the demo uses phone shots). `data/웹/{0_초록색잎,1_초록색아닌잎}/` = web images (Wikimedia Commons / Openverse, CC licences, credits in `data/웹/출처.csv`), training supplement only. `data/애매함/` (label undecided, ~80% border) and `data/보관/` (earlier 단풍/단풍아님 photos) are not used for training.
- Course handout: `팀플안내(컴퓨터비전응용).pdf` (repo root).

## Stack
- The class uses PyTorch + torchvision (weeks 9–11: CNN, Adam, Dropout, BatchNorm, augmentation, transfer learning with pretrained ResNet18 / VGG19-BN).
- Decisions not written in the docs (topic, model, app framework, dataset size…) belong to the team. Ask the person you are working with; don't decide silently.

## Repo rules
- Folders: `data/` (not committed), `src/` (training/evaluation code), `app/` (demo app), `notebooks/`, `docs/`, `sandbox/`.
- Personal work goes in `sandbox/<GitHub id>/`. Folders are split per person to avoid merge conflicts, so work in your own folder; if you do change someone else's, tell them. Move code to `src/` / `app/` after review, then delete it from sandbox (see `sandbox/README.md`).
- `git pull --rebase` before starting, commit and push in small units, pull again right before pushing. On conflicts keep both sides' changes.
- Report results honestly: say what was verified and what was not.

## Experiment rules
- **Data leakage from video frames**: frames from the same video are near-duplicates. Split train/val/test **by video**, never by frame, or accuracy will look higher than it really is.
- Evaluate on data taken in conditions like the demo (real phone shots), not only on public datasets.
- Choose models/hyperparameters with **val**; use **test** once at the end and report it.
- Fix random seeds and log every run (model, pretrained/frozen, augmentation, optimizer, lr, epochs, batch size, image size, seed, best val acc + epoch, test acc, training time) in one table. This table is the evidence for "why this model".

## Windows / tooling notes
- Paths may contain Korean. `cv2.imwrite`/`cv2.imread` can fail on non-ASCII paths → use `cv2.imencode(...).tofile` / `np.fromfile` + `cv2.imdecode`.
- DataLoader `num_workers > 0` on Windows needs the `if __name__ == "__main__":` guard; `0` is the safe default.
- CSV meant for Excel: write with `utf-8-sig` so Korean doesn't break.
- Windows folders are case-insensitive: a "new" folder that differs only in case is the same folder. Check `git status` before pushing.
- GitHub repo names must be ASCII (letters, digits, `-`, `_`, `.`).
- The local app should bind to `127.0.0.1` (local only, per the course requirement).

## What not to commit
- `data/`, `runs/`, model weights (`*.pth`, `*.pt`): too big, and photos may show faces or personal information.
- API keys and tokens.
- The handout PDF contains other students' names. It is in the repo only while the repo is **private**. Before making the repo public, deleting the file is not enough (it stays in git history): remove it from history or move the code to a fresh public repo.