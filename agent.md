# agent.md — rules for AI agents working in this repo

Read this before doing anything. Reply in Korean. Code comments in Korean (the course requires comments).

## Project
- Course: 컴퓨터비전응용 (2026). Team project: **binary image classification on our own data**.
- Required (course handout): collect two-class data (smartphone photos/videos recommended), find the best model with systematic experiments and show why the chosen method is reasonable, build a **local** web app or Windows program (no server), live demo = **video shot on the spot** goes in and a result comes out. Code comments required. PPT + report. Careful README. Hosted on GitHub.
- Schedule: 11-23 three-line idea, 11-30 proposal + implementation, 12-7 midterm presentation, 12-14 final presentation + demo (graded).
- Topic (decided 2026-11-23, revised 2026-11-30 after the professor's feedback "stack binary on binary"): **two binary classifiers in a cascade**. Model 1: green leaf? (label 0 = green-family areas are clearly visible on the leaf, even if it is yellowish-green; label 1 = not green). Model 2, only for non-green leaves: autumn leaf 단풍 (label 0 = red/yellow/orange/purple, **brown dried leaves count as 단풍**) vs. 단풍 아님 (label 1 = diseased leaves, plus green-family leaves that model 1 missed). Leaves faded to a colourless grey are excluded from both. Final output: green / 단풍 / 단풍 아님. Criteria set 2026-12-03 (`docs/프로젝트_구체화.md` section 2); the old "green ≥ 80% of leaf area" rule is dropped.
- **The final goal is autumn-colour classification (model 2).** Model 1 is a stepping stone, not the goal by itself. Order: model 1 → model 2 → cascade (only after both work on their own) → "ambiguous" output from probabilities → maybe extra binary stages for ambiguous cases.
- **Model 2 details (decided 2026-12-05, `docs/조율_요청.md` R10/R11)**: tan/brown dried leaves are all 단풍; leaves with wide dark discolouration or eaten edges are 단풍 아님; leaves with black-eaten edges or large black spots are excluded. Model 2 is kept to the minimum needed for the cascade to work; model 1 gets the deeper experiments. 단풍 아님 photos: 11 own shots (night, rain, flash) + 39 web photos (training only). No more shooting planned. Don't change these yourself.
- **Current plan: `docs/프로젝트_구체화.md`** (latest; the `.docx` plan is older). Models: torchvision ImageNet transfer learning, no external API; model 1 = EfficientNet-B0 fine-tuned on own photos only (experiment N, best val; final, R13 2026-12-06; ResNet18 kept as the comparison model); final model 2 = EfficientNet-B0 fine-tuned with the same code (`src/model2.py`, demo run `M2_effb0_finetune_s42`, 2026-12-06, R12 option 나). Ambiguity bands: model 1 0.1–0.9, model 2 0.3–0.7 (starting value). Results: `src/README.md` 12-06 section, report `docs/보고서.md`. No more experiments or challenge photos (R15). Training runs on the **desktop PC with an NVIDIA GPU**; the laptop has no GPU.
- Demo (decided 2026-12-06, `docs/조율_요청.md` R14): at the presentation a short (~2 s) phone video of a leaf is shot on the spot and the video file is uploaded to the app → label + probability (handout: "video shot on the spot"). Photo upload stays; webcam input is optional. Built by 재건 in `app/app.py` (photo/video/webcam, 8 frames averaged), run `python -I app/app.py`.
- Data layout (not committed): `data/직접촬영/{0_초록색잎,1_초록색아닌잎}/` = our own phone photos, **top priority and the source for val/test** (the demo uses phone shots). `data/웹/{0_초록색잎,1_초록색아닌잎}/` = web images (Wikimedia Commons / Openverse, CC licences, credits in `data/웹/출처.csv`), training supplement only. `data/애매함/` (label undecided, or faded colourless leaves) and `data/보관/` (earlier 단풍/단풍아님 photos) are not used for training.
- Course handout: `팀플안내(컴퓨터비전응용).pdf` (repo root).

## Stack
- The class uses PyTorch + torchvision (weeks 9–11: CNN, Adam, Dropout, BatchNorm, augmentation, transfer learning with pretrained ResNet18 / VGG19-BN).
- Decisions not written in the docs (topic, model, app framework, dataset size…) belong to the team. Ask the person you are working with; don't decide silently.

## Working with the team (lessons from earlier work)
- **Do only what was asked.** Don't add features, slides, sections or options nobody requested (e.g. video input, extra UI, extra metrics on screen). If you think something is missing, say it in one line and ask.
- **Don't shrink the scope on your own either.** If something looks too big, ask before cutting it.
- **When the handout and the team disagree, follow the team** and point out the difference in one line.
- **Numbers you make up must be labelled.** Targets, hyperparameters, thresholds you chose yourself are "starting values / suggestions", never presented as decided. If numbers in different docs don't match, say so and ask; don't silently pick one.
- **Search before saying "not defined".** Grep `docs/`, `README.md` and this file first.
- **"Base / skeleton" means skeleton only**: folders, README outline, requirements, .gitignore. No feature code unless asked.
- **Someone else may be editing at the same time.** Re-read the latest version of a file (or slide) right before you change it, edit on top of it, and never overwrite another person's edits with an older copy. If you change a teammate's file, tell them.
- **Docs describe the current state.** Rewrite a plan to match the latest decision instead of stacking "changed on …" notes. When a document goes out of date, either update it or say clearly which one is the latest.
- **Before reporting, check what is already done**, and say plainly what you verified and what you didn't.
- **Requests between teammates live in `docs/조율_요청.md`.** At the start of a session, show the user every item marked `대기` that is addressed to them. Before touching a teammate's files or shared files (`data/` in git, splits, docs), add an item there first instead of doing it.
- **Long runs**: before starting a long training or a run without a window, say so in one line first. If it runs in the background for more than a few minutes, show progress (e.g. a separate terminal window with a tqdm bar) so the user can tell running from stuck.
- **Report in three parts**: confirmed (seen in files, logs, results) / guess (with the reasoning) / unchecked (e.g. the app not actually launched, another PC). Give each feature a status: not built / built but unverified / confirmed. "Training finished" or "it imports" is not "the demo works"; launch the app and try a photo before saying so.
- **Answer short and conclusion-first** (in Korean). When a request can be read two ways, ask back and write the answer into the docs.
- **A one-off request is not a standing rule.** "Do this" applies to that target only, unless the user says "from now on" / "always".
- **When the plan changes, keep it explainable in a presentation.** The 11-30 proposal is the baseline; when the current plan differs, note it as `item | proposal | now | reason` so it can be shown in the midterm/final slides.
- **Keep status docs tidy when a piece of work ends**: mark finished items done (checklist in `docs/프로젝트_구체화.md` §10, `docs/조율_요청.md`), remove answered questions, and before listing to-dos, check `git log` that they are not already done.
- **Hand-overs live in the repo.** An AI on another PC or the teammate's AI cannot see your session or memory; write decisions, results and next steps into the repo docs.
- **Sub-agents only for work that really runs in parallel, or when the user asks.** They cost many tokens and reread everything; do sequential work and reviews in the main session. Parallel agents must use separate temp folders.
- **If a tool call is blocked by a permission/safety check, don't work around it** (e.g. switching to another shell command). Say what was not done and why, and let the user decide.

## Repo rules
- Folders: `data/` (not committed), `src/` (training/evaluation code), `app/` (demo app), `notebooks/`, `docs/`, `sandbox/`.
- Personal work goes in `sandbox/<GitHub id>/`. Folders are split per person to avoid merge conflicts, so work in your own folder; if you do change someone else's, tell them. Move code to `src/` / `app/` after review, then delete it from sandbox (see `sandbox/README.md`).
- `git pull --rebase` before starting, commit and push in small units, pull again right before pushing. On conflicts keep both sides' changes.
- Before pulling, check your uncommitted edits with `git status --short`. If incoming commits touch the same file, set it aside (`git stash push -- <file>`), pull, then reapply; if the same lines conflict, show both versions and let the user choose. Never reset or discard edits without approval.
- **Never force-add data** (`git add -f data/...`). Photos go through another channel (drive etc.); the repo only carries the label list (`src/labels_model1.csv`) and the split files. On 12-02/03 200 photos were force-added and had to be removed again (a pull of that removal deletes them on the other PC).
- Before deleting, moving or overwriting files (`Remove-Item -Recurse`, `git clean`, bulk moves in `data/`), print the target list first and check that a copy exists or the action can be undone.
- Report results honestly: say what was verified and what was not.

## Experiment rules
- **Data leakage from video frames**: frames from the same video are near-duplicates. Split train/val/test **by video**, never by frame, or accuracy will look higher than it really is.
- **Same for photos of the same leaf** (repeated shots, front and back): they form one group and go into the same split. Shot times alone don't always find them (the 12-02/03 photos were taken 5–20 s apart), so groups are checked by eye and written in the `group` column of the label list.
- **When the labelling criterion changes, relabel everything** under the new rule (not only new photos), then rebuild the split. Mark borderline photos in the label list for the two people to check together.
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
- PowerShell: `git commit -F -` with a here-string does not work (the message is read as a path). Write the message to a file and use `git commit -F <file>`. Also print Korean paths with `git -c core.quotepath=false status`.
- Python output with Korean can come out garbled in the console (cp949). Write results to a UTF-8 file, or set `PYTHONIOENCODING=utf-8`. Note: `python -I` ignores `PYTHONIOENCODING`; call `sys.stdout.reconfigure(encoding="utf-8")` in the script instead.
- PowerShell 5.1 `Out-File` / `>` add a UTF-8 BOM. For text that leaves the machine (commit message files, scripts) use `[IO.File]::WriteAllText($path, $text, (New-Object Text.UTF8Encoding $false))`. (CSV for Excel is the exception: keep `utf-8-sig`.)
- Don't pass long or quote-heavy Python through a heredoc / `python -`; write a `.py` file in a temp folder and run it.
- Markdown links to files with spaces or parentheses (e.g. `팀플안내(컴퓨터비전응용).pdf`, `data2(추가촬영)`) break at `)`: encode as `%20`, `%28`, `%29`.

## What not to commit
- `data/` (photos may show faces or personal information) and `runs/`, model weights (`*.pth`, `*.pt`): too big. Exception (team decision 2026-12-07): the two final demo runs `runs/N_effb0_finetune_direct_ep60/` and `runs/M2_effb0_finetune_s42/` (best.pth, config.json, ambiguity.json, result.json, history.csv) are committed so the app runs right after cloning.
- API keys and tokens.
- The handout PDF contains other students' names. It is in the repo only while the repo is **private**. Before making the repo public, deleting the file is not enough (it stays in git history): remove it from history or move the code to a fresh public repo.