# AI-assistance disclosure

Written for: reviewers, employers and anyone assessing how this project was made.

**Project owner:** Praveen Bastia. The owner set the scope, made the methodological
decisions, reviewed the outputs and approves every commit, push and release.

**Tool used:** Claude Code, Anthropic's command-line coding agent, running Claude
models. The commit trailers in the published history name *Claude Opus 5.5* and
*Claude Haiku 5.5*, which are the models the tool reported for those sessions. The
trailers are not a reliable record of which model wrote which change.

## What the AI assistant did

- Wrote and edited Python code, tests and configuration, under the owner's direction.
- Ran the commands, tests and checks reported in the documentation, and read their output.
- Drafted and revised documentation, including the model card, validation report,
  methodology and this disclosure.
- Proposed analyses, such as the survival model, the five-year sensitivity and the
  decline-size check. Each was run in the repository and its outputs are saved under
  `reports/`.

## What the project owner decided

- The scope of each stage, and the roadmap order.
- The primary training window (FY1991–2003 was chosen as primary by the owner; the full
  window is the registered champion's window, decided on validation).
- The test-window protocol: FY2012–14 is **exploratory** because it was inspected in an
  earlier diagnosis.
- The three-year expected-life baseline, with the five-year life kept as a sensitivity.
- Which artefacts are published, and the release and Git decisions.

## How the output was checked

- Every number in the documentation is meant to trace to a file under `reports/` or to
  a command shown in the documentation. Some were corrected after checking (for example
  a runtime and two stale status statements). A traceability gap in the README was
  also fixed.
- Automated tests: the suite in `tests/` (see the test counts in
  [PROJECT_STATUS.md](PROJECT_STATUS.md)).
- Browser checks were screenshot-based and headless. They are not interactive testing.
- No independent statistical validation has been performed by anyone other than the
  owner and the AI-assisted process described here.

## Errors the AI assistance made, and how they were caught

- A lint regression in a new script, found by the lint gate and fixed.
- Stale status statements, such as a stage listed as "not started" after its code
  existed, found by cross-checking the documents against the outputs.
- A runtime and a test count written from memory rather than from the saved output.

Errors of this kind are possible in any part of the work. Readers should check the
numbers against the cited files, and should not rely on the prose alone.

## What this disclosure does not claim

It does not claim that the work was done without AI assistance, and it does not claim
that AI assistance makes any result more or less reliable. The statistical choices,
data limits and limitations are described in [limitations.md](limitations.md) and
[methodology.md](methodology.md).
