# Contributing

Bug reports, feature requests and pull requests are all welcome.

## Reporting a problem or suggesting a feature

Open an [issue](https://github.com/sampreethsharma7/AntennaSurrogateStudio/issues)
and pick the bug-report or feature-request template. For a bug, include the
Studio version shown in the sidebar, your operating system and Python version,
and the steps that reproduce it. Leave out confidential geometry and data, and
never paste an API key.

## Getting help

Start with [INSTALL.md](INSTALL.md) for setup and [USER_MANUAL.md](USER_MANUAL.md)
for how each page works. If neither answers your question, open an issue.

## Proposing a change

1. For anything larger than a small fix, open an issue first and describe what
   you want to change, so the approach is agreed before you write it.
2. Fork the repository and create a branch from `main`.
3. Make the change, following the rules in the sections below: the GUI
   contract, the tests and the documentation.
4. Run the suite: `python -m unittest discover -s tests`.
5. Open a pull request against `main`. Say what the change does and how you
   checked it. CI then runs the full suite on Windows.

Leave the version number, `CHANGELOG.md` and `CITATION.cff` as they are; the
maintainer updates them when cutting a release. Describe any user-visible
change in the pull request so it reaches the changelog.

The project has one maintainer, so a review can take a while.

Contributions are accepted under the project's license. By opening a pull
request you agree that your contribution is licensed under the
[Apache License 2.0](LICENSE), as its section 5 describes.

Everything below applies to anyone working on the code, including the author
and any automated tooling.

## The GUI contract

The Studio ships a written description of its own interface,
[`snowbuddy/BLIND_GUI_READ.md`](snowbuddy/BLIND_GUI_READ.md), which records every
visible label, navigation path, dialog and user-facing state, pinned to the
SHA-256 of the UI source files it describes. A test enforces that the recorded
hashes match the source, so the description cannot silently drift away from the
application.

Any change that touches `studio/ui.py`, `studio/theme.py`, visible labels,
navigation, layout, dialogs, user-facing states or interaction behaviour must
update that file **in the same change**:

1. Correct every affected description in `BLIND_GUI_READ.md`.
2. Recompute the SHA-256 of each UI source file it records.
3. Replace the recorded hash values at the top of the file.
4. Run the suite: `python -m unittest discover -s tests`.

**Do not weaken or remove the GUI-contract test to get a change through.** If the
test fails, the description is out of date — fix the description. The test
existing is the only reason the description can be trusted.

Changes to SnowBuddy's identity, tone, scope or response rules must also update
[`snowbuddy/SNOWBUDDY_CHARACTER.md`](snowbuddy/SNOWBUDDY_CHARACTER.md).

## Tests

```sh
python -m unittest discover -s tests
```

The suite covers surrogate training, persistence, geometry, CAD construction,
CST export, excitation, engineering checks, UI behaviour and rollback safety.
Several GUI modules skip automatically where no display is available, so a run
that reports skips on a headless machine is expected; a run that reports
failures is not.

## Continuous integration

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs the full suite on
**`windows-latest` with Python 3.12** for every push and pull request.

It runs on Windows rather than the cheaper Linux default on purpose. The GUI
tests gate on `os.name == "nt" or sys.platform == "darwin" or $DISPLAY`, so on a
stock Linux runner every Tk test would skip and the job would report a green run
with the entire UI coverage missing.

**Nothing is skipped in CI, and the job enforces that.** On a healthy Windows
machine the suite skips zero tests, so the workflow counts skips in the verbose
output and fails if there are any. A skipped test is invisible in an exit code,
and silently losing the GUI and VTK coverage is exactly the failure this job
exists to prevent. If some skip ever becomes genuinely unavoidable, add it to
that step deliberately, with a comment naming the missing software.

**No external service is required**, and none is configured:

| Dependency | Why CI does not need it |
| --- | --- |
| CST Studio Suite | `test_cst_native_history.py` patches `win32com.client.DispatchEx` and `pythoncom`; no COM server is contacted. The `.bas` adapter is pure text generation. |
| Ollama | `test_assistant.py` patches `urllib.request.urlopen` with a local fake. |
| Gemini / Groq / OpenRouter keys | `test_antenna_llm_planner.py` writes throwaway `.env` fixtures with dummy values and asserts the missing-key errors. No request leaves the runner. |
| A GPU vendor driver | The workflow provisions Mesa's software OpenGL on the runner, so the **offscreen** `vtkRenderWindow` that the builder-page tests create renders without one. See the note below. |

The complete verbose log is uploaded as the `test-output-windows-py312`
artifact on every run, including failures, so a red build can be diagnosed
without rerunning it.

**Software OpenGL on the runner.** GitHub's Windows images have no GPU, and
Microsoft's `opengl32.dll` in `System32` is a GDI stub capped at OpenGL 1.1.
VTK 9.7 needs 3.2 or newer. An earlier revision of this file guessed that the
builder-page tests would survive that, because their assertions count actors
rather than pixels; they did not. `vtkWin32OpenGLRenderWindow` could not find a
usable pixel format, VTK fell back to `vtkOSOpenGLRenderWindow`, no `osmesa.dll`
was present, and the process died partway through the suite.

The workflow now provisions Mesa's software WGL implementation: `opengl32.dll`
and `libgallium_wgl.dll` from a version-pinned, SHA-256-verified
[mesa-dist-win](https://github.com/pal1000/mesa-dist-win) release, copied into
the interpreter's own directory, which the Windows loader searches ahead of
`System32`. `GALLIUM_DRIVER=llvmpipe` picks the software rasteriser, which
reports OpenGL 4.6 Core. A dedicated step renders a frame and fails the job
unless VTK really did bind Mesa, so a provisioning regression is reported as
itself instead of as a crash in an unrelated test.

This affects the runner only. Nothing is added to the repository, and a normal
Windows installation is unchanged: on a real desktop VTK uses the GPU driver
that is already there.

## Documentation

User-facing documents are expected to describe what exists today:

- [`README.md`](README.md) — overview, install, scope of each half of the tool
- [`USER_MANUAL.md`](USER_MANUAL.md) — page-by-page operating instructions
- [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) — current product boundaries
- [`CHANGELOG.md`](CHANGELOG.md) — one entry per release
- [`CITATION.cff`](CITATION.cff) — citation metadata; its `version` and
  `date-released` must match each release, because GitHub and Zenodo read them

If a change adds a user-visible control, alters an exported artifact, or removes
a limitation, update the affected document in the same change and make sure it
reaches the changelog: the maintainer writes the entry, and a pull request from
anyone else says so in its description. Historical defect registers and development stage notes do not
belong in `docs/`; they live in the commit history.
