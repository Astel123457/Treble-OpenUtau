# Treble NLSF Synthesizer

A real-time nonlinear source–filter voice simulator (after Titze 2008) with a
singing synthesizer, score sequencer and voiceprinting. This folder is the
complete, minimal program — no development tools, papers or training data.
It also ships inside the OpenUtau NLSF voicebank package.

## Start

- **Windows:** double-click **launch-windows.bat**
- **macOS:** double-click **launch-mac.command** (right-click → Open if your
  Mac warns about the developer)
- **Linux:** run `./launch-linux.sh` once; afterwards a **Treble NLSF** icon appears
  in the application launcher

First start only: the launcher checks for Python 3.10+ and the required
packages, **asks before installing anything**, and installs them into a local
`.venv` folder (internet needed). After that it just opens the UI.

If no suitable Python is found, install one from https://www.python.org/downloads/
(on Windows, tick "Add Python to PATH" during setup) and run the launcher again.

## In the UI

- **Live tab:** play the instrument — pitch, dynamics, register, vowels and
  consonants, with the vocal tract and folds animating.
- **Score tab:** open a score file (try `examples/scores/sakura.txt`), play and
  edit it.
- **Voiceprint:** fit a voice profile straight from an OpenUtau voicebank
  folder — no terminal needed. Profiles are saved and usable by scores and the
  OpenUtau NLSF renderer.

## Requirements

Python 3.10+, and for audio output a working sound device. Everything else is
installed automatically on first start.
