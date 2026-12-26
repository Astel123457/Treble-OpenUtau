# Treble NLSF Synthesizer

A real-time physical voice simulator and singing synthesizer, built on
Titze (2008), *Nonlinear source–filter coupling in phonation: Theory*
(JASA 123(5), 2733–2749).

## Start

- Windows: double-click `launch-windows.bat`
- macOS: double-click `launch-mac.command` (right-click → Open if your
  Mac warns about the developer)
- Linux: run `./launch-linux.sh` once; afterwards a Treble NLSF icon appears
  in the application launcher

First start only: the launcher checks for Python 3.10+ and the required
packages, asks the user to install any missing packages, and then installs them into a local
`.venv` folder. After that, it just opens the UI.

If no suitable Python is found, install one from https://www.python.org/downloads/
(on Windows, tick "Add Python to PATH" during setup) and run the launcher again.

## In the UI

- Live tab: You can play around with the voice live! Similar to The Pink Trombone,
  you can play around with voice parameters and directly mess with the vocal tract.
  since the synthesizer supports x-sampa and IPA, you can make the synthesizer pronounce
  basically anything you can think of.
- Score tab: open a score file (try `examples/scores/sakura.txt`), play and
  edit it. Or, create your own
- Voiceprint: fit a voice profile straight from an OpenUtau voicebank
  folder. Profiles are saved and usable by scores and the OpenUtau Treble renderer.

## Requirements

Python 3.10+, and for audio output a working sound device. Everything else is installed automatically on first start.
