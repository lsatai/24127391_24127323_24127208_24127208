# Dropout: why removing neurons can help

An original English Manim explainer based on **Srivastava et al. (2014)**. Revised runtime: approximately **8 minutes 19 seconds**, at **1920×1080 / 30 fps**.

This revision uses typeset mathematical notation and transparent subtitle backgrounds. Slide counters, citation footers, and the closing reference chapter have been removed as requested. The training/evaluation formulas have a separate row below the network. References remain in this README and the upload description.

## Watch and edit
```
Manim/
├── dropout.py               # Manim diagrams and animations; all visuals generated in code.
├── build.py                 # Voice generation, timed captions, rendering, audio assembly,
│                            # and final video muxing.
├── storyboard.json          # Editable narration, chapter titles, visuals, and source locators.
├── narration.md             # Readable narration with chapter timestamps.
├── dropout.srt              # Standalone subtitle text and timestamps.
├── dropout.ass              # Styled subtitles used for the final video layer.
├── math_assets.py           # Generates Computer Modern vector formulas from TeX notation.
│                            # Uses Matplotlib mathtext for uncached formulas.
│                            # Optional: DROPOUT_USE_LATEX=1 enables Manim MathTex
│                            # with a configured LaTeX/dvisvgm installation.
├── dropout_core.py          # Runnable NumPy demonstration of inverted dropout;
│                            # a teaching example, not a paper reproduction experiment.
├── timing.json              # Synchronized chapter and subtitle timing.
└── assets/
    ├── *.mp3                # Reusable narration recordings.
    ├── *.words.json         # Word-boundary timestamps.
    └── math/
        ├── *.svg            # Cached vector formulas; no system TeX installation needed.
        └── *.json           # TeX notation used to generate each formula.
```
## Rebuild

Use Python 3.11–3.13. The project was tested with Python 3.13 and Manim Community 0.19.0. No separate LaTeX or FFmpeg installation is needed for the supplied project.

### Set up the Python environment

Run these commands once:

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

In VS Code, press **Ctrl+Shift+P**, choose **Python: Select Interpreter**, and select the Python interpreter inside `.venv`.

The commands below explicitly use that environment, so activating it is optional.


To reuse the included narration and generate the final 1080p video:

```powershell
.venv/Scripts/python build.py --skip-audio
```

The builder converts the included MP3 recordings to WAV, prepares the captions and timing, renders the Manim animation, and combines everything into:

```text
dropout_revised_1080p.mp4
```

After installing the dependencies, this command works without contacting the speech service.

### Other build options

Build a complete preview at 480p and 15 fps:

```powershell
.venv/Scripts/python build.py --preview --skip-audio
```

Prepare the saved narration, subtitle files, and timing without rendering:

```powershell
.venv/Scripts/python build.py --audio-only --skip-audio
```

### Regenerate the AI narration

After editing the narration in `storyboard.json`, delete the corresponding numbered `.wav` and `.words.json` files from `assets/`.

For example, if you edited the first chapter, delete:

```text
assets/00.wav
assets/00.words.json
```

Then run:

```powershell
.venv/Scripts/python build.py
```

This regenerates missing recordings and builds the complete video. It requires internet access and sends the narration text to Microsoft Edge TTS.

The default voice is `en-US-AndrewNeural`, with a speaking rate of `+5%`. To change these settings, clear the affected cached recordings and timings first, then run:

```powershell
.venv/Scripts/python build.py --voice en-US-AndrewNeural --rate "+0%"
```

The builder checks that the total duration remains between 5 and 10 minutes.

### Use your own voice

Replace the numbered chapter recordings with **mono PCM WAV files at 48 kHz**. For each recording, provide a matching `.words.json` file containing word timestamps:

```json
[
  {
    "text": "Imagine",
    "start": 0.0,
    "end": 0.45
  }
]
```

The timestamps are measured in seconds relative to the start of that chapter’s recording.

Then rebuild:

```powershell
.venv/Scripts/python build.py --skip-audio
```

The builder updates the chapter durations and captions, rerenders the animation, and assembles the final video. It generates `.srt` subtitles and styled `.ass` captions, then uses FFmpeg to burn the captions into the video with a transparent background.

## Accuracy and source mapping

- **Problem and intuition:** paper Sections 1–2. The team analogy and synthetic regression dots are original explanatory illustrations.
- **Masks, independence, per-example sampling, forward pass:** Sections 4–5. `p` consistently means **keep probability**.
- **Shared-weight ensemble viewpoint and original test scaling:** Section 1, Figure 2, and Section 7.5. Diagrams are original redrawings of the idea. Scaling preserves an individual linear contribution in expectation; it is not an exact average through an arbitrary deep nonlinear network.
- **Inverted dropout:** an equivalent implementation convention, clearly distinguished from the paper's primary train/test scaling convention. It moves the expectation correction to training.
- **L2, noise and model averaging:** Sections 1, 3 and 9. The linear-regression connection is restricted to the paper's special setting.
- **Results:** Section 6.1.1, Table 2: standard logistic network 1.60%; dropout logistic network 1.35%; ReLU dropout with max-norm, 3×1024 hidden units, 1.06%. The first two models have different architectures. The video states this caveat and does not present their difference as an isolated causal estimate.
- **Hyperparameters:** Appendix A.1 and A.4. Keep probabilities of 0.5 and 0.8 are historical starting points, not universal recommendations.
- **Training cost and limits:** Section 11 and Appendix A. The reported 2–3× training time is attributed to the authors' setting.

Primary reference:

Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever, and Ruslan Salakhutdinov. **Dropout: A Simple Way to Prevent Neural Networks from Overfitting.** Journal of Machine Learning Research 15(56), 1929–1958, 2014. https://jmlr.org/papers/v15/srivastava14a.html

Requested teaching-style references:
- 3Blue1Brown, *But what is a neural network?* https://youtu.be/aircAruvnKk
- 3Blue1Brown, *Gradient descent, how neural networks learn.* https://youtu.be/IHZwWFHWa-w
- 3Blue1Brown, *Backpropagation, intuitively.* https://youtu.be/Ilg3gGewQ5U