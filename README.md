<p align="center">
  <img src="https://raw.githubusercontent.com/tsilva/course-aiml-autoencoders/main/logo.png" alt="AI/ML Course: Autoencoders" width="480" />
  <br />
  <!-- repo-tagline:start -->
  <strong>🧪 Learn autoencoders by predicting, running, and inspecting experiments 🧪</strong>
  <!-- repo-tagline:end -->
</p>

<p align="center">
  <a href="https://github.com/tsilva/course-aiml-autoencoders/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://img.shields.io/github/actions/workflow/status/tsilva/course-aiml-autoencoders/ci.yml?branch=main&amp;label=CI" alt="CI workflow status on main" /></a>
  <a href="https://github.com/tsilva/course-aiml-autoencoders/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%E2%80%933.13-blue" alt="Python 3.11–3.13" /></a>
  <a href="https://github.com/tsilva/course-aiml-autoencoders/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT license" /></a>
</p>

Learn autoencoders, VAEs, and VQ-VAEs through 14 executable Python notebooks.
Predict what an experiment will do, run it, and inspect the result.

## Curriculum

[Open Lesson 00 in Colab](https://colab.research.google.com/github/tsilva/course-aiml-autoencoders/blob/main/course/notebooks/00-laboratory.ipynb).
Run **Set up the course**, then follow the encoder, bottleneck and decoder
cells to see how the model reconstructs an image. The
[curriculum](https://github.com/tsilva/course-aiml-autoencoders/blob/main/docs/curriculum.md)
links all 14 lessons in order.

## Run locally

With Python 3.11–3.13 and uv, run from the checkout:

```bash
uv sync --frozen
uv run --frozen python -m jupyterlab course/notebooks/00-laboratory.ipynb
```

Open the printed URL. Lessons default to short CPU runs. Fashion-MNIST
downloads on first use, and experiment output stays under `runs/`.

See the [course guide](https://github.com/tsilva/course-aiml-autoencoders/blob/main/course/README.md)
for experiments and authoring and
[troubleshooting](https://github.com/tsilva/course-aiml-autoencoders/blob/main/course/TROUBLESHOOTING.md)
for setup or training problems.

## License

[MIT License](https://github.com/tsilva/course-aiml-autoencoders/blob/main/LICENSE).
