<p align="center"><strong>English</strong> | <a href="./README_zh.md">简体中文</a></p>

# Fly Binocular Connectome Vision

Using the **MaleCNS v1.0** *Drosophila* optic lobe connectome (99,188 neurons, 12.39M directed edges), this project performs static digit recognition and binocular 3D motion and depth decoding with leaky-integrator neural dynamics and ridge readouts. An interactive Three.js visualization shows the stimuli, compound-eye inputs, and network activity for five held-out trials.

<p align="center"><img src="./assets/hero_demo.gif" alt="Binocular 3D Demo"></p>

[Live 3D Demo](https://qzqzqzqzqzq.github.io/fly-binocular-connectome/) · [Key Results](#key-results) · [Visual Walkthrough](#visual-walkthrough) · [Reproduce](#reproduce)

## Key Results

| Test task | Signed connectome | Raw pixels | Monocular right | Split-brain | Excitatory-only |
|---|---:|---:|---:|---:|---:|
| Static MNIST (5A) | **98.23%** | **85.91%** | 97.87% | 98.32% | 86.17% |
| Binocular 3D depth (5B) | **78.00%** | 72.075% | **55.70%** | 77.375% | 77.70% |

Source runs: Stage 5A `summary.json` (`ridge[].test_accuracy`) and Stage 5B `accuracies.csv` (`depth_test`). Model comparisons use ρ = 1.5. The 5B pixel baseline uses all frames from both eyes. Split-brain removes cross-hemisphere edges and keeps both eyes and both readouts. Excitatory-only takes the absolute value of the signed weights. In the matched right-readout comparison, full wiring scores 72.05%, and severed wiring scores 55.70% on depth.

## Visual Walkthrough

### Hexagonal Ommatidia Sampling & Binocular Mapping

Each eye samples the stimulus on a hexagonal lattice and feeds the samples to the corresponding L1/L2 inputs.

![Binocular hexagonal input mapping](./assets/binocular_mapping.png)

### Inter-Hemispheric & Sign Ablation Controls

The controls vary cross-hemisphere wiring and weight signs. The damage plot compares readouts under right-eye occlusion and noise.

![Comparison under right-eye damage](./assets/damage_comparison.png)
![Static MNIST comparison](./assets/static_comparison.png)

### 3D Stereo Motion Sequences

The five trajectories are rendered separately for the left and right eyes. Depth is decoded into near, middle, and far bins.

![Stereo input sequences](./assets/sample_stereo_clips.png)

## Reproduce

```text
src/       graph construction, dynamics, benchmarks, and local inference server
docs/      dependency-free static hosting entry point and five precomputed trials
assets/    figures and demonstration GIF
```

Run `python -m http.server 8000 --directory docs` and open `http://127.0.0.1:8000/` to replay the five trials. Display geometry and state traces use quantized values. Predictions and decision scores come from the original ridge decoders. The drawn body is a schematic, and the displayed positions are transformed from the connectome.

For local inference, use Python 3.11 and install the packages below. The training scripts use CUDA. Install the CUDA builds of PyTorch 2.5.1 and TorchVision 0.20.1 for your environment. Reserve tens of GB for regenerated arrays.

Download the following three Feather tables from the [MaleCNS v1.0 download page](https://male-cns.janelia.org/download/) and put them in `data/raw/`. The MNIST loader downloads its data as needed.

- `body-annotations-male-cns-v1.0-minconf-0.5.feather`
- `body-neurotransmitters-male-cns-v1.0.feather`
- `connectome-weights-male-cns-v1.0-minconf-0.5.feather`

```sh
python -m pip install -r requirements.txt
python src/build_right_optic_lobe.py
python src/build_binocular_optic_lobe.py
python src/run_stage5a_binocular_static.py
python src/run_stage5b_binocular_3d.py
python src/serve_stage5b_binocular_3d_story.py
```

Open `http://127.0.0.1:8003/` for local inference. If you already have the generated models and inputs, set `FLY_RESEARCH_ROOT` to that checkout and run the last command. The local server writes its geometry audit into this checkout's `results/`.

## Acknowledgments

Thanks to Janelia FlyEM and the MaleCNS v1.0 contributors for the [MaleCNS connectome](https://male-cns.janelia.org/) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), and to [Flyvis](https://github.com/TuragaLab/flyvis) for inspiration on connectome-constrained visual modeling. Trial stimuli use [MNIST](https://yann.lecun.com/exdb/mnist/) digits from Yann LeCun, Corinna Cortes, and Christopher J. C. Burges. Three.js and OrbitControls are distributed under their [MIT license](./docs/THREE-LICENSE.txt).

*Note: Parts of the data-processing pipeline and Three.js visualization code were developed with AI-assisted coding tools.*
