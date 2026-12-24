# HighTopoFlow

## Project Overview

HighTopoFlow is a framework for conditional cyclic-peptide sequence and structure design. This is a review-stage source snapshot prepared for a Journal of Cheminformatics submission. It exposes the verified neural framework and selected evaluation implementations. It does not provide complete reproduction of the paper experiments.

## Method Overview

A peptide autoencoder maps residue identities and atomic coordinates into sequence and coordinate latents. A conditional equivariant velocity field learns a continuous flow in that latent representation. Structured residue and distance conditions support stapled, head-to-tail, disulfide and bicyclic peptide designs. Sampling combines classifier-free guidance, numerical ODE integration and optional geometry-energy guidance. The decoder reconstructs peptide sequence and full-atom coordinates.

Fine-tuning uses the same generator architecture and a frozen autoencoder. The final downstream geometry-refinement pipeline is unavailable in this snapshot. Existing local backbone and side-chain utilities are retained as components of the decoder, and do not establish the missing final refinement policy.

## Repository Structure

- [hightopoflow/model.py](hightopoflow/model.py) exposes the HighTopoFlow model.
- [hightopoflow/models](hightopoflow/models) contains the encoder, decoder, velocity network and conditional flow.
- [hightopoflow/data](hightopoflow/data) contains memory-mapped dataset interfaces and topology routing.
- [hightopoflow/geometry](hightopoflow/geometry) contains geometry-energy guidance.
- [hightopoflow/evaluation](hightopoflow/evaluation) contains topology, KL, clash, sequence and structure metrics.
- [hightopoflow/training](hightopoflow/training) contains training and checkpoint management.
- [scripts](scripts), [tests](tests) and [docs/architecture.md](docs/architecture.md) provide entry points, lightweight checks and tensor interfaces.

## Installation

Use Python 3.10 or later. The code requires PyTorch, torch-scatter and the Python packages in [requirements.txt](requirements.txt). Choose mutually compatible PyTorch and torch-scatter builds for the target platform. The dependency list is derived from source imports and is not a pinned reproduction environment.

```bash
python -m pip install -r requirements.txt
```

Run the commands below from the repository root. Text guidance is optional and uses transformers only when an explicit text prompt is supplied. Dataset and model imports do not download an encoder.

## Configuration

[configs/example.yaml](configs/example.yaml) documents the external configuration interface. Required values are null. It is an incomplete example, not a paper training configuration. Architecture widths, latent settings, optimization choices, loss weights, data locations and checkpoints must be supplied consistently by the user.

```bash
python -m scripts.check_config --config configs/example.yaml
```

This command reports required fields and exits with status 2 for the example. It does not construct or run a model. It checks placeholder completeness only.

## Model Architecture

The public model class is HighTopoFlow. The autoencoder contains both encode and decode methods. ConditionalFlowMatching predicts joint sequence-latent and coordinate-latent velocities using receptor context, topology conditions and an equivariant graph network. The implementation retains its original computational defaults as source interfaces. Those defaults do not identify the final experiment settings. Tensor dimensions, equations and module calls are described in [docs/architecture.md](docs/architecture.md).

## Usage

Lightweight checks require no checkpoints or experimental data.

```bash
python -m unittest discover -s tests
python -m scripts.finetune --help
```

The training and generation entries preserve the underlying research workflow. The following commands require an independently supplied complete configuration, data and compatible checkpoints. Replace every placeholder before use. No trained model is bundled.

```bash
python -m scripts.train --config CONFIG --gpus -1 --seed SEED
python -m scripts.finetune --config CONFIG --gpus -1 --seed SEED
python -m scripts.generate --config CONFIG --ckpt CHECKPOINT --gpu -1 --save_dir OUTPUT
```

Fine-tuning requires load_ckpt for weights-only initialization. Optimizer-state resume uses the training entry. Public Python package and class names have changed, so historical full-object checkpoint pickles cannot be assumed compatible. Checkpoint conversion and end-to-end execution have not been validated.

Rotamer regularization requires a separately authorized JSON template mapping referenced by HIGHTOPOFLOW_ROTAMER_JSON. The corresponding data table has been excluded. Disabling a model feature to avoid this input would change the configured model and is not a reproduction procedure.

## Evaluation

The matched evaluator in [hightopoflow/evaluation/matched.py](hightopoflow/evaluation/matched.py) retains geometric success, Pass@1, Pass@5 and KL functions from the matched experimental evaluator. Call evaluate with a complete, validated five-candidate group per target and an explicit first_seed. It retains the original aggregation behavior and assumes the caller validates candidate coverage. calculate_kl requires external reference indices and structures. The distribution helper retains amino-acid exclusion and dihedral histogram calculations.

The separate inherited evaluate_kl module implements a historical CP-Composer evaluation convention. Its geometric thresholds differ from the matched evaluator. Use the matched module for the matched protocol and label other conventions explicitly. Sequence-diversity clustering, amino-acid recovery, RMSD and chemical-clash utilities are included. AF3 prediction and a verified final AF3 extraction pipeline are not included.

No actual candidate outputs, peptide sequences from experiments, reference structures or experimental statistics are bundled. Synthetic checks validate interfaces and selected numerical properties, and do not measure paper performance.

## Code and Model Availability

This release contains the verified neural source and selected metric functions. Pretrained checkpoints, full training configurations and non-public experimental data are not provided. Final downstream geometry refinement and its acceptance/fallback logic require additional verified source. Rotamer data require separate permission. These omissions prevent complete reproduction of the reported pipeline. No weight-release date is promised.

## Acknowledgements

The implementation builds on CP-Composer, PepGLAD and their equivariant protein-model utilities. Protein geometry components derive from Chroma, radial basis code carries Facebook attribution, and variadic utilities cite TorchDrug. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

The inherited [LICENSE](LICENSE) and component-specific notices in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) are retained. No additional license has been assigned to the authors' contributions. Final author and license review are required before publication.
