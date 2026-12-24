# Architecture and interfaces

## Model call graph

HighTopoFlow extends LatentFlowModel and composes an autoencoder with ConditionalFlowMatching. Training calls autoencoder.encode without gradients, builds receptor and peptide latent inputs, invokes the conditional flow loss, and returns the sequence and structure loss tuple consumed by LDMTrainer. Sampling builds the same context, integrates the conditional velocity field and calls autoencoder.test to decode sequence and coordinates. Training freezes all autoencoder parameters.

The ordinary AutoEncoder, AutoEncoderEnhanced and AutoEncoderSidechainEnhanced classes remain available because the checkpoint and decoder paths reference their interfaces. Additional inherited graph layers are retained when their dynamic or subclass use cannot be ruled out. They are not separate public models.

## Tensor contract

N is the total number of residues across a batch, B is the number of complexes, C is the atom-channel count, D is the sequence-latent width, and K is the coordinate-latent channel count. Widths are configured externally.

| Input or intermediate | Shape | Meaning |
| --- | --- | --- |
| X | (N, C, 3) | Atom coordinates, conventionally 14 channels in the all-atom dataset |
| S | (N,) | Residue vocabulary indices, including special tokens |
| mask | (N,) | Boolean peptide-generation mask |
| position_ids | (N,) | Residue positions supplied to the positional embedding |
| lengths | (B,) | Number of residues in each complex, summing to N |
| atom_mask | (N, C) | Valid atom channels |
| L | (B, 3, 3), optional | Per-complex spatial normalization factor |
| H | (N, D) in the assembled flow context | Sequence-latent or receptor features |
| Z | (N, K, 3) for encoded peptide residues | Coordinate latents |
| atom_gt | (N, 20), when assembled | Structured amino-acid conditions |
| guidance_edges | tuple or list of tensors | Constraint residue pairs and target distances |

The autoencoder encodes generated residues while retaining receptor context. Exact masks and channel filling are defined in autoencoder/model.py and conditional_model.py. autoencoder.test returns peptide coordinates, residue identities and per-residue sequence likelihood information. The dataset collate function concatenates residues and emits lengths for reconstructing batch membership. Check each method signature before passing optional arguments.

## Flow matching and conditions

The retained continuous interpolation is x_t = (1 - t) x_0 + t x_1, with target velocity x_1 - x_0. It is applied to sequence and coordinate latents with the implementation's configured normalization and losses. The model predicts a joint velocity field. Condition dropout supplies unconditional training examples. Classifier-free mixing uses v_uncond + w (v_cond - v_uncond). Euler and Heun integration paths are retained. Geometry-energy gradients are an optional, separately configured sampling term.

The residue vocabulary includes special symbols. Structured conditions use a separate dense 20-amino-acid order. conditions.py performs the conversion and rejects invalid condition indices. A raw vocabulary id must not be used directly as a dense condition id. Mixed-topology dataset sidecars route each example to its configured condition.

## Decoder and geometry

Encoder and decoder computations use the inherited adaptive multichannel equivariant network. Chroma-derived frame, backbone and side-chain builders remain as licensed implementation components. Side-chain regularization compares periodic chi-angle differences to external rotamer templates. The template loader requires an authorized JSON mapping and does not provide numerical templates.

The final downstream refinement pipeline is unavailable. Its stage ordering, acceptance criteria and fallback policy are not inferred from the decoder utilities. No replacement final-refinement implementation is supplied.

## Fine-tuning and configuration

Fine-tuning uses model-weights-only initialization through the shared checkpoint loader. The verified adaptation trains the flow and latent projection/position parameters while the autoencoder remains frozen. The separate trainer resume path can restore optimizer state. Those are distinct entry options. Dataset content, full optimizer schedules and experiment-specific hyperparameter combinations are outside this review release.

The optional FAPE loss, alternative guidance schedules, generic encoder variants and compatibility helpers remain where imported or dynamically selected. Their presence does not imply that every option was enabled in the reported experiment.

## Evaluation contracts

matched_success accepts a row with raw_pdb, ligand_chain, target_id, generation_seed and optional generated_sequence. It tests the inherited carbonyl-carbon geometry for the selected topology. evaluate also uses target_order and candidate_index, returns per-candidate success and numerator/denominator summaries, and expects the caller to validate complete candidate groups. Pass@1 identifies the caller-specified first_seed. calculate_kl uses reference structures and distributions supplied externally. The historical evaluate_kl module uses a different evaluation convention.

The original standalone experiment drivers and provenance constants are excluded. No AF3 model, prediction workflow or independently verified final confidence-extraction convention is supplied.
