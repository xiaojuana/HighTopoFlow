# Third-party notices

This review snapshot derives from CP-Composer and PepGLAD research code. The inherited root license is reproduced unchanged in [LICENSE](LICENSE), including Copyright (c) 2024 THUNLP. No new project-wide license has been assigned to the authors' contributions.

| Component | Attribution and applicable license | Included notice |
| --- | --- | --- |
| Inherited peptide model, data interfaces and adaptive multichannel EGNN utilities | CP-Composer / PepGLAD / dyMEAN lineage, covered by the inherited source-tree MIT notice where no separate header applies | LICENSE and original source headers |
| Protein backbone and side-chain geometry, residue constants | Generate Biomedicines, Inc., Chroma, Apache-2.0 | licenses/Chroma-Apache-2.0.txt and original copyright headers |
| Radial basis implementation | Facebook, Inc. and its affiliates, MIT, as stated in its source header | licenses/RadialBasis-MIT.txt and original header |
| Variadic tensor utilities | TorchDrug, Apache-2.0, attributed by the inherited function documentation | licenses/TorchDrug-Apache-2.0.txt and function attribution |

Source references include CP-Composer (the inherited project README identifies the ICML 2025 paper), [PepGLAD](https://github.com/THUNLP-MT/PepGLAD), [Chroma](https://github.com/generatebio/chroma) and [TorchDrug](https://github.com/DeepGraphLearning/torchdrug).

The numerical rotamer template table described in the inherited source as Dunbrack-derived is excluded because its data redistribution permission has not been established. The regularization code accepts an authorized external JSON mapping through HIGHTOPOFLOW_ROTAMER_JSON. The mapping uses three-letter residue names and lists of chi angles in degrees. No table or replacement numerical data is shipped.

Python dependencies in requirements.txt are installed separately under their own licenses. Their distributions, weights and datasets are not bundled. DockQ, Rosetta and external structural datasets are excluded. The optional text-guidance branch requires a separately obtained text encoder under its provider's terms.

Release modifications include package-qualified imports, public model names, English documentation, removal of standalone diagnostics and an external interface for the excluded rotamer table. Mathematical operations in retained core functions are preserved. The authors must confirm ownership of their additions and the final publication license before publishing this review snapshot.
