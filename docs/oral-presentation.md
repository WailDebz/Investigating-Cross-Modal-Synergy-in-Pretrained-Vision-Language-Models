# Ten-minute oral presentation guide

The editable slide deck is in `deliverables/project-oral-presentation.pptx`. Both
students should rehearse the interpretation in their own words and check every
number against `docs/phase-2-final-results.md` and the generated tables before
presenting. The speaking roles below are a suggestion for an even split.

| Slide | Target time | Presenter | Main point |
|---|---:|---|---|
| 1. Title | 0:30 | Wail | State the research question and the controlled benchmark. |
| 2. XOR question | 1:00 | Wail | Explain why one modality alone cannot determine C. State H1, H2 and H3. |
| 3. Protocol | 1:00 | Walid | Explain matched IDs, oracle, three seeds and validation/test separation. |
| 4. H1 | 1:30 | Wail | Compare late and linear heads with MLP and bilinear; cite the operand probes. |
| 5. H2 | 1:15 | Walid | Show that scratch wins at 150 labels and explain the 4 × 4 image grid. |
| 6. H3 | 1:30 | Wail | Compare frozen and adapted CLIP within colour and orientation; give compute cost. |
| 7. Controls | 1:00 | Walid | Explain scratch early/intermediate/late and the negative zero-shot baseline. |
| 8. Ablations | 0:45 | Walid | Connect missing-modality accuracy to XOR; distinguish extraction from training time. |
| 9. Conclusion | 1:00 | Both | State what this synthetic experiment establishes and one limit each. |

Total: approximately 9 minutes 30 seconds, leaving a short transition before
questions. Aim to finish the final slide before the 10-minute limit.

## Questions to rehearse

1. **Why did late fusion fail?** It combines unimodal decisions. Each modality
   alone is uninformative about XOR, even though its operand remains decodable.
   A nonlinear joint head can model the interaction. The late arm also uses
   disjoint training subsets for fitting and calibration.
2. **Why did scratch beat frozen CLIP with few labels?** The scratch grid keeps
   the synthetic position cue. The frozen representation contains a readable
   cue, but learning the interaction from it took more examples in this setup.
3. **Is 0.917 above the oracle?** The scratch study uses a 500-example test
   subset, whose oracle is 0.914. The difference is within seed and sample
   variation; do not claim a model beats the oracle mechanism.
4. **What does a near-50% zero-shot score mean?** The fixed prompts did not
   recover the blob side from these synthetic images. It does not show that
   every prompt or every zero-shot model would fail.
5. **How did you avoid test-set tuning?** Model epochs and learning rates were
   selected on validation. The test split was used for final evaluation. The
   colour/orientation probe design used validation, not test labels.
6. **What would you test next?** A second pretrained encoder and several data
   splits would test whether the findings extend beyond this checkpoint and
   synthetic sample.
7. **Why did adaptation hurt orientation?** Under the declared three-epoch
   recipe, the adapted model stayed near chance on validation and test. The
   gradient audit confirms encoder weights changed, but this experiment does
   not isolate why performance fell. The head also keeps the initial frozen
   feature scaling while the encoder changes. A new rate, duration or scaling
   study would need a separate validation protocol.

The professor's policy requires an AI-use declaration. The students must own
the final analysis and answer questions themselves. The contribution statement
draft is in `docs/contributions-and-ai-use.md`.
