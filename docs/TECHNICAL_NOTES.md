# Implementation notes

## From a pair to a decision

For each view the semantic encoder emits `z`. The channel encoder maps it to a codeword with unit mean-square power. A shared task head maps both the pre-channel features and the decoder output to class scores. On the primary image benchmarks the semantic vector has 64 components and a codeword contains 16 real symbols.

| Quantity | Implementation in the loss section of the configuration |
|---|---|
| Receiver CE on the factual input | `task_weight`, normally 1 |
| Pre-channel CE on the factual input | `clean_task_weight`, normally 0.2 |
| Factual pre/post-channel JS | `effect_csd_weight`, with the pre-channel prediction detached |
| Receiver pair JS | `counterfactual_csd_weight`, with gradients through both predictions |
| Direct supervision of the edited input | `cf_task_weight`, 0 in the matched comparison and 0.5 in the full-label edited-CE arms |
| Additional group-weighted CE | `group_dro_weight`, with the ordinary factual terms retained |

See `coupled_semantic_distortion/losses/csd.py` for natural-log JS and the stop-gradient KL variant. The factor 0.25 matches the second-order expansion of the divergence. The detached target changes how gradients flow.

With shared AWGN the difference of the two received codewords equals their transmitted difference. Nonlinear decoding can still depend on the realized noise level. In the coherent Rayleigh experiment one amplitude applies to all 16 symbols. Both members of a pair share the amplitude and additive noise. The amplitude has unit second moment. Equalization divides by the known amplitude, so deep fades increase the effective noise.

## Controls and scope

The Waterbirds primary control keeps both forward passes, shared random draws and BN updates. Its target pair coefficient is zero. The treatment raises the target to 0.3. The factual consistency coefficient is 0.3 for both. Positive coefficients ramp from epochs 4 to 7. The BN variant `factual_only` still normalizes the edited batch using minibatch statistics while it suppresses updates to the running buffers.

On SyntheticShapes both views use the same rendering noise. The latent and channel draws are independent in training. The paired test metrics use common channel noise. The separate Waterbirds placement ablation compares JS before and after transmission. The noise ablation compares two training noise policies at the receiver.

The 25%-label Oxford experiment retains 735 labels and masks the other 2,203. It selects replacement textures without consulting class labels. Labeled pairs use edited CE. The unlabeled objective can use receiver JS, a thresholded pre-channel teacher, soft targets or a hybrid. Validation uses all labels and groups. The pseudo-label term is normalized by the total number of unlabeled examples in a batch.

The stability calculation in the paper concerns a fixed predictor, a bounded randomized loss and a sufficient margin for a given draw. The contamination study trains new models at each level of invalid pairs. Group information used for validation is distinct from group weighting in the training objective.
