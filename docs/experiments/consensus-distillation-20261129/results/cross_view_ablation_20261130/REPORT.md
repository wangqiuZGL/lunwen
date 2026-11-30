# Cross-view cache ablation (CPU only)

Complete development val, n=10758; fixed margin 0.02. No new training/test evaluation.

## Matched ablations without image-content projection

|Method|Acc50|Acc75|Box mIoU|Corrected|Regressed|
|---|---:|---:|---:|---:|---:|
|original|75.2742|56.6276|64.9639|0|0|
|flip|74.2424|56.0606|64.1421|499|610|
|mean|72.3462|55.0195|63.6040|153|468|
|agreement_only|75.4694|57.2969|65.3055|77|56|
|original_map|75.7483|57.4549|65.4436|120|69|
|flipped_map|75.0046|56.9530|64.7408|434|463|
|both_maps|75.7483|57.4549|65.4456|120|69|

## Cached deployed rules with image-content projection

|Method|Acc50|Acc75|Box mIoU|Corrected|Regressed|
|---|---:|---:|---:|---:|---:|
|original_clipped|75.3579|56.9158|65.1014|9|0|
|agreement_clipped|75.5438|57.5758|65.4279|80|51|
|deployed_both_clipped|75.8226|57.7338|65.5688|123|64|

## Decisions on conflicting non-directional samples

|Policy|Switches|Corrected|Regressed|Missed correctable|
|---|---:|---:|---:|---:|
|original_map|125|43|13|335|
|flipped_map|1194|357|407|21|
|both_maps|121|43|13|335|

## Paired image-cluster bootstrap

- both_vs_agreement/acc50: +0.2789 pp, 95% CI [0.13202067798030945, 0.4291044776119403].
- both_vs_agreement/acc75: +0.1580 pp, 95% CI [0.06446785274773086, 0.25561283377557087].
- both_vs_agreement/box_miou: +0.1400 pp, 95% CI [0.06671851952653637, 0.21869313969224854].
- both_vs_original_map/acc50: +0.0000 pp, 95% CI [0.0, 0.0].
- both_vs_original_map/acc75: +0.0000 pp, 95% CI [0.0, 0.0].
- both_vs_original_map/box_miou: +0.0019 pp, 95% CI [-0.0018938590670237356, 0.007091679359814783].
- both_vs_flipped_map/acc50: +0.7436 pp, 95% CI [0.20019471905006614, 1.3171469279496189].
- both_vs_flipped_map/acc75: +0.5020 pp, 95% CI [0.1093281445717688, 0.9183009384154767].
- both_vs_flipped_map/box_miou: +0.7048 pp, 95% CI [0.3069240167348341, 1.1115343107541436].
- clipping_only/acc50: +0.0837 pp, 95% CI [0.02793803346544564, 0.14878912621351137].
- clipping_only/box_miou: +0.1375 pp, 95% CI [0.11790791418685403, 0.1594001192138877].
- verification_beyond_agreement_and_clipping/acc50: +0.2789 pp, 95% CI [0.13202067798030945, 0.4291044776119403].
- verification_beyond_agreement_and_clipping/box_miou: +0.1409 pp, 95% CI [0.06737449391670444, 0.21964344005712555].

## Limits

- Repeatedly explored official val: descriptive, not independent confirmation.
- Fixed checkpoint only; no training-seed uncertainty.
- New single-map ablations omit image-content projection in EVERY compared arm; cached deployed projection shown separately.
- Threshold .02 unchanged; no threshold search and no test reads.
- GT only evaluates outcomes; never changes selection.
- Box IoU outcome is not an instance-identity annotation.
