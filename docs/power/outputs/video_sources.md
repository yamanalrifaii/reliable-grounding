# Rule V: video-level regrouping of 2-D colonoscopy sources

Override rows: 27; rows that change a group or a flag: 27.

## CVC-ClinicDB
- test items: 20 (image-level groups in the audit: 20)
- distinct U-MRG-train frames: 100
- distance from each test frame to the nearest U-MRG-train frame: 44->5, 46->7, 79->2, 114->7, 160->1, 199->8, 208->1, 221->1, 238->3, 267->1, 278->7, 305->3, 357->1, 418->1, 444->3, 447->2, 485->3, 523->2, 578->2, 605->1
- max distance: 8 frames
- regrouped as `CVC-ClinicDB|all`; umrg_train_same_volume -> 1; mecovqa_same_volume -> 1 (test frames with a MeCoVQA exact-image match: 15)

## PolypGen
- test items: 22; with a video key in the ID: 7
- U-MRG-train video keys: 20
- newly U-MRG-train-exposed: 2: 590OLCV1_100H0008_endoscope__polyp_000.png (PolypGen|OLCV1_100H0008); 940OLCV1_100H0004_endoscope__polyp_000.png (PolypGen|OLCV1_100H0004)

## Kvasir-SEG
- test items: 22; no video or patient key in the IDs; image-level groups kept (sensitivity analysis S-video drops them).

## NeoPolyp
- test items: 21; no video or patient key in the IDs; image-level groups kept (sensitivity analysis S-video drops them).
