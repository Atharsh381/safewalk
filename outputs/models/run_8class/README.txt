run_8class - trained 8-class R3D-18 detector
============================================

PRESENT in this folder:
  history.json   per-epoch training/validation curve (15 epochs)
  README.txt     this file

NOT PRESENT: best.pt / last.pt / splits.json
  The trained weights (~143 MB each) are not distributed in this archive.
  They are produced by training, which requires the UCF-Crime video corpus
  and a GPU. Nothing else in PedSafe needs them: the server, router, demo
  and run_evaluation.py all work from the pre-computed detections in
  data/cities/bengaluru.json.

To regenerate the weights (~8 min on a Kaggle T4):
  python -m pedsafe.detection.train \
      --data <flattened UCF-Crime root with the 8 class folders> \
      --out  outputs/models/run_8class
  python -m pedsafe.detection.evaluate \
      --checkpoint outputs/models/run_8class/best.pt \
      --splits     outputs/models/run_8class/splits.json

Training is seed-fixed and reproduced identically across two separate runs
(val macro-F1 0.502 @ epoch 15 both times).

Recorded test results: accuracy 0.575, macro-F1 0.564, balanced acc 0.577.
