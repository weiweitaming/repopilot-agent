## Training
python train.py --save-path trained.pt
## Inference
Reviewed scope: Python and Torch versions, startup imports, device, checkpoint and sample.
This fixture contains placeholder files for static checks only.
python infer.py --checkpoint model.pt --input-file sample.txt
python predict.py --checkpoint trained.pt --input-file sample.txt
python predict.py --device cuda --checkpoint model.pt --input-file sample.txt
