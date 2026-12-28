# RGBT-MOT: Spatial-Based Cross-Modal Trajectory Association for Unaligned RGB-T Multi-Object Tracking



## Method Pipeline:

Our RGBT-MOT including EDTA, SCTA and CDKF. First, EDTA associates detections and trajectories within each sub-tracker. Second, SCTA links cross-modal trajectories. Third, CDKF updates the cross-modal trajectories, yielding the state of each object at frame *n*.

## Data Preparation:

RGBT MOT25 dataset: [link](https://pan.baidu.com/s/1jinEbjznPMXGfAFBJWDCwQ?pwd=2uvw)

Detection results for test set with yolox_x:  [link](https://pan.baidu.com/s/1vxgdQD_9-fNOgAGyA1Ndkg?pwd=ikhp)

## Tracking：

1. Download the corresponding data, and put them into correct paths;

2. Run:

   ```
   cd ./tracking
   python rgbt_track.py
   ```

   

## Evaluating：

 Please refer to [TrackEval](https://github.com/JonathonLuiten/TrackEval) for the evaluation of tracking results.


## Visualization:

### Video 1 — Comparison between StrongSORT and RGBT-SORT

https://github.com/user-attachments/assets/ea337108-32ee-4ec4-b9b9-4d735e34418c

[Download original video](https://github.com/yiding-wang1/RGBT-MOT/releases/download/videos/StrongSORT_vs_RGBT_SORT_en.mp4)

### Video 2 — Tracking results of RGBT-SORT

https://github.com/user-attachments/assets/fc386914-f48d-4fdf-aa3c-0061117f2c8d

[Download original video](https://github.com/yiding-wang1/RGBT-MOT/releases/download/videos/RGBT_SORT_en.mp4)

## Acknowledgments:

A large part of the codes are borrowed from [BoxMOT](https://github.com/mikel-brostrom/boxmot). We thank for their excellent work.



