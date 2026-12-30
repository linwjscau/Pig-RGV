> **The full dataset and code will be publicly available upon publication.**<br>
> This preview includes annotated example frames, five animated clips, and an outline of the reproduction workflow.

# Skeletal Relation-Guided Visual Evidence Learning for Fine-Grained Pig Social Behavior Recognition

Pig social behavior recognition is a challenging fine-grained image and video understanding problem. The similar appearance of pigs and frequent occlusions can obscure the subtle spatiotemporal differences among interaction patterns. To address these challenges, we propose a framework called **Skeletal Relation-Guided Visual Querying (SRGVQ)**. It uses body-part relations between pigs to determine where to look in RGB frames and which local visual features to extract.

Extensive and rigorous experiments demonstrate that SRGVQ achieves state-of-the-art macro-F1 while maintaining a highly compact model size.

## Dataset

The full dataset contains **500 clips** with **16,028 annotated frames** from **14 recording scenes**. The footage comes from four existing collections and our own farm recordings. For each clip, we selected two pigs, cropped the frames around them, and manually annotated the visible keypoints of each pig using a 26-point layout. We kept the two identities consistent across frames and assigned one behavior label to the pair.

The five classes are fighting (95 clips), mounting (81), tail biting (86), no interaction (132), and social contact (106).

### Annotated examples

The [preview dataset](dataset/) contains **300 frames** from one clip per class. Red and blue identify the two annotated pigs. Each GIF shows all frames in sequence over **eight seconds**.

| No interaction | Social contact |
| :---: | :---: |
| [<img src="assets/previews/no_interaction.gif" width="357" alt="Two pigs close together without interacting, with red and blue pose overlays">](assets/previews/no_interaction.gif) | [<img src="assets/previews/social_contact.gif" width="357" alt="Social contact between two pigs, with red and blue pose overlays">](assets/previews/social_contact.gif) |
| [98 frames](dataset/no_interaction/gs_k_no_interaction/d_1/) · `gs_k / d_1` | [35 frames](dataset/social_contact/gs_i_social_contact/f_10/) · `gs_i / f_10` |

| Fighting | Mounting | Tail biting |
| :---: | :---: | :---: |
| [<img src="assets/previews/fighting.gif" width="229" alt="Fighting between the two annotated pigs">](assets/previews/fighting.gif) | [<img src="assets/previews/mount.gif" width="229" alt="One pig mounting the other, with the forelegs marked">](assets/previews/mount.gif) | [<img src="assets/previews/tailbite.gif" width="229" alt="Tail biting, with one pig’s head near the other pig’s tail">](assets/previews/tailbite.gif) |
| [51 frames](dataset/fighting/gs_e_fighting/e_12/) · `gs_e / e_12` | [43 frames](dataset/mount/gs_i_mount/h_18/) · `gs_i / h_18` | [73 frames](dataset/tailbite/gs_e_tailbite/f_1/) · `gs_e / f_1` |

<details>
<summary><strong>Keypoint layout and body-part relations</strong></summary>

We group the 26 keypoints of each pig into seven parts. Indices start at zero.

| Body part | Keypoint indices | Landmarks |
| --- | --- | --- |
| Head | 0–4 | Snout, left and right ears, left and right eyes |
| Neck and shoulders | 5, 6, 17, 18 | Left and right shoulders, neck, central shoulder landmark |
| Forelegs | 7–10 | Left and right elbows and front paws |
| Trunk | 19, 20 | Two points on the dorsal midline |
| Hip | 11, 12, 21, 22 | Left and right hips and two hip midline points |
| Hind legs | 13–16 | Left and right knees and hind feet |
| Tail | 23–25 | Base, middle, and tip of the tail |

Either pig can be the source. Its head or forelegs can query any of the other pig’s seven parts. This gives **28 directed pairs** per frame (2 directions × 2 source parts × 7 target parts). The same candidate set is used for every behavior.

</details>

## How to use

### Clone

```bash
git clone https://github.com/linwjscau/Pig-RGV.git
```

### Dependencies

SRGVQ uses Python, PyTorch with CUDA, and MMAction2. Both backbones start from Kinetics-400 pretrained weights. The full release will include the environment specification and fold configurations.

### Preprocessing

1. Match each RGB frame to its keypoints and visibility scores. Preserve the order of the two pigs within each clip. Link the RGB paths, pose annotations, and behavior label by clip ID.
2. Use the three predefined folds. Each recording scene belongs to exactly one test fold. Exclude that fold’s test scenes from training and validation.
3. Divide each clip into 32 equal temporal segments. Draw one frame per segment during training and use the segment centers at evaluation. Both branches use the same frame indices.
4. Build 26-channel pose heatmaps on a 64 × 64 grid and retain separate part masks for each pig. Apply the same geometric transforms used for the RGB frames to the original keypoints so that the relation anchors align with the 224 × 224 RGB input.

### Training and evaluation

1. Train the PoseConv3D skeletal branch and the SlowOnly visual stem and first stage jointly for 210 epochs per fold.
2. Select the checkpoint with the highest validation macro-F1 for each fold. Break ties in favor of the earlier epoch.
3. Evaluate each held-out clip once using a single temporal and spatial view. Pool all 500 predictions across the three folds before computing accuracy and macro-F1.
