# Models & Head Basis Assets

## 1. MediaPipe Edge Models (Apache-2.0)

1. **`face_landmarker.task`** (Google Face Landmarker float16 v1, 468 2D/2.5D landmarks)
   - Source: [Google MediaPipe model storage](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)
   - SHA-256: `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`

2. **`pose_landmarker_lite.task`** (Google Pose Landmarker Lite float16 v1, 0° to ±90° profile nose/eyes/ears/mouth/shoulders)
   - Source: [Google MediaPipe model storage](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task)
   - SHA-256: `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a`

3. **`selfie_multiclass_256x256.tflite`** (Google Selfie Multiclass Image Segmenter 256×256, 6 classes: bg, hair, body/neck skin, face+ear skin, clothes, accessories)
   - Source: [Google MediaPipe model storage](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite)
   - SHA-256: `c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0`

## 2. Full Head + Ears + Neck Parametric Basis (MIT License)

- **`ict_head_neck_basis.npz`** (11,248 outer head/ears/neck vertices, 22,288 triangles, 24 Light Stage identity PCA modes, 5-joint FLAME-compatible LBS rig, eyeball keepout spheres, iBUG-68 & MediaPipe-468 surface mappings)
  - Built reproducibly by [`scripts/build_head_basis.py`](../../scripts/build_head_basis.py) from [`USC-ICT/ICT-FaceKit`](https://github.com/USC-ICT/ICT-FaceKit) (`generic_neutral_mesh.obj`, `vertex_indices.json`, `identity000..023.obj`)
  - SHA-256: `bb267258bbb4701f240e9edf211ba9e5333cd81e2062c77ca11d6a6e73191a1a`

## 3. Official FLAME Drop-In Support (Optional)

[`dualvision.flame_head.load_head_basis`](../../src/dualvision/flame_head.py) also directly loads official Max Planck **FLAME** `.pkl` models (`generic_model.pkl` / `flame2023.pkl`) without `chumpy` or PyTorch (`--basis /path/to/generic_model.pkl`).
