# Image observations (not source images)

`real-observations.jsonl` contains three numeric observations taken directly from the pinned OpenCV Zoo networks: the full photograph, an upper-body crop `image[120:450,200:800]`, and a tighter crop `image[130:390,345:700]`. Coordinates are in the original pixels of each crop; X/Y and relative-depth evidence are separate. The three records represent independent trials, not consecutive motion frames. Use `replay.py ... --freeze 90`. Units and interpretation: [full-body check](../../../docs/full-body-check.md).

Public inputs used locally for reproducibility:

- [MediaPipe pose.jpg](https://storage.googleapis.com/mediapipe-assets/pose.jpg), 1000×667; SHA-256 `c8a830ed683c0276d713dd5aeda28f415f10cd6291972084a40d0d8b934ed62b`.
- [TensorFlow.js dance_input.gif](https://raw.githubusercontent.com/tensorflow/tfjs-models/c731b9ebbd6f4c9e8bf99b0df76bbdbf9c25b07f/pose-detection/assets/dance_input.gif), 42 frames / 600×338; `cc82c12b77d9f7e25ffa5a4c4d120d9b817ede04704abe63715d990a70b4b715`. Used by the [MoveNet tutorial](https://www.tensorflow.org/hub/tutorials/movenet).
- [TensorFlow Models jumpingjack.gif](https://raw.githubusercontent.com/tensorflow/models/f8af2291cced43fc9f1d9b41ddbf772ae7b0d7d2/official/projects/movinet/files/jumpingjack.gif), 13 frames / 300×300; `e49b868256754cc0fc2d0fdd02ca70f3f22547ffbaf2077c2ff5a12ff179fae2`. Both videos are silent image sequences.

No public example is downloaded by the app, installer, or tests. Example media have their own terms, separate from the model licenses. For the regression tests that assume these pixels, use the named photograph; use recordings you are entitled to use for other comparisons.
