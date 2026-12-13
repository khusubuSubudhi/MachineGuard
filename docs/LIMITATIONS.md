- **Closed-set classifier.** There is no "unknown" or "not a bearing signal" output. A synthetic
  Gaussian-noise file was classified as `outer_race` in all 10 windows with an average confidence of
  about 0.75. Confidence cannot be used to judge whether an input is valid.
- **Amplitude dependence.** The highest-ranked global features (`peak`, `variance`, `std`,
  `peak_to_peak`) depend on signal amplitude, so recordings with a different sensor, units, gain or
  mounting may behave differently. This has not been tested.
- **Possible preprocessing artifact.** Normal recordings were resampled from 48 kHz to 12 kHz;
  fault recordings were not. Whether the model partly uses resampling traces to separate
  normal from fault has not been tested.
- **Sampling-rate support.** Only 12 kHz and 48 kHz inputs are accepted, detected from the `time` column.
- The recording-level evaluation rule (mean class score per recording) differs from the
  application's rule (majority vote with ties reported as `uncertain`).
- The shipped model is trained on all 16 recordings, so no reported figure is a test of the shipped model.
- Leave-one-recording-out keeps same-class recordings at other loads in training. It does not
  test unseen machines, sensors or fault sizes.