NEUROSTORE RECORD

Title: Neural signatures of emotion regulation.

Abstract: Emotional experience is central to a fulfilling life. Although exposure to negative experiences is inevitable, an individual's emotion regulation response may buffer against psychopathology. Identification of neural activation patterns associated with emotion regulation via an fMRI task is a promising and non-invasive means of furthering our understanding of the how the brain engages with negative experiences. Prior work has applied multivariate pattern analysis to identify signatures of response to negative emotion-inducing images; we adapt these techniques to establish novel neural signatures associated with conscious efforts to modulate emotional response. We model voxel-level activation via LASSO principal components regression and linear discriminant analysis to predict if a subject was engaged in emotion regulation and to identify brain regions which define this emotion regulation signature. We train our models using 82 participants and evaluate them on a holdout sample of 40 participants, demonstrating an accuracy up to 82.5% across three classes. Our results suggest that emotion regulation produces a unique signature that is differentiable from passive viewing of negative and neutral imagery.

Analyses (4). Each lists only what NeuroStore's extraction states; a feature it is silent on is left out. 'Model fit over' is where the model was estimated (an estimate at every voxel of the whole brain, or of a region only). 'Inference over' or 'Inference restricted to' is where significance was tested, which can be a subset of where the model was fit, as in a small-volume correction.

Shared by all analyses:
  Contrast: decrease; decrease-negative [simple effect, within-group]
  Result: multivariate
  Model fit over: whole brain
  Thresholding: none; p < 0.005; voxel-level
  Task: Emotion Regulation Task; design: block; stimuli: International Affective Picture System (IAPS): 15 neutral images and 30 negative images; instructions: Look: simply maintain attention on the visual stimulus. Decrease: think of something to tell yourself that helps you feel less negative about the picture, such as its outcome or a less negative detail, while staying focused on the picture rather th...
  Participants: n = 82; healthy participants; age mean 20.95, sd 1.34; 44 female, 0 male; Healthy young adults; participants treated for a psychiatric disorder or seeking treatment for alcohol use disorder were excluded.
  Measure: bold derived metric (functional bold)
  Design: allocation not applicable; assignment structure observational cohorts
  Coordinate space: MNI

Analysis 38245590-XSaPfojL8hmL: Positive weights
  Model: LASSO principal components regression; 7-s block model; terms: stimulus class; cue; motion of translation and rotation
  Reported peaks: 3 (Table tab2)

Analysis 38245590-88QKbSxFt2wV: Negative weights
  Model: LASSO principal components regression; 7-s block model; terms: stimulus class; cue; motion of translation and rotation
  Reported peaks: 3 (Table tab2)

Analysis 38245590-NS43Z4KMuLZs: Positive weights
  Model: LDA with multinomial logistic regression; 7-s block model; terms: stimulus class; cue; motion of translation and rotation
  Reported peaks: 8 (Table tab3)

Analysis 38245590-bJSodn3aTUPW: Negative weights
  Model: LDA with multinomial logistic regression; 7-s block model; terms: stimulus class; cue; motion of translation and rotation
  Reported peaks: 13 (Table tab3)
