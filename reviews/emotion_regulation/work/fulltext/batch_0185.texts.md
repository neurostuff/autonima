======== ITEM 37997998: Neurofeedback and Affect Regulation Circuitry in Depressed and Healthy Adolescents. ========
NEUROSTORE RECORD

Title: Neurofeedback and Affect Regulation Circuitry in Depressed and Healthy Adolescents.

Abstract: Neurodevelopmental psychopathology seeks to understand higher-order emotion regulation circuitry to develop new therapies for adolescents with depression. Depressed (N = 34) and healthy youth (N = 19) completed neurofeedback (NF) training and exhibited increased bilateral amygdala and hippocampus activity in the region of interest (ROI) analyses by recalling positive autobiographical memories. We tested factors supportive of the engagement of emotion regulation's neural areas during NF (i.e., parental support, medication, and gender effects upon anterior cingulate cortex (ACC) engagement). Whole-brain analyses yielded effects of NF vs. control condition and effects of diagnosis. Youth showed higher amygdala and hippocampus (AMYHIPPO) activity during the NF vs. control condition, particularly in the left hippocampus. ACC's activity was also higher during NF vs. control. Higher average ACC activity was linked to better parental support, absent depression, female gender, and
absent medication. Control youth showed higher average AMYHIPPO and ACC activity throughout the task and a faster decline in activity vs. depressed youths. Whole-brain level analyses showed higher activity in the frontotemporal network during the NF vs. control conditions, suggesting targeting their connectivity in future neurofeedback trials.

Analyses (2). Each lists only what NeuroStore's extraction states; a feature it is silent on is left out. 'Model fit over' is where the model was estimated (an estimate at every voxel of the whole brain, or of a region only). 'Inference over' or 'Inference restricted to' is where significance was tested, which can be a subset of where the model was fit, as in a small-volume correction.

Shared by all analyses:
  Contrast: omnibus, between-group
  Result: contrast
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: Monte Carlo simulations using AFNI 3dClustSim; p < 0.001; cluster extent 152; cluster-level
  Task: Neurofeedback Training; design: block; stimuli: The word “happy”; Red AMYHIPPO activity bar and static blue target bar; Numbers for count-backward; instructions: Recall happy memories to increase AMYHIPPO activity; change the memory if it is not effective. Count backward by three from 300 during CB. Participants were informed of a 2-second delay between effortful imagination and visible feedback.
  Participants: n = 53; patients and healthy participants; age mean 16.35; 16.11, sd 1.23; 1.25; 36 female, 17 male; Kiddie Schedule for Affective Disorders and Schizophrenia—Present and Lifetime Version; K-SADS-PL; CDRS mean 19.21 (SD 3.56); median 18 (IQR 2.5).; CDRS mean 49.85 (SD 16.14); median 48.5 (IQR 28.5).
  Medical condition: primary: depressive disorder; Depressive Disorder
  Measure: bold response (functional bold)
  Design: allocation single arm; assignment structure within subject
  Model: full factorial general linear model (GLM); terms: condition; diagnosis; IQ
  Coordinate space: MNI

Analysis 37997998-7zeTPhQQ3WEK: Main Effect of Neurofeedback
  Reported peaks: 12 (Table biology-12-01399-t003)

Analysis 37997998-AzirHxwSLUJk: Group by Condition Interaction
  Reported peaks: 1 (Table biology-12-01399-t003)

======== ITEM 38245590: Neural signatures of emotion regulation. ========
NEUROSTORE RECORD

Title: Neural signatures of emotion regulation.

Abstract: Emotional experience is central to a fulfilling life. Although exposure to negative experiences is inevitable, an individual's emotion regulation response may buffer against psychopathology. Identification of neural activation patterns associated with emotion regulation via an fMRI task is a promising and non-invasive means of furthering our understanding of the how the brain engages with negative experiences. Prior work has applied multivariate pattern analysis to identify signatures of response to negative emotion-inducing images; we adapt these techniques to establish novel neural signatures associated with conscious efforts to modulate emotional response. We model voxel-level activation via LASSO principal components regression and linear discriminant analysis to predict if a subject was engaged in emotion regulation and to identify brain regions which define this emotion regulation signature. We train our models using 82 participants and evaluate them on a holdout sample
of 40 participants, demonstrating an accuracy up to 82.5% across three classes. Our results suggest that emotion regulation produces a unique signature that is differentiable from passive viewing of negative and neutral imagery.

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
