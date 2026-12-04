======== ITEM 22998631: Neural mechanisms of subclinical depressive symptoms in women: a pilot functional brain imaging study. ========
NEUROSTORE RECORD

Title: Neural mechanisms of subclinical depressive symptoms in women: a pilot functional brain imaging study.

Abstract: BACKGROUND: Studies of individuals who do not meet criteria for major depressive disorder (MDD) but with subclinical levels of depressive symptoms may aid in the identification of neurofunctional abnormalities that possibly precede and predict the development of MDD. The purpose of this study was to evaluate relations between subclinical levels of depressive symptoms and neural activation patterns during tasks previously shown to differentiate individuals with and without MDD.
METHODS: Functional magnetic resonance imaging (fMRI) was used to assess neural activations during active emotion regulation, a resting state scan, and reward processing. Participants were twelve females with a range of depressive symptoms who did not meet criteria for MDD.
RESULTS: Increased depressive symptom severity predicted (1) decreased left midfrontal gyrus activation during reappraisal of sad stimuli; (2) increased right midfrontal gyrus activation during distraction from sad stimuli; (3) increased functional connectivity between a precuneus seed region and left orbitofrontal cortex during a resting state scan; and (4) increased paracingulate activation during non-win outcomes during a reward-processing task.
CONCLUSIONS: These pilot data shed light on relations between subclinical levels of depressive symptoms in the absence of a formal MDD diagnosis and neural activation patterns. Future studies will be needed to test the utility of these activation patterns for predicting MDD onset in at-risk samples.

Analyses (11). Each lists only what NeuroStore's extraction states; a feature it is silent on is left out. 'Model fit over' is where the model was estimated (an estimate at every voxel of the whole brain, or of a region only). 'Inference over' or 'Inference restricted to' is where significance was tested, which can be a subset of where the model was fit, as in a small-volume correction.

Shared by all analyses:
  Model fit over: whole brain
  Participants: n = 12; patients; age mean 23.3, sd 4.3; 12 female, 0 male; DSM-IV; Structured Clinical Interview for DSM-IV, Patient Version, with Psychotic Screen (SCID); Beck Depression Inventory-II; BDI mean 11.33 (SD 10.21, range 0–26) on the resting-state and WOF scan day; mean 9.92 (SD 9.02, range 0–24) on the ER scan day.
  Medical condition: Subclinical depressive symptoms without MDD
  Design: allocation not applicable; assignment structure observational cohorts
  Coordinate space: MNI

Analysis 22998631-TQES3Ym58rEj: Sad Reappraise > Sad View
  Contrast: Sad-Reappraise > Sad-View [contrast, within-group]
  Result: contrast
  Thresholding: none; z < 2.3; cluster extent 10; voxel-level
  Task: Emotion Regulation Task; design: event related; stimuli: Sad and neutral images; Auditory instructions; instructions: Reappraise, distract, or view images according to the auditory instruction; report ER success on a four-point scale or indicate no emotion.
  Measure: bold response (functional bold)
  Model: mixed effects analysis; general linear model; terms: ER response type
  Reported peaks: 10 (Table t1)

Analysis 22998631-V3tRzkH5pdnn: Clusters showing significant activation during the outcome phase on non-win trials of the Wheel of Fortune task
  Contrast: non-win > control [contrast, within-group]
  Result: contrast
  Thresholding: none; z < 2.3; cluster extent 10; voxel-level
  Task: Reward Processing Task (unspecified); design: event related; stimuli: Segmented wheel of fortune; Monetary amounts and cumulative winnings; Pictorial Likert scale; instructions: Select a wheel segment, rate certainty of winning, and rate feelings after the outcome.
  Measure: bold response (functional bold)
  Model: mixed effects analysis; general linear model; terms: WOF response type
  Reported peaks: 25 (Table t10)

Analysis 22998631-kKWoyBtNj4er: Clusters inversely associated with BDI scores during the outcome phase of the Wheel of Fortune task
  Contrast: cross subject regression, within-group
  Result: association
  Thresholding: none; z < 2.3; cluster extent 10; voxel-level
  Task: Reward Processing Task (unspecified); design: event related; stimuli: Segmented wheel of fortune; Monetary amounts and cumulative winnings; Pictorial Likert scale; instructions: Select a wheel segment, rate certainty of winning, and rate feelings after the outcome.
  Measure: bold response (functional bold)
  Model: Group-level models, with mean-centered BDI scores as regressors; general linear model; terms: BDI scores; WOF response type
  Reported peaks: 16 (Table t11)

Analysis 22998631-MbSeU9EyBA9J: Sad Reappraise > Sad View
  Contrast: Sad-Reappraise > Sad-View [cross subject regression, within-group]
  Result: association
  Thresholding: none; z < 2.3; cluster extent 10; voxel-level
  Task: Emotion Regulation Task; design: event related; stimuli: Sad and neutral images; Auditory instructions; instructions: Reappraise, distract, or view images according to the auditory instruction; report ER success on a four-point scale or indicate no emotion.
  Measure: bold response (functional bold)
  Model: Group-level models, with mean-centered BDI scores as regressors; general linear model; terms: BDI scores; ER response type
  Reported peaks: 5 (Table t2)

Analysis 22998631-qPHrhsosW4nM: Sad Distract > Sad View
  Contrast: Sad-Distract > Sad-View [contrast, within-group]
  Result: contrast
  Thresholding: none; z < 2.3; cluster extent 10; voxel-level
  Task: Emotion Regulation Task; design: event related; stimuli: Sad and neutral images; Auditory instructions; instructions: Reappraise, distract, or view images according to the auditory instruction; report ER success on a four-point scale or indicate no emotion.
  Measure: bold response (functional bold)
  Model: mixed effects analysis; general linear model; terms: ER response type
  Reported peaks: 6 (Table t3)

Analysis 22998631-vhmVY2ZwcQwm: Sad Distract > Sad View
  Contrast: Sad-Distract > Sad-View [cross subject regression, within-group]
  Result: association
  Thresholding: none; z < 2.3; cluster extent 10; voxel-level
  Task: Emotion Regulation Task; design: event related; stimuli: Sad and neutral images; Auditory instructions; instructions: Reappraise, distract, or view images according to the auditory instruction; report ER success on a four-point scale or indicate no emotion.
  Measure: bold response (functional bold)
  Model: Group-level models, with mean-centered BDI scores as regressors; general linear model; terms: BDI scores; ER response type
  Reported peaks: 3 (Table t4)

Analysis 22998631-yKd588McMT4f: Clusters showing significant connectivity with the precuneus seed region during the resting state scan
  Contrast: parametric modulation, within-group
  Result: connectivity
  Connectivity: connectivity method seed based; inference target connectivity parameter; seed regions precuneus
  Thresholding: none; z < 2.9; cluster extent 10; voxel-level
  Regions: precuneus (defined by prior literature)
  Task: Rest Task; design: continuous; instructions: Close their eyes and relax but not fall asleep.
  Measure: connectivity strength (functional bold)
  Model: group-level model; GLM; terms: precuneus seed timecourse; motion parameters
  Reported peaks: 15 (Table t5)

Analysis 22998631-8rESpDGZyy46: Clusters directly associated with BDI scores during the resting state scan
  Contrast: cross subject regression, within-group
  Result: association
  Connectivity: connectivity method seed based; inference target connectivity parameter; seed regions precuneus
  Thresholding: none; z < 2.9; cluster extent 10; voxel-level
  Regions: precuneus (defined by prior literature)
  Task: Rest Task; design: continuous; instructions: Close their eyes and relax but not fall asleep.
  Measure: connectivity strength (functional bold)
  Model: Group-level models, with mean-centered BDI scores as regressors; GLM; terms: BDI scores; precuneus seed timecourse; motion parameters
  Reported peaks: 20 (Table t6)

Analysis 22998631-DM5zXCrC7DKG: Clusters showing significant activation during the selection phase of the Wheel of Fortune task
  Contrast: selection > control [contrast, within-group]
  Result: contrast
  Thresholding: none; z < 2.3; cluster extent 10; voxel-level
  Task: Reward Processing Task (unspecified); design: event related; stimuli: Segmented wheel of fortune; Monetary amounts and cumulative winnings; Pictorial Likert scale; instructions: Select a wheel segment, rate certainty of winning, and rate feelings after the outcome.
  Measure: bold response (functional bold)
  Model: mixed effects analysis; general linear model; terms: WOF response type
  Reported peaks: 11 (Table t7)

Analysis 22998631-VhLfPKifyM9h: Clusters showing significant activation during the anticipation phase of the Wheel of Fortune task
  Contrast: anticipation > control [contrast, within-group]
  Result: contrast
  Thresholding: none; z < 2.3; cluster extent 10; voxel-level
  Task: Reward Processing Task (unspecified); design: event related; stimuli: Segmented wheel of fortune; Monetary amounts and cumulative winnings; Pictorial Likert scale; instructions: Select a wheel segment, rate certainty of winning, and rate feelings after the outcome.
  Measure: bold response (functional bold)
  Model: mixed effects analysis; general linear model; terms: WOF response type
  Reported peaks: 12 (Table t8)

Analysis 22998631-eETRW3US9KWS: Clusters showing significant activation during the outcome phase on win trials of the Wheel of Fortune task
  Contrast: win > control [contrast, within-group]
  Result: contrast
  Thresholding: none; z < 2.3; cluster extent 10; voxel-level
  Task: Reward Processing Task (unspecified); design: event related; stimuli: Segmented wheel of fortune; Monetary amounts and cumulative winnings; Pictorial Likert scale; instructions: Select a wheel segment, rate certainty of winning, and rate feelings after the outcome.
  Measure: bold response (functional bold)
  Model: mixed effects analysis; general linear model; terms: WOF response type
  Reported peaks: 18 (Table t9)

======== ITEM 23111120: Prefrontal dysfunction during emotion regulation in generalized anxiety and panic disorders. ========
NEUROSTORE RECORD

Title: Prefrontal dysfunction during emotion regulation in generalized anxiety and panic disorders.

Abstract: BACKGROUND: The mechanisms that contribute to emotion dysregulation in anxiety disorders are not well understood. Two common disorders, generalized anxiety disorder (GAD) and panic disorder (PD), were examined to test the hypothesis that both disorders are characterized by hypo-activation in prefrontal cortex (PFC) during emotion regulation. A competing hypothesis that GAD in particular is characterized by PFC hyper-activation during emotion regulation (reflecting overactive top-down control) was also evaluated. Method Twenty-two medication-free healthy control (HC), 23 GAD, and 18 PD participants underwent functional magnetic resonance imaging (fMRI) during a task that required them to reappraise (i.e. reduce) or maintain emotional responses to negative images.
RESULTS: GAD participants reported the least reappraisal use in daily life, and reappraisal use was inversely associated with anxiety severity and functional impairment in these participants. During fMRI, HCs demonstrated greater activation during both reappraisal and maintenance than either GAD or PD participants (who did not differ) in brain areas important for emotion regulation (e.g. dorsolateral and dorsomedial PFC). Furthermore, across all anxious participants, activation during reappraisal in dorsolateral and dorsomedial PFC was inversely associated with anxiety severity and functional impairment.
CONCLUSIONS: Emotion dysregulation in GAD and PD may be the consequence of PFC hypo-activation during emotion regulation, consistent with insufficient top-down control. The relationship between PFC hypo-activation and functional impairment suggests that the failure to engage PFC during emotion regulation may be part of the critical transition from dispositionally high anxiety to an anxiety disorder.

Analyses (3). Each lists only what NeuroStore's extraction states; a feature it is silent on is left out. 'Model fit over' is where the model was estimated (an estimate at every voxel of the whole brain, or of a region only). 'Inference over' or 'Inference restricted to' is where significance was tested, which can be a subset of where the model was fit, as in a small-volume correction.

Analysis 23111120-zJb8pdU88yNN: Reappraise versus Maintain
  No features were extracted for this analysis.
  Reported peaks: 1 (Table t2)

Analysis 23111120-47ghDX2aqeC9: A. Maintain versus Baseline contrast
  Contrast: Maintain > Baseline [omnibus, between-group]
  Result: contrast
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: Monte Carlo simulations using AFNI 3dClustSim; p < 0.01; cluster-level
  Task: Emotion Regulation Task; design: event related; stimuli: Twelve negatively valenced images for each condition from the International Affective Picture System; Pixel-wise scrambled versions of each image; instructions: Maintain your emotional reaction until the picture disappears; for reappraisal, change the way that you think about the picture in order to decrease your negative emotions.
  Participants: n = 63; patients and healthy participants; age mean 27.0; 35.0; 29.0, sd 9.0; 11.0; 7.0; 43 female, 0 male; DSM-IV; semi-structured diagnostic interview; Anxiety severity 0.8 (SD 1.2); worry 12.6 (SD 1.1); anxiety sensitivity 7.5 (SD 5.6); depression 2.1 (SD 1.2). No current or past major depressive disorder.; Two participants had comorbid major depression, two obsessive-compulsive disorder, and e...
  Medical condition: primary: generalized anxiety disorder; panic disorder; Panic Disorder; agoraphobia; Phobia; comorbid: major depressive disorder; Depressive Disorder; obsessive-compulsive disorder; Obsessive-Compulsive Disorder; social phobia; Social Phobia
  Measure: bold response (functional bold)
  Design: allocation not applicable; assignment structure observational cohorts
  Model: linear mixed effects model; Single subject analysis of functional images; terms: group; condition; emotion rating periods; post-rating viewing period; linear trends; quadratic trends (+1 more)
  Coordinate space: Talairach
  Reported peaks: 24 (Table t3)

Analysis 23111120-5ioa2r5P88Cp: B. Reappraise versus Baseline contrast
  Contrast: Reappraise > Baseline [omnibus, between-group]
  Result: contrast
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: Monte Carlo simulations using AFNI 3dClustSim; p < 0.01; cluster-level
  Task: Emotion Regulation Task; design: event related; stimuli: Twelve negatively valenced images for each condition from the International Affective Picture System; Pixel-wise scrambled versions of each image; instructions: Maintain your emotional reaction until the picture disappears; for reappraisal, change the way that you think about the picture in order to decrease your negative emotions.
  Participants: n = 63; patients and healthy participants; age mean 27.0; 35.0; 29.0, sd 9.0; 11.0; 7.0; 43 female, 0 male; DSM-IV; semi-structured diagnostic interview; Anxiety severity 0.8 (SD 1.2); worry 12.6 (SD 1.1); anxiety sensitivity 7.5 (SD 5.6); depression 2.1 (SD 1.2). No current or past major depressive disorder.; Two participants had comorbid major depression, two obsessive-compulsive disorder, and e...
  Medical condition: primary: generalized anxiety disorder; panic disorder; Panic Disorder; agoraphobia; Phobia; comorbid: major depressive disorder; Depressive Disorder; obsessive-compulsive disorder; Obsessive-Compulsive Disorder; social phobia; Social Phobia
  Measure: bold response (functional bold)
  Design: allocation not applicable; assignment structure observational cohorts
  Model: linear mixed effects model; Single subject analysis of functional images; terms: group; condition; emotion rating periods; post-rating viewing period; linear trends; quadratic trends (+1 more)
  Coordinate space: Talairach
  Reported peaks: 7 (Table t3)
