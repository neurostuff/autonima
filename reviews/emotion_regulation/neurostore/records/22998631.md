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
