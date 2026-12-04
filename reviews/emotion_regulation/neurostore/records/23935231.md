NEUROSTORE RECORD

Title: Neural Correlates of Three Neurocognitive Intervention Strategies: A Preliminary Step Towards Personalized Treatment for Psychological Disorders.

Abstract: Brain-based behavioral interventions targeting specific neurocognitive mechanisms show initial promise in the treatment of emotional disorders, but personalization of such approaches will be facilitated if brain targets are empirically established. As a preliminary step, we conducted a proof-of-concept study to test whether particular emotion regulatory neural circuitry can be differentially targeted by specific neurocognitive tasks, and whether these tasks effectively inhibit amygdala activity. Eleven healthy individuals underwent an idiographic sadness and guilt induction. Brain response was measured via fMRI during 4 subsequent emotion regulation conditions: fixation, cognitive reappraisal (selected to target the ventrolateral prefrontal cortex), working memory practice (selected to target the dorsolateral prefrontal cortex), and visual distraction (Tetris; selected to target occipital cortex). In whole-brain comparisons to fixation, hypotheses were upheld. Reappraisal uniquely activated left ventrolateral prefrontal cortex, working memory practice uniquely activated left dorsolateral prefrontal cortex, and Tetris uniquely activated bilateral occipitoparietal cortex, activations that were largely robust at the single-subject level. All tasks inhibited amygdala activity relative to fixation. Data support examining whether repeated exposure to these tasks in psychiatric patients affects neural abnormalities implicated in emotional disorders. Ideally, psychiatric treatment will be accelerated by matching specific treatments to patients with specific neural profiles.

Analyses (6). Each lists only what NeuroStore's extraction states; a feature it is silent on is left out. 'Model fit over' is where the model was estimated (an estimate at every voxel of the whole brain, or of a region only). 'Inference over' or 'Inference restricted to' is where significance was tested, which can be a subset of where the model was fit, as in a small-volume correction.

Shared by all analyses:
  Task: Emotion Regulation Task; design: block; stimuli: Personal negative thoughts; Spoken digits; Tetris geometrically shaped blocks; Fixation cross; Visual reminder phrases; instructions: Maintain negative mood using visual reminder phrases; generate alternative explanations during reappraisal; add serial digits during PASAT; manipulate Tetris blocks; keep eyes on a cross during fixation.
  Participants: n = 11; healthy participants; age mean 22.2, sd 2.2, min 20.0, max 26.0; 8 female, 0 male; Quick Inventory for Depressive Symptoms Self-Report (QIDS-SR); QIDS-SR: mean 4.4, SD 1.6, range 2–7. Clinical screening was limited to this self-report measure; other psychopathology could not be ruled out.
  Measure: bold response (functional bold)
  Design: allocation not applicable; assignment structure within subject
  Coordinate space: Talairach

Analysis 23935231-kdmqg3N6NLYB: Reappraisal > Fixation
  Contrast: Reappraisal > Fixation [contrast, within-group]
  Result: contrast
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: AFNI AlphaSim with smoothing via 3dFWHM; p < 0.005; cluster-level
  Model: paired t-tests; terms: condition
  Reported peaks: 3 (Table t2)

Analysis 23935231-HJqsaVcveSfN: Fixation > Reappraisal
  Contrast: Fixation > Reappraisal [contrast, within-group]
  Result: contrast
  Model fit over: region of interest
  Thresholding: region-level
  Regions: L amygdala (anatomical mask); R amygdala (anatomical mask) (defined by atlas)
  Model: mixed models GLM; terms: condition; time; hemisphere
  Reported peaks: 1 (Table t2)

Analysis 23935231-MtGpAW9hnXUp: PASAT > Fixation
  Contrast: PASAT > Fixation [contrast, within-group]
  Result: contrast
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: AFNI AlphaSim with smoothing via 3dFWHM; p < 0.005; cluster-level
  Model: paired t-tests; terms: condition
  Reported peaks: 5 (Table t2)

Analysis 23935231-zym22UKU95es: Fixation > PASAT
  Contrast: Fixation > PASAT [contrast, within-group]
  Model fit over: region of interest
  Thresholding: region-level
  Regions: L amygdala (anatomical mask); R amygdala (anatomical mask) (defined by atlas)
  Model: mixed models GLM; terms: condition; time; hemisphere
  Reported peaks: 3 (Table t2)

Analysis 23935231-DsY6A5RCY8eC: Tetris > Fixation
  Contrast: Tetris > Fixation [contrast, within-group]
  Result: contrast
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: AFNI AlphaSim with smoothing via 3dFWHM; p < 0.005; cluster-level
  Model: paired t-tests; terms: condition
  Reported peaks: 2 (Table t2)

Analysis 23935231-74YGZbzJkE2U: Fixation > Tetris
  Contrast: Fixation > Tetris [contrast, within-group]
  Model fit over: region of interest
  Thresholding: region-level
  Regions: L amygdala (anatomical mask); R amygdala (anatomical mask) (defined by atlas)
  Model: mixed models GLM; terms: condition; time; hemisphere
  Reported peaks: 4 (Table t2)
