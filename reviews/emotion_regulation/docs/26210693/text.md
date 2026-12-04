NEUROSTORE RECORD

Title: Facilitation of emotion regulation with a single dose of escitalopram: A randomized fMRI study.

Abstract: Acute antidepressant administration modulates neural activity consistent with decreases in negative emotion processing bias. However, studies are yet to examine whether treatment facilitates neural activity during reappraisal, an adaptive emotion regulation strategy associated with behavioral treatment response. Here we examine the impact of acute administration on reappraisal of negative stimuli using pharmaco-fMRI. Thirty-six healthy female participants completed two sessions of fMRI scanning, separated by a one-week washout period. A single dose of the selective serotonin reuptake inhibitor, escitalopram (20mg) was administered to participants using a double-blind, randomized, placebo-controlled crossover design. When participants were administered escitalopram (relative to a placebo) and asked to reappraise negative emotional stimuli, left amygdala activation was decreased and right inferior frontal gyrus (R IFG) activation was increased. Also observed was a greater negative left amygdala-R IFG functional connectivity when participants were administered escitalopram relative to placebo, and this change in connectivity was associated with reductions in subjective ratings of valence and arousal of negative stimuli. Further analysis revealed connectivity modulation across multiple frontal regions. Results suggest that the acute effect of a commonly prescribed antidepressant may include facilitating the regulation of negative emotional stimuli, providing new important leads for models of antidepressant action.

Analyses (3). Each lists only what NeuroStore's extraction states; a feature it is silent on is left out. 'Model fit over' is where the model was estimated (an estimate at every voxel of the whole brain, or of a region only). 'Inference over' or 'Inference restricted to' is where significance was tested, which can be a subset of where the model was fit, as in a small-volume correction.

Shared by all analyses:
  Model fit over: region of interest
  Inference restricted to: region of interest
  Task: Emotion Regulation Task; design: event related; stimuli: International Affective Picture System (IAPS) high-arousal negative images; Low-arousal neutral IAPS images; Fixation cross; instructions: Think Objectively or Watch; during reappraisal assume a medical professional's perspective and focus on technical aspects to decrease emotional reactivity; during Watch feel the emotions associated with t...
  Participants: n = 36; healthy participants; age mean 25.08, sd 6.49, min 18.0, max 47.0; 36 female, 0 male; PHQ-9; GAD-7; No depressive or anxiety symptoms, no history of psychiatric illness or psychiatric medication use, and no self-reported illicit drug use or heavy alcohol use.
  Design: allocation randomized; assignment structure crossover; blinding double blind
  Coordinate space: MNI

Analysis 26210693-qic6nuFYXDfP: Escitalopram>Placebo
  Contrast: escitalopram; reappraise negative > placebo; watch negative [interaction, within-group]
  Result: contrast
  Thresholding: none; p < 0.05; cluster extent 20; voxel-level
  Regions: L amygdala; R IFG (defined by atlas)
  Measure: bold response (functional bold)
  Model: second-level random effects analysis; paired-samples t-test; First-level model; terms: treatment; task condition
  Reported peaks: 2 (Table t0005)

Analysis 26210693-j27eoD495swe: Placebo>Escitalopram
  Contrast: placebo; reappraise negative > escitalopram; watch negative [interaction, within-group]
  Result: contrast
  Thresholding: none; p < 0.05; cluster extent 20; voxel-level
  Regions: L amygdala; R IFG (defined by atlas)
  Measure: bold response (functional bold)
  Model: second-level random effects analysis; paired-samples t-test; First-level model; terms: treatment; task condition
  Reported peaks: 1 (Table t0005)

Analysis 26210693-rd3fDZmFtBgA: Peak L amygdala and frontal functional connectivity of the effect of treatment on emotion regulation.
  Contrast: placebo; reappraise negative > escitalopram; watch negative [interaction, within-group]
  Result: connectivity
  Connectivity: connectivity method gppi; inference target connectivity parameter; seed regions L amygdala seed; target regions AAL atlas mask
  Thresholding: none; p < 0.001; cluster extent 20; voxel-level
  Regions: AAL atlas mask; L amygdala seed (defined by atlas; same study analysis)
  Measure: connectivity strength (functional bold)
  Model: generalized psychophysiological interaction analysis (gPPI); terms: treatment; physiological variable; task regressors; reappraise negative PPI; watch negative PPI; task condition
  Reported peaks: 18 (Table t0010)
