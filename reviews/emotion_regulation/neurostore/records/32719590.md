NEUROSTORE RECORD

Title: A Pilot Adaptive Neurofeedback Investigation of the Neural Mechanisms of Implicit Emotion Regulation Among Women With PTSD.

Abstract: Posttraumatic stress disorder (PTSD) is widely associated with deficits in implicit emotion regulation. Recently, adaptive fMRI neurofeedback (A-NF) has been developed as a methodology that offers a unique probe of brain networks that mediate implicit emotion regulation and their impairment in PTSD. We designed an A-NF paradigm in which difficulty of an emotional conflict task (i.e., embedding trauma distractors onto a neutral target stimulus) was controlled by a whole-brain classifier trained to differentiate attention to the trauma distractor vs. target. We exploited this methodology to test whether PTSD was associated with: (1) an altered brain state that differentiates attention towards vs. away from trauma cues; and (2) an altered ability to use concurrent feedback about brain states during an implicit emotion regulation task. Adult women with a current diagnosis of PTSD (n = 10) and healthy control (n = 9) women participated in this task during 3T fMRI. During two initial non-feedback runs used to train a whole-brain classifier, we observed: (1) poorer attention performance in PTSD; and (2) a linear relationship between brain state discrimination and attention performance, which was significantly attenuated among the PTSD group when the task contained trauma cues. During the A-NF phase, the PTSD group demonstrated poorer ability to regulate brain states as per attention instructions, and this poorer ability was related to PTSD symptom severity. Further, PTSD was associated with the heightened encoding of feedback in the insula and hippocampus. These results suggest a novel understanding of whole-brain states and their regulation that underlie emotion regulation deficits in PTSD.

Analyses (7). Each lists only what NeuroStore's extraction states; a feature it is silent on is left out. 'Model fit over' is where the model was estimated (an estimate at every voxel of the whole brain, or of a region only). 'Inference over' or 'Inference restricted to' is where significance was tested, which can be a subset of where the model was fit, as in a small-volume correction.

Shared by all analyses:
  Result: contrast
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: Cluster-level thresholding using an autocorrelated function (Eklund et al., 2016; Cox et al., 2017); uncorrected p < 0.001; cluster extent 13; cluster-level
  Participants: n = 19; patients and healthy participants; age mean 33.8; 31.8, sd 8.8; 7.3; 19 female, 0 male; DSM-IV; Clinician-Administered PTSD Scale for DSM-IV, Past Month Version (CAPS-4); Structured Clinical Interview for DSM-IV (SCID-IV); CAPS-5 total score 46.5 (13.7); DERS total score 91.5 (27.4).; DERS total score 37.8 (8.6).
  Medical condition: comorbid: depressive disorder; Depressive Disorder; anxiety disorder
  Design: allocation not applicable; assignment structure observational cohorts
  Coordinate space: MNI

Analysis 32719590-fegcMyEnCfNk: Intercept
  Contrast: Intercept (patients) [simple effect, between-group]
  Task: Emotion Regulation Task; design: block; stimuli: IPV-related and neutral words; NimStem Set of Facial Expressions; Fixation cross; instructions: Attend to faces or words according to block instructions and indicate by button response whether the word was trauma-related or neutral or whether the face was female or male.
  Measure: bold derived metric (functional bold)
  Model: voxel-wise LME models; terms: Group; Valence; Age; Education
  Reported peaks: 6 (Table t2)

Analysis 32719590-3WFY7FsB3Nt8: Intercept (inverse)
  Contrast: Intercept (patients) [simple effect, between-group]
  Task: Emotion Regulation Task; design: block; stimuli: IPV-related and neutral words; NimStem Set of Facial Expressions; Fixation cross; instructions: Attend to faces or words according to block instructions and indicate by button response whether the word was trauma-related or neutral or whether the face was female or male.
  Measure: bold derived metric (functional bold)
  Model: voxel-wise LME models; terms: Group; Valence; Age; Education
  Reported peaks: 4 (Table t2)

Analysis 32719590-89rK86FGgpKX: Valence
  Contrast: trauma; attend-to-word > neutral; attend-to-word [contrast, between-group]
  Task: Emotion Regulation Task; design: block; stimuli: IPV-related and neutral words; NimStem Set of Facial Expressions; Fixation cross; instructions: Attend to faces or words according to block instructions and indicate by button response whether the word was trauma-related or neutral or whether the face was female or male.
  Measure: bold derived metric (functional bold)
  Model: voxel-wise LME models; terms: Group; Valence; Age; Education
  Reported peaks: 1 (Table t2)

Analysis 32719590-MnaQjEWySxAi: Valence × PTSD
  Contrast: control; trauma; attend-to-word (healthy participants) > PTSD; neutral; attend-to-word (patients) [interaction, between-group]
  Task: Emotion Regulation Task; design: block; stimuli: IPV-related and neutral words; NimStem Set of Facial Expressions; Fixation cross; instructions: Attend to faces or words according to block instructions and indicate by button response whether the word was trauma-related or neutral or whether the face was female or male.
  Measure: bold derived metric (functional bold)
  Model: voxel-wise LME models; terms: Group; Valence; Age; Education
  Reported peaks: 1 (Table t2)

Analysis 32719590-LmihrMjax4Y6: PTSD
  Contrast: PTSD (patients) > control (healthy participants) [contrast, between-group]
  Task: Neurofeedback Training; design: block; stimuli: Trauma-related words; NimStem Set of Facial Expressions; Fixation cross; instructions: Attend to faces or words according to block instructions and classify the target stimulus by button response.
  Measure: bold response (functional bold)
  Model: Group*Attention LME models; within-subject GLMs; terms: Group; Attention; attend-to-word instructions × word opacities; attend-to-face instructions × face opacities
  Reported peaks: 1 (Table t3)

Analysis 32719590-GEMQyQ4QJwYN: PTSD (inverse)
  Contrast: control (healthy participants) > PTSD (patients) [contrast, between-group]
  Task: Neurofeedback Training; design: block; stimuli: Trauma-related words; NimStem Set of Facial Expressions; Fixation cross; instructions: Attend to faces or words according to block instructions and classify the target stimulus by button response.
  Measure: bold response (functional bold)
  Model: Group*Attention LME models; within-subject GLMs; terms: Group; Attention; attend-to-word instructions × word opacities; attend-to-face instructions × face opacities
  Reported peaks: 4 (Table t3)

Analysis 32719590-nbfVfhHDuwTJ: Attention × PTSD
  Contrast: PTSD; attend-to-word (patients) > control; attend-to-face (healthy participants) [interaction, between-group]
  Task: Neurofeedback Training; design: block; stimuli: Trauma-related words; NimStem Set of Facial Expressions; Fixation cross; instructions: Attend to faces or words according to block instructions and classify the target stimulus by button response.
  Measure: bold response (functional bold)
  Model: Group*Attention LME models; within-subject GLMs; terms: Group; Attention; attend-to-word instructions × word opacities; attend-to-face instructions × face opacities
  Reported peaks: 2 (Table t3)
