======== ITEM 28129555: Treatment for social anxiety disorder alters functional connectivity in emotion regulation neural circuitry. ========
NEUROSTORE RECORD

Title: Treatment for social anxiety disorder alters functional connectivity in emotion regulation neural circuitry.

Abstract: Social anxiety disorder (SAD) is characterized at a neurobiological level by disrupted activity in emotion regulation neural circuitry. Previous work has demonstrated amygdala hyperreactivity and disrupted prefrontal responses to social cues in individuals with SAD (Kim et al., 2011). While exposure-based psychological treatments effectively reduce SAD symptoms, not all individuals respond to treatment. Better understanding of the neural mechanisms involved offers the potential to improve treatment efficacy. In this study, we investigated functional connectivity in emotion regulation neural circuitry in a randomized controlled treatment trial for SAD. Participants with SAD underwent fMRI scanning while performing an implicit emotion regulation task prior to treatment (n=62). Following 12 weeks of cognitive behavioral therapy, acceptance and commitment therapy, or wait-list, participants completed a second scan (n=42). Psychophysiological interaction analyses using amygdala
seed regions demonstrated differences between SAD and healthy control participants (HC; n=16) in right amygdala-vmPFC connectivity. SAD participants demonstrated more negative amygdala-to-vmPFC connectivity, compared to HC participants, an effect that was correlated with SAD symptom severity. Post-treatment symptom reduction was correlated with altered amygdala-to-vm/vlPFC connectivity, independent of treatment type. Greater symptom reduction was associated with more negative amygdala-to-vm/vlPFC connectivity. These findings suggest that effective psychological treatment for SAD enhances amygdala-prefrontal functional connectivity.

Analyses (9). Each lists only what NeuroStore's extraction states; a feature it is silent on is left out. 'Model fit over' is where the model was estimated (an estimate at every voxel of the whole brain, or of a region only). 'Inference over' or 'Inference restricted to' is where significance was tested, which can be a subset of where the model was fit, as in a small-volume correction.

Analysis 28129555-7MDG97UKGEfH: affect label vs gender label contrast: SAD participants, post-treatment < pre-treatment
  No features were extracted for this analysis.
  Reported peaks: 1

Analysis 28129555-souP5dBPuTk7: SAD Affect Label > Gender Label
  No features were extracted for this analysis.
  Reported peaks: 17 (Table s1-table-001)

Analysis 28129555-SVjcjemUmv4H: SAD Gender Label > Affect Label
  No features were extracted for this analysis.
  Reported peaks: 36 (Table s1-table-001)

Analysis 28129555-no9bWaQvVyfm: Healthy Control > SAD patients (affect label-gender label)
  Contrast: Healthy Control; affect label (healthy participants) > SAD patients; gender label (patients) [interaction, between-group]
  Result: connectivity
  Connectivity: connectivity method gppi; inference target connectivity parameter; seed regions right amygdala
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: 3dClustSim, AFNI; p < 0.005; cluster extent 40; cluster-level
  Regions: right amygdala
  Task: Emotion Regulation Task; design: block; stimuli: Photographs of emotional facial expressions; Geometric shapes; Words; Fixation crosshair; instructions: Respond via button press to select which of two words best match the affect or gender of the face displayed; match conditions require selection of matching images rather than matching words.
  Participants: n = 78; patients and healthy participants; age mean 27.47, sd 6.59; 9 female, 7 male; DSM-IV; Anxiety Disorders Interview Schedule-IV (ADIS IV); Mean LSAS score 17.76 (SD 6.21).; Clinical severity rating of 4 or higher. Baseline LSAS-SR means (SD): CBT 79.86 (15.55), ACT 87.69 (19.17), WL 74.77 (20.13).
  Medical condition: primary: social phobia; Social Phobia
  Measure: connectivity strength (functional bold)
  Design: allocation randomized; assignment structure parallel
  Model: whole brain two-sample t-test; generalized PPI (gPPI); terms: group; scan occasion; task condition; right amygdala seed signal; right-seed task regressor; right amygdala psychophysiological interaction (+1 more)
  Coordinate space: MNI
  Reported peaks: 6 (Table t0015)

Analysis 28129555-uJUKofETcoZR: All Participants (HC and SAD) Baseline correlation with LSAS-SR
  Contrast: affect label > gender label [cross subject regression, between-group]
  Connectivity: connectivity method gppi; inference target connectivity parameter; seed regions left amygdala
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: 3dClustSim, AFNI; p < 0.005; cluster extent 40; cluster-level
  Regions: left amygdala
  Task: Emotion Regulation Task; design: block; stimuli: Photographs of emotional facial expressions; Geometric shapes; Words; Fixation crosshair; instructions: Respond via button press to select which of two words best match the affect or gender of the face displayed; match conditions require selection of matching images rather than matching words.
  Participants: n = 78; patients and healthy participants; age mean 27.47, sd 6.59; 9 female, 7 male; DSM-IV; Anxiety Disorders Interview Schedule-IV (ADIS IV); Mean LSAS score 17.76 (SD 6.21).; Clinical severity rating of 4 or higher. Baseline LSAS-SR means (SD): CBT 79.86 (15.55), ACT 87.69 (19.17), WL 74.77 (20.13).
  Medical condition: primary: social phobia; Social Phobia
  Measure: connectivity strength (functional bold)
  Design: allocation randomized; assignment structure parallel
  Model: whole-brain correlation; generalized PPI (gPPI); terms: LSAS-SR; task condition; left amygdala seed signal; left-seed task regressor; left amygdala psychophysiological interaction; left-seed motion parameters
  Coordinate space: MNI
  Reported peaks: 7 (Table t0015)

Analysis 28129555-HVdijTdSC4z7: Pre-Post changes in functional connectivity
  Contrast: Post; affect label > Pre; gender label [interaction, within-group]
  Result: connectivity
  Connectivity: connectivity method gppi; inference target connectivity parameter; seed regions right amygdala
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: 3dClustSim, AFNI; p < 0.005; cluster extent 40; cluster-level
  Regions: right amygdala
  Task: Emotion Regulation Task; design: block; stimuli: Photographs of emotional facial expressions; Geometric shapes; Words; Fixation crosshair; instructions: Respond via button press to select which of two words best match the affect or gender of the face displayed; match conditions require selection of matching images rather than matching words.
  Participants: n = 42; patients; DSM-IV; Anxiety Disorders Interview Schedule-IV (ADIS IV); Clinical severity rating of 4 or higher. Baseline LSAS-SR means (SD): CBT 79.86 (15.55), ACT 87.69 (19.17), WL 74.77 (20.13).
  Medical condition: primary: social phobia; Social Phobia
  Measure: connectivity strength (functional bold)
  Design: allocation randomized; assignment structure parallel
  Model: pre- to post-treatment changes; generalized PPI (gPPI); terms: scan occasion; task condition; right amygdala seed signal; right-seed task regressor; right amygdala psychophysiological interaction; right-seed motion parameters
  Coordinate space: MNI
  Reported peaks: 4 (Table t0020)

Analysis 28129555-GEFpzrjH6wzK: All groups (Post-Pre) correlation with change in LSAS-SR (Post-Pre)
  Contrast: Post; affect label > Pre; gender label [cross subject regression, within-group]
  Connectivity: connectivity method gppi; inference target connectivity parameter; seed regions left amygdala
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: 3dClustSim, AFNI; p < 0.005; cluster extent 40; cluster-level
  Regions: left amygdala
  Task: Emotion Regulation Task; design: block; stimuli: Photographs of emotional facial expressions; Geometric shapes; Words; Fixation crosshair; instructions: Respond via button press to select which of two words best match the affect or gender of the face displayed; match conditions require selection of matching images rather than matching words.
  Participants: n = 42; patients; DSM-IV; Anxiety Disorders Interview Schedule-IV (ADIS IV); Clinical severity rating of 4 or higher. Baseline LSAS-SR means (SD): CBT 79.86 (15.55), ACT 87.69 (19.17), WL 74.77 (20.13).
  Medical condition: primary: social phobia; Social Phobia
  Measure: connectivity strength (functional bold)
  Design: allocation randomized; assignment structure parallel
  Model: one-way ANOVA with a covariate of interest (LSAS-SR); generalized PPI (gPPI); terms: change in LSAS-SR (Post-Pre); treatment group; left amygdala seed signal; left-seed task regressor; left amygdala psychophysiological interaction; left-seed motion parameters
  Coordinate space: MNI
  Reported peaks: 2 (Table t0020)

Analysis 28129555-YcS8XtMvrD5Y: All groups (Post-Pre) correlation with change in LSAS-SR (Post-Pre) (inverse)
  Contrast: Post; affect label > Pre; gender label [cross subject regression, within-group]
  Result: association
  Connectivity: connectivity method gppi; inference target connectivity parameter; seed regions left amygdala
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: 3dClustSim, AFNI; p < 0.005; cluster extent 40; cluster-level
  Regions: left amygdala
  Task: Emotion Regulation Task; design: block; stimuli: Photographs of emotional facial expressions; Geometric shapes; Words; Fixation crosshair; instructions: Respond via button press to select which of two words best match the affect or gender of the face displayed; match conditions require selection of matching images rather than matching words.
  Participants: n = 42; patients; DSM-IV; Anxiety Disorders Interview Schedule-IV (ADIS IV); Clinical severity rating of 4 or higher. Baseline LSAS-SR means (SD): CBT 79.86 (15.55), ACT 87.69 (19.17), WL 74.77 (20.13).
  Medical condition: primary: social phobia; Social Phobia
  Measure: connectivity strength (functional bold)
  Design: allocation randomized; assignment structure parallel
  Model: one-way ANOVA with a covariate of interest (LSAS-SR); generalized PPI (gPPI); terms: change in LSAS-SR (Post-Pre); treatment group; left amygdala seed signal; left-seed task regressor; left amygdala psychophysiological interaction; left-seed motion parameters
  Coordinate space: MNI
  Reported peaks: 1 (Table t0020)

Analysis 28129555-Svemoo7bnSu4: WL (Post-Pre) > CBT(Post-Pre)
  Contrast: WL; Post; affect label (patients) > CBT; Pre; gender label (patients) [interaction, between-group]
  Connectivity: connectivity method gppi; inference target connectivity parameter; seed regions left amygdala
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: 3dClustSim, AFNI; p < 0.005; cluster extent 40; cluster-level
  Regions: left amygdala
  Task: Emotion Regulation Task; design: block; stimuli: Photographs of emotional facial expressions; Geometric shapes; Words; Fixation crosshair; instructions: Respond via button press to select which of two words best match the affect or gender of the face displayed; match conditions require selection of matching images rather than matching words.
  Participants: n = 26; patients; age mean 26.54; 27.8, sd 6.52; 7.3; 16 female, 22 male; DSM-IV; Anxiety Disorders Interview Schedule-IV (ADIS IV); Baseline LSAS-SR mean 74.77 (SD 20.13); post-treatment mean 71.65 (SD 16.91).; Baseline LSAS-SR mean 79.86 (SD 15.55); post-treatment mean 55.99 (SD 22.80).
  Medical condition: primary: social phobia; Social Phobia
  Measure: connectivity strength (functional bold)
  Design: allocation randomized; assignment structure parallel
  Model: whole brain two-sample t-test; generalized PPI (gPPI); terms: group; scan occasion; task condition; left amygdala seed signal; left-seed task regressor; left amygdala psychophysiological interaction (+1 more)
  Coordinate space: MNI
  Reported peaks: 2 (Table t0020)

======== ITEM 28145480: Attentional deployment impacts neural response to regret. ========
NEUROSTORE RECORD

Title: Attentional deployment impacts neural response to regret.

Abstract: Regret results from comparing non-optimal outcomes containing both gain and loss parts to better alternatives during decision-making. The present fMRI study aimed to explore whether levels of regret could change when gain or loss part of a non-optimal outcome was focused during a sequential risk taking task, i.e. the effect of an important emotional regulation strategy named as attentional deployment on regret. Participants were asked to open a series of boxes consecutively and decided when to stop. Each box contained a reward, except for one containing a devil to zero one's gain in the trial. After participants stopped, both collected gains and missed chances were revealed. Besides, participants were induced to focus on collected gains (GF) or missed chances (MF), by highlighting different parts of the outcome with red squares. Behaviorally, participants rated less regret to their decisions in GF than MF context. Moreover, participants tended to be less risk-taking after GF
context relative to MF. At the neural level, bilateral straitum showed increased activations in both optimal outcome and GF context. However, right MFG and IPL only showed stronger activation in GF than MF context. Additionally, pgACC and mPFC activations were found only in optimal outcome.

Analyses (4). Each lists only what NeuroStore's extraction states; a feature it is silent on is left out. 'Model fit over' is where the model was estimated (an estimate at every voxel of the whole brain, or of a region only). 'Inference over' or 'Inference restricted to' is where significance was tested, which can be a subset of where the model was fit, as in a small-volume correction.

Analysis 28145480-kjuzGPBvqHns: (Opt - Nopt) and (GF - MF) contrasts
  No features were extracted for this analysis.
  Reported peaks: 6 (Table t1)

Analysis 28145480-29zmDogGrRfR: (Opt-Nopt) contrast exclusively masked by (GF-MF) contrast.
  Contrast: Opt; Opt GF; Opt MF > Nopt; Nopt GF; Nopt MF [contrast, within-group]
  Result: contrast
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: FWE; peak-level
  Task: Risky Decision-Making Task; design: event related; stimuli: Array of eight boxes containing seven golds and one devil; Red squares highlighting collected gains or missed chances; Text indicating total gains or missed chances; instructions: Open the next box or stop and collect gains acquired so far by key-press; opening the devil ends the trial and loses all gains.
  Participants: n = 18; age mean 23.94, sd 2.39, min 19.0, max 28.0; 10 female, 0 male
  Measure: bold response (functional bold)
  Design: allocation not applicable; assignment structure observational cohorts
  Model: random-effects model (flexible factorial design in SPM12); general linear model; terms: Outcome; Context; decision-making phase; movement-related variance
  Coordinate space: MNI
  Reported peaks: 7 (Table t2)

Analysis 28145480-DuQAYQ9erSKC: (GF - MF) contrast exclusively masked by (Opt - Nopt) contrast.
  Contrast: GF; Nopt GF; Opt GF > MF; Nopt MF; Opt MF [contrast, within-group]
  Result: contrast
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: FWE; peak-level
  Task: Risky Decision-Making Task; design: event related; stimuli: Array of eight boxes containing seven golds and one devil; Red squares highlighting collected gains or missed chances; Text indicating total gains or missed chances; instructions: Open the next box or stop and collect gains acquired so far by key-press; opening the devil ends the trial and loses all gains.
  Participants: n = 18; age mean 23.94, sd 2.39, min 19.0, max 28.0; 10 female, 0 male
  Measure: bold response (functional bold)
  Design: allocation not applicable; assignment structure observational cohorts
  Model: random-effects model (flexible factorial design in SPM12); general linear model; terms: Outcome; Context; decision-making phase; movement-related variance
  Coordinate space: MNI
  Reported peaks: 11 (Table t3)

Analysis 28145480-YpDBQFS7SiJ2: Nopt - Devil
  Contrast: Nopt; Nopt GF; Nopt MF > Devil [contrast, within-group]
  Result: contrast
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: FWE; peak-level
  Task: Risky Decision-Making Task; design: event related; stimuli: Array of eight boxes containing seven golds and one devil; Red squares highlighting collected gains or missed chances; Text indicating total gains or missed chances; instructions: Open the next box or stop and collect gains acquired so far by key-press; opening the devil ends the trial and loses all gains.
  Participants: n = 18; age mean 23.94, sd 2.39, min 19.0, max 28.0; 10 female, 0 male
  Measure: bold response (functional bold)
  Design: allocation not applicable; assignment structure observational cohorts
  Model: random-effects model (flexible factorial design in SPM12); general linear model; terms: Outcome; Context; decision-making phase; movement-related variance
  Coordinate space: MNI
  Reported peaks: 10 (Table t4)
