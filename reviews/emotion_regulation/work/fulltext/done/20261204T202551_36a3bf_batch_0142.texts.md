======== ITEM 32276238: Changes in functional connectivity with cognitive behavioral therapy for social anxiety disorder predict outcomes at follow-up. ========
NEUROSTORE RECORD

Title: Changes in functional connectivity with cognitive behavioral therapy for social anxiety disorder predict outcomes at follow-up.

Abstract: Approximately half of individuals with Social Anxiety Disorder (SAD) treated with psychological intervention do not achieve clinically significant improvement or retain long-term gains. Neurobiological models of SAD propose that disruptions in functioning of amygdala-prefrontal circuitry is implicated in short-term treatment response. However, whether treatment-related changes in functional connectivity predict long-term well-being after psychotherapy is unknown. Patients with SAD completed an incidental emotion regulation task during fMRI before and after treatment with cognitive behavioral therapy or acceptance and commitment therapy (n = 23, collapsed across groups). Psychophysiological interaction analyses using amygdala seed regions were conducted to assess changes in functional connectivity from pre-to post-treatment that predicted symptom change from 6 to 12-month follow-up. Negative change (i.e., greater inverse/weaker positive) in amygdala connectivity with the
dorsomedial prefrontal cortex (dmPFC) and dorsal anterior cingulate cortex (dACC) predicted greater symptom reduction during follow-up. Positive change in amygdala connectivity with the cerebellum, fusiform gyrus, and pre-central and post-central gyri predicted less symptom reduction (e.g., no change or worsening). Results suggest that strengthened amygdala connectivity with regulatory regions may promote better long-term outcomes, whereas changes with visual and sensorimotor regions may represent sensitization to emotion-related cues, conferring poorer outcomes. Clinical implications for treatment personalization are discussed, should effects replicate in larger samples.

Analyses (2). Each lists only what NeuroStore's extraction states; a feature it is silent on is left out. 'Model fit over' is where the model was estimated (an estimate at every voxel of the whole brain, or of a region only). 'Inference over' or 'Inference restricted to' is where significance was tested, which can be a subset of where the model was fit, as in a small-volume correction.

Shared by all analyses:
  Contrast: Affect Label; Post > Gender Label; Pre [cross subject regression, within-group]
  Result: connectivity
  Connectivity: connectivity method gppi; inference target connectivity parameter; seed regions left amygdala
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: AFNI 3dFWHMx autocorrelation (-acf) function and 3dClustSim; p < 0.005; cluster extent 68; cluster-level
  Regions: left amygdala (defined by atlas)
  Task: Emotion Regulation Task; design: block; stimuli: Images of emotional facial expressions (anger, fear, disgust); Geometric shapes; Instruction cues; Fixation cross; instructions: Choose which of two words matches the facial expression during Affect Label, or which name matches the gender of the face during Gender Label.
  Participants: n = 23; patients; age mean 26.65, sd 6.12; 11 female, 12 male; Anxiety Disorders Interview Schedule-IV; Mean pre-treatment SAD CSR 5.47 (SD 0.89); mean 6MFU CSR 3.30 (SD 1.72); mean 12MFU CSR 3.87 (SD 1.63).
  Medical condition: primary: social phobia; Social Phobia
  Measure: connectivity strength (functional bold)
  Design: allocation randomized; assignment structure parallel
  Model: one sample t-test with covariates; Generalized psychophysiological interaction (gPPI); terms: follow-up symptom change score; pre-treatment symptom composite score; condition; scan occasion; motion parameters
  Coordinate space: MNI

Analysis 32276238-AdhGAHJ4gmiA: Affect Label > Gender Label
  Reported peaks: 3 (Table tbl2)

Analysis 32276238-LFmBAFpZJPvo: Gender Label > Affect Label
  Reported peaks: 2 (Table tbl2)

======== ITEM 32276411: Mesocorticolimbic Interactions Mediate fMRI-Guided Regulation of Self-Generated Affective States. ========
NEUROSTORE RECORD

Title: Mesocorticolimbic Interactions Mediate fMRI-Guided Regulation of Self-Generated Affective States.

Abstract: Increasing evidence shows that the generation and regulation of affective responses is associated with activity of large brain networks that also include phylogenetically older regions in the brainstem. Mesencephalic regions not only control autonomic responses but also participate in the modulation of autonomic, emotional, and motivational responses. The specific contribution of the midbrain to emotion regulation in humans remains elusive. Neuroimaging studies grounding on appraisal models of emotion emphasize a major role of prefrontal cortex in modulating emotion-related cortical and subcortical regions but usually neglect the contribution of the midbrain and other brainstem regions. Here, the role of mesolimbic and mesocortical networks in core affect generation and regulation was explored during emotion regulation guided by real-time fMRI feedback of the anterior insula activity. The fMRI and functional connectivity analysis revealed that the upper midbrain significantly
contributes to emotion regulation in humans. Moreover, differential functional interactions between the dopaminergic mesocorticolimbic system and frontoparietal networks mediate up and down emotion regulatory processes. Finally, these findings further indicate the potential of real-time fMRI feedback approach in guiding core affect regulation.

Analyses (2). Each lists only what NeuroStore's extraction states; a feature it is silent on is left out. 'Model fit over' is where the model was estimated (an estimate at every voxel of the whole brain, or of a region only). 'Inference over' or 'Inference restricted to' is where significance was tested, which can be a subset of where the model was fit, as in a small-volume correction.

Shared by all analyses:
  Result: contrast
  Model fit over: whole brain
  Inference over: whole brain
  Task: Emotion Regulation Task; design: block; stimuli: Graduated thermometer displaying changes of BOLD response; Arrow cue for up regulation; Cross hair cue for down regulation; instructions: Modulate the intensity of recalled emotional memories and imagery of personally relevant affective episodes guided by increasing or decreasing thermometer bars. Participants were told the feedback represented an u...
  Participants: n = 17; healthy participants; age mean 25.13, sd 4.09; 9 female, 0 male
  Measure: bold response (functional bold)
  Design: allocation single arm; assignment structure single group; blinding Participants were unaware that the feedback represented anterior-insula activity.
  Model: second-level random effects group analysis; fixed-effects general linear model; terms: emotion regulation condition; movement parameters
  Coordinate space: MNI

Analysis 32276411-rFeCb8vpR8AC: Up > Down
  Contrast: up emotion regulation > down emotion regulation [contrast, within-group]
  Thresholding: probabilistic threshold-free cluster enhancement (pTFCE); p < 0.001; cluster-level
  Reported peaks: 9 (Table brainsci-10-00223-t001)

Analysis 32276411-CxV3gkTghxcK: down > up emotion regulation
  Contrast: down emotion regulation > up emotion regulation [contrast, within-group]
  Thresholding: pTFCE; p < 0.005; cluster-level
  Reported peaks: 2
