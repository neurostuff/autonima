NEUROSTORE RECORD

Title: Takotsubo syndrome: How the broken heart deals with negative emotions.

Abstract: OBJECTIVES: Patients suffering from Takotsubo syndrome have a higher prevalence of anxiety and depressive disorders compared to those with acute myocardial infarction and might thus show impaired regulation and processing of emotions.
METHODS: In this cross-sectional study, neural activity during an emotional picture processing task was examined in 26 Takotsubo patients (on average 27 months after the Takotsubo event) and 22 healthy age- and gender-matched control subjects undergoing functional magnetic resonance imaging. Imaging data were analyzed with two complementary approaches: First, univariate analysis was used to detect brain regions showing condition-specific differences in mean neural activity between groups. Second, multivariate pattern analysis was applied to decode the experimental conditions from individual activity patterns.
RESULTS: In the univariate analysis approach, patients showed lower bilateral superior parietal activity during the processing of negative expected pictures compared to the control subjects. The multivariate pattern analysis revealed group differences in decoding negative versus neutral pictures from a widespread network consisting of frontal, parietal, occipital, and cerebellar brain regions. Additionally, differences in decoding the expectation of a negative versus positive upcoming picture were observed in the visual cortex.
CONCLUSION: The lower involvement of brain regions observed in Takotsubo patients suggests an impairment in emotion regulation, which might be of etiological importance in this brain-heart disease.

Analyses (4). Each lists only what NeuroStore's extraction states; a feature it is silent on is left out. 'Model fit over' is where the model was estimated (an estimate at every voxel of the whole brain, or of a region only). 'Inference over' or 'Inference restricted to' is where significance was tested, which can be a subset of where the model was fit, as in a small-volume correction.

Shared by all analyses:
  Thresholding: FWE-corrected non-parametric permutation tests; p < 0.001; cluster extent 10; cluster-level
  Task: Affective Picture Viewing Task; design: event related; stimuli: International Affective Picture System (IAPS) pictures containing positive, negative, and neutral emotional content; White cue symbols: ∪, ∩, –, |; White fixation dot; instructions: The meaning of the symbols was explained to the subjects before the fMRI scanning session.
  Participants: n = 48; patients and healthy participants; age mean 60.0; 55.36, sd 15.54; 15.77; 39 female, 0 male; InterTAK diagnostic criteria; Time between episode and MRI: 822.42 ± 817.63 days. HADS anxiety: 6.32 ± 4.09 (n=25); HADS depression: 3.44 ± 3.69 (n=25). Left ventricular ejection fraction: 45.46 ± 13.91% (n=26).; HADS anxiety: 3.27 ± 3.58 (n=22); HADS depression: 1.82 ± 2.44 (n=22).
  Medical condition: primary: Tako-tsubo cardiomyopathy; Cardiovascular Disease; comorbid: coronary artery disorder; Coronary Artery Disease
  Design: allocation not applicable; assignment structure observational cohorts
  Coordinate space: MNI

Analysis 31884222-JY3RvfF88QuN: Control subjects > Takotsubo patients
  Contrast: Control subjects; NegExpPic (healthy participants) > Takotsubo patients; PosExpPic (patients) [interaction, between-group]
  Result: contrast
  Model fit over: region of interest
  Inference restricted to: region of interest
  Regions: visual-emotional mask (defined by prior literature)
  Measure: bold response (functional bold)
  Model: Between-subject random effects two-sample t-tests; First-level general linear model; terms: group; expectation condition; picture condition; six motion parameters
  Reported peaks: 2 (Table tbl0002)

Analysis 31884222-SmYVehrLKjAU: Control subjects > Takotsubo patients
  Contrast: Control subjects; NegExp (healthy participants) > Takotsubo patients; PosExp (patients) [interaction, between-group]
  Result: multivariate
  Model fit over: searchlight
  Inference restricted to: region of interest
  Measure: decoding performance (functional bold)
  Model: Between-subject random effects two-sample t-tests; searchlight analysis; Separate GLM for each contrast of interest; terms: group; decoded condition; six motion parameters
  Reported peaks: 2 (Table tbl0003)

Analysis 31884222-yZY8ofeW4r2X: Control subjects > Takotsubo patients
  Contrast: Control subjects; NegExpPic (healthy participants) > Takotsubo patients; NeutrExpPic (patients) [interaction, between-group]
  Result: multivariate
  Model fit over: searchlight
  Inference restricted to: region of interest
  Measure: decoding performance (functional bold)
  Model: Between-subject random effects two-sample t-tests; searchlight analysis; Separate GLM for each contrast of interest; terms: group; decoded condition; six motion parameters
  Reported peaks: 3 (Table tbl0003)

Analysis 31884222-UrfmXuMrUi2s: Control subjects > Takotsubo patients
  Contrast: Control subjects; NegExpPic (healthy participants) > Takotsubo patients; NeutrExpPic (patients) [interaction, between-group]
  Model fit over: searchlight
  Inference over: whole brain
  Measure: decoding performance (functional bold)
  Model: Between-subject random effects two-sample t-tests; searchlight analysis; Separate GLM for each contrast of interest; terms: group; decoded condition; six motion parameters
  Reported peaks: 7 (Table tbl0004)
