NEUROSTORE RECORD

Title: Multivariate pattern analysis detects distinct neural representations of fMRI-based lateralized neurofeedback for cognitive reappraisal training in major depressive disorder.

Abstract: Neurofeedback (NF)-supported cognitive reappraisal training has shown promise for improving emotion regulation in psychiatric disorders. A previous real-time functional magnetic resonance imaging NF (rt-fMRI NF) study in patients with major depressive disorder (MDD) and healthy individuals revealed better self-regulation and more use of reappraisal strategies for left compared to right ventrolateral prefrontal cortex (vlPFC) modulation. However, univariate approaches failed to detect this lateralized effect on the whole-brain level. Multivariate pattern analysis (MVPA) may detect such effects by detecting spatially distributed neural representations beyond cluster-wise activation differences. Here, we applied MVPA to examine whether targeting different hemispheric regions (left vs. right vlPFC) leads to distinct neural representations and corresponding group differences. This secondary data analysis examined rt-fMRI NF data from 37 patients with MDD and 37 healthy controls. A whole-brain searchlight multivariate pattern classification (MVPC) decoded brain activity distinguishing left- and right-vlPFC NF. Representational similarity analysis (RSA)-based pattern consistency, defined as the ratio of mean similarity among pairwise multivoxel patterns within each condition to that of all conditions, was calculated to estimate neural encoding stability in 20 predefined emotion regulation regions. Searchlight MVPC revealed high classification accuracies in key fronto-limbic emotion regulation regions, e.g., inferior frontal gyrus (IFG), insula, and anterior cingulate cortex (ACC), as well as related cognitive and motor control area, such as supplementary motor area (SMA). Pattern consistency during left-vlPFC NF was significantly lower in frontal regions in the MDD compared to the control group. These results demonstrate that multivariate approaches can capture distributed neural differences during NF-guided emotion regulation. Searchlight findings link NF target laterality to the reconfiguration of local representational structure, which may be crucial for cognitive flexibility and executive function. Encoding instability in MDD during left-vlPFC NF may reflect underlying pathophysiology. MVPA offers a valuable tool for detecting novel neural evidence of complex cognitive and affective processes, extending the exploration of neural differences of lateralized NF-guided cognitive reappraisal from activation level to representational decoding.

Analyses (4). Each lists only what NeuroStore's extraction states; a feature it is silent on is left out. 'Model fit over' is where the model was estimated (an estimate at every voxel of the whole brain, or of a region only). 'Inference over' or 'Inference restricted to' is where significance was tested, which can be a subset of where the model was fit, as in a small-volume correction.

Shared by all analyses:
  Result: multivariate
  Model fit over: searchlight
  Task: Emotion Regulation Task; design: event related; stimuli: 72 negative-valence pictures from the International Affective Picture System (IAPS), matched for valence and arousal; Fixation crosses; Numerical neurofeedback values and placeholder symbols; instructions: Passively view pictures on view trials; on reappraise trials use flexible, personalized reinterpretation to upregulate target-region acti...
  Measure: decoding performance (functional bold)
  Design: allocation randomized; assignment structure crossover; blinding double blind
  Model: two-sample t-test with one-sample contrast settings; searchlight MVPC; trial-wise general linear model; terms: group; NF condition; trial regressors
  Coordinate space: MNI

Analysis 42425188-PoHPnGu9Vifk: All
  Contrast: All (patients and healthy participants) [simple effect, between-group]
  Inference over: whole brain
  Thresholding: FWE; FWE-corrected p < 5e-11; cluster extent 2000; voxel-level
  Participants: n = 74; patients and healthy participants; age mean 32.3; 34.3, sd 12.8; 12.9; 31 female, 0 male; DSM-IV; Structured Clinical Interview for DSM-IV (SCID-IV); Acute MDD; five patients excluded due to symptom remission and data anomalies.
  Medical condition: primary: major depressive disorder; Depressive Disorder
  Reported peaks: 1 (Table tbl0001)

Analysis 42425188-PkJJRKfwZttT: HC
  Contrast: HC (healthy participants) [simple effect, within-group]
  Inference over: whole brain
  Thresholding: FWE; FWE-corrected p < 1e-06; cluster extent 500; voxel-level
  Participants: n = 37; healthy participants; age mean 32.3, sd 12.8; 15 female, 0 male
  Reported peaks: 3 (Table tbl0001)

Analysis 42425188-qzWhWJwTFxaJ: MDD
  Contrast: MDD (patients) [simple effect, within-group]
  Inference over: whole brain
  Thresholding: FWE; FWE-corrected p < 1e-06; cluster extent 500; voxel-level
  Participants: n = 37; patients; age mean 34.3, sd 12.9; 16 female, 0 male; DSM-IV; Structured Clinical Interview for DSM-IV (SCID-IV); Acute MDD; five patients excluded due to symptom remission and data anomalies.
  Medical condition: primary: major depressive disorder; Depressive Disorder
  Reported peaks: 4 (Table tbl0001)

Analysis 42425188-mQCSySejxCHy: Searchlight analysis in native space (HC > MDD)
  Contrast: HC (healthy participants) > MDD (patients) [contrast, between-group]
  Thresholding: none; uncorrected p < 0.001; voxel-level
  Participants: n = 74; patients and healthy participants; age mean 32.3; 34.3, sd 12.8; 12.9; 31 female, 0 male; DSM-IV; Structured Clinical Interview for DSM-IV (SCID-IV); Acute MDD; five patients excluded due to symptom remission and data anomalies.
  Medical condition: primary: major depressive disorder; Depressive Disorder
  Reported peaks: 1 (Table tbl0002)
