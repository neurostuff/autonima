NEUROSTORE RECORD

Title: Multivariate Patterns of Posterior Cortical Activity Differentiate Forms of Emotional Distancing.

Abstract: Distancing is an effective tactic for emotion regulation, which can take several forms depending on the type(s) of psychological distance being manipulated to modify affect. We recently proposed a neurocognitive model of emotional distancing, but it is unknown how its specific forms are instantiated in the brain. Here, we presented healthy young adults (N = 34) with aversive pictures during functional magnetic resonance imaging to directly compare behavioral performance and brain activity across spatial, temporal, and objective forms of distancing. We found emotion regulation performance to be largely comparable across these forms. A conjunction analysis of activity associated with these forms yielded a high degree of overlap, encompassing regions of the default mode and frontoparietal networks as predicted by our model. A multivariate pattern classification further revealed distributed patches of posterior cortical activation that discriminated each form from one another. These findings not only confirm aspects of our overarching model but also elucidate a novel role for cortical regions in and around the parietal lobe in selectively supporting spatial, temporal, and social cognitive processes to distance oneself from an emotional encounter. These regions may provide new targets for brain-based interventions for emotion dysregulation.

Analyses (10). Each lists only what NeuroStore's extraction states; a feature it is silent on is left out. 'Model fit over' is where the model was estimated (an estimate at every voxel of the whole brain, or of a region only). 'Inference over' or 'Inference restricted to' is where significance was tested, which can be a subset of where the model was fit, as in a small-volume correction.

Shared by all analyses:
  Model fit over: whole brain
  Task: Emotion Regulation Task; design: event related; stimuli: 84 negative, 28 neutral, and 28 positive pictures from the International Affective Picture System (IAPS); Cue words VIEW, FAR, TIME, and OBJECTIVE; RELAX screen between trials; instructions: Apply the cued technique for the full duration of stimulus presentation. For distancing techniques, the goal was to decrease emotional responses. Rate e...
  Participants: n = 34; healthy participants; age mean 24.4, sd 3.6; 16 female, 18 male; No participants met BDI or TAS-20 exclusion criteria.
  Design: allocation not applicable; assignment structure observational cohorts
  Coordinate space: MNI

Analysis 31813987-GwXpmTz9PNMj: DISTANCING>negative-VIEW
  Contrast: negative-FAR; negative-TIME; negative-OBJECTIVE > negative-VIEW [contrast, within-group]
  Result: contrast
  Inference restricted to: region of interest
  Thresholding: Voxelwise FDR and clusterwise Monte Carlo simulations using AFNI 3dClustSim; q, FDR < 0.01; cluster-level
  Measure: bold response (functional bold)
  Model: Higher level analyses; general linear model; terms: regulation period by trial type; cue; rating period; intertrial interval; failed-implementation regulation period; temporal derivatives (+1 more)
  Reported peaks: 3 (Table 2)

Analysis 31813987-S9KbyYJmT7PU: OBJECTIVE>negative-VIEW
  Contrast: negative-OBJECTIVE > negative-VIEW [contrast, within-group]
  Result: contrast
  Inference restricted to: region of interest
  Thresholding: Voxelwise FDR and clusterwise Monte Carlo simulations using AFNI 3dClustSim; q, FDR < 0.01; cluster-level
  Measure: bold response (functional bold)
  Model: Higher level analyses; general linear model; terms: regulation period by trial type; cue; rating period; intertrial interval; failed-implementation regulation period; temporal derivatives (+1 more)
  Reported peaks: 3 (Table 2)

Analysis 31813987-gD7MnGnfaX3s: Regression of distancing deactivation on distancing performance
  Contrast: negative-VIEW > negative-FAR; negative-TIME; negative-OBJECTIVE [cross subject regression, within-group]
  Result: association
  Inference restricted to: region of interest
  Thresholding: FDR; q, FDR < 0.05; voxel-level
  Measure: bold response (functional bold)
  Model: regression analysis; general linear model; terms: distancing performance; regulation period by trial type; cue; rating period; intertrial interval; failed-implementation regulation period (+2 more)
  Reported peaks: 1 (Table 2)

Analysis 31813987-aPxKcA3QDdBu: SPATIAL
  Contrast: SPATIAL; negative-FAR [simple effect, within-group]
  Result: multivariate
  Thresholding: Monte Carlo simulations; p < 0.01; cluster-level
  Measure: component loading (functional bold)
  Model: PLS discriminant analysis; general linear model; terms: distancing technique; individual distancing trial regulation periods; other modeled periods; single-volume confound regressors
  Reported peaks: 1 (Table 3)

Analysis 31813987-hUDxzes2Wuq4: OBJECTIVE
  Contrast: OBJECTIVE; negative-OBJECTIVE [simple effect, within-group]
  Result: multivariate
  Thresholding: Monte Carlo simulations; p < 0.01; cluster-level
  Measure: component loading (functional bold)
  Model: PLS discriminant analysis; general linear model; terms: distancing technique; individual distancing trial regulation periods; other modeled periods; single-volume confound regressors
  Reported peaks: 2 (Table 3)

Analysis 31813987-xvx5dLKXQhaK: TEMPORAL
  Contrast: TEMPORAL; negative-TIME [simple effect, within-group]
  Result: multivariate
  Thresholding: Monte Carlo simulations; p < 0.01; cluster-level
  Measure: component loading (functional bold)
  Model: PLS discriminant analysis; general linear model; terms: distancing technique; individual distancing trial regulation periods; other modeled periods; single-volume confound regressors
  Reported peaks: 1 (Table 3)

Analysis 31813987-VYxkkEme3Yon: SPATIAL > negative-VIEW
  Contrast: SPATIAL; negative-FAR > negative-VIEW [contrast, within-group]
  Result: contrast
  Inference over: whole brain
  Thresholding: Voxelwise FDR and clusterwise Monte Carlo simulations using AFNI 3dClustSim; q, FDR < 0.01; cluster-level
  Measure: bold response (functional bold)
  Model: Higher level analyses; general linear model; terms: regulation period by trial type; cue; rating period; intertrial interval; failed-implementation regulation period; temporal derivatives (+1 more)
  Reported peaks: 16 (Table html-table-1)

Analysis 31813987-2KsECmFZejSN: OBJECTIVE > negative-VIEW
  Contrast: negative-OBJECTIVE > negative-VIEW [contrast, within-group]
  Result: contrast
  Inference over: whole brain
  Thresholding: Voxelwise FDR and clusterwise Monte Carlo simulations using AFNI 3dClustSim; q, FDR < 0.01; cluster-level
  Measure: bold response (functional bold)
  Model: Higher level analyses; general linear model; terms: regulation period by trial type; cue; rating period; intertrial interval; failed-implementation regulation period; temporal derivatives (+1 more)
  Reported peaks: 18 (Table html-table-1)

Analysis 31813987-YMbE7zr9iTsd: TEMPORAL > negative-VIEW
  Contrast: TEMPORAL; negative-TIME > negative-VIEW [contrast, within-group]
  Result: contrast
  Inference over: whole brain
  Thresholding: Voxelwise FDR and clusterwise Monte Carlo simulations using AFNI 3dClustSim; q, FDR < 0.01; cluster-level
  Measure: bold response (functional bold)
  Model: Higher level analyses; general linear model; terms: regulation period by trial type; cue; rating period; intertrial interval; failed-implementation regulation period; temporal derivatives (+1 more)
  Reported peaks: 14 (Table html-table-1)

Analysis 31813987-M9vqChh5snC7: 3-way conjunction
  Contrast: negative-FAR; negative-TIME; negative-OBJECTIVE > negative-VIEW [contrast, within-group]
  Result: contrast
  Inference over: whole brain
  Thresholding: Voxelwise FDR and clusterwise Monte Carlo simulations using AFNI 3dClustSim; q, FDR < 0.01; cluster-level
  Measure: bold response (functional bold)
  Model: Higher level analyses; general linear model; terms: regulation period by trial type; cue; rating period; intertrial interval; failed-implementation regulation period; temporal derivatives (+1 more)
  Reported peaks: 5 (Table html-table-1)
