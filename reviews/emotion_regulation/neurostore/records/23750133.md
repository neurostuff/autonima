NEUROSTORE RECORD

Title: Prefrontal inhibition of threat processing reduces working memory interference.

Abstract: Bottom-up processes can interrupt ongoing cognitive processing in order to adaptively respond to emotional stimuli of high potential significance, such as those that threaten wellbeing. However it is vital that this interference can be modulated in certain contexts to focus on current tasks. Deficits in the ability to maintain the appropriate balance between cognitive and emotional demands can severely impact on day-to-day activities. This fMRI study examined this interaction between threat processing and cognition; 18 adult participants performed a visuospatial working memory (WM) task with two load conditions, in the presence and absence of anxiety induction by threat of electric shock. Threat of shock interfered with performance in the low cognitive load condition; however interference was eradicated under high load, consistent with engagement of emotion regulation mechanisms. Under low load the amygdala showed significant activation to threat of shock that was modulated by high cognitive load. A directed top-down control contrast identified two regions associated with top-down control; ventrolateral PFC and dorsal ACC. Dynamic causal modeling provided further evidence that under high cognitive load, top-down inhibition is exerted on the amygdala and its outputs to prefrontal regions. Additionally, we hypothesized that individual differences in a separate, non-emotional top-down control task would predict the recruitment of dorsal ACC and ventrolateral PFC during top-down control of threat. Consistent with this, performance on a separate dichotic listening task predicted dorsal ACC and ventrolateral PFC activation during high WM load under threat of shock, though activation in these regions did not directly correlate with WM performance. Together, the findings suggest that under high cognitive load and threat, top-down control is exerted by dACC and vlPFC to inhibit threat processing, thus enabling WM performance without threat-related interference.

Analyses (5). Each lists only what NeuroStore's extraction states; a feature it is silent on is left out. 'Model fit over' is where the model was estimated (an estimate at every voxel of the whole brain, or of a region only). 'Inference over' or 'Inference restricted to' is where significance was tested, which can be a subset of where the model was fit, as in a small-volume correction.

Shared by all analyses:
  Task: Working Memory Task (unspecified); design: block; stimuli: A box containing one of six letters in one of eight locations, with a random array of letters in the background; Background color indicating Safe or Threat; instructions: Judge whether the box appeared in the same spatial location two or three trials previously and respond with a button press. Safe blocks indicated no possibility of shock;...
  Participants: n = 18; age mean 25.0, sd 5.0, min 21.0, max 40.0; 13 female, 0 male
  Measure: bold response (functional bold)
  Design: allocation not applicable; assignment structure observational cohorts
  Model: Higher-level mixed effect analysis using OLS; fixed effects analysis; First-level GLM; terms: demeaned dichotic listening scores; demeaned belief in receiving a shock; WM Load; Threat; anxiety rating period; six motion parameters
  Coordinate space: MNI152_T1_2 mm_brain

Analysis 23750133-DcZHoLtFjavz: High Load > Low Load Uncorrected
  Contrast: High Load; High Load/Safe; High Load/Threat > Low Load; Low Load/Safe; Low Load/Threat [contrast, within-group]
  Result: contrast
  Model fit over: whole brain
  Thresholding: none; z < 2.3; voxel-level
  Reported peaks: 7 (Table t1)

Analysis 23750133-XK3PGq9HqB7m: Threat > Safety
  Contrast: Threat; Low Load/Threat; High Load/Threat > Safety; Low Load/Safe; High Load/Safe [contrast, within-group]
  Result: contrast
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: Random Field Theory cluster thresholding; z < 2.3; cluster-level
  Reported peaks: 7 (Table t1)

Analysis 23750133-shjRX7tXUYnn: Top-down control contrast: WM Load/Threat > Others
  Contrast: High Load; High Load/Safe; High Load/Threat; Threat; Low Load/Threat > Low Load; Low Load/Safe; Low Load/Threat; Safe; High Load/Safe [interaction, within-group]
  Result: contrast
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: Random Field Theory cluster thresholding; z < 2.3; cluster-level
  Reported peaks: 7 (Table t1)

Analysis 23750133-o3VrM6f5CUbU: Emotion modulation: Low Load/Threat > Others (bilateral amygdala mask)
  Contrast: Low Load; Low Load/Safe; Low Load/Threat; Threat; High Load/Threat > High Load; High Load/Safe; High Load/Threat; Safe; Low Load/Safe [interaction, within-group]
  Result: contrast
  Model fit over: region of interest
  Inference over: whole brain
  Thresholding: Random Field Theory cluster thresholding; z < 2.3; cluster-level
  Regions: bilateral amygdala mask (defined by atlas)
  Reported peaks: 2 (Table t1)

Analysis 23750133-n42dCNpqgN74: Dichotic listening: Top-down control contrast regression analysis
  Contrast: High Load; High Load/Safe; High Load/Threat; Threat; Low Load/Threat > Low Load; Low Load/Safe; Low Load/Threat; Safe; High Load/Safe [cross subject regression, within-group]
  Result: association
  Model fit over: whole brain
  Inference over: whole brain
  Thresholding: Random Field Theory cluster thresholding; z < 2.3; cluster-level
  Reported peaks: 12 (Table t2)
