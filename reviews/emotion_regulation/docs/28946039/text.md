NEUROSTORE RECORD

Title: Disrupted amygdala-prefrontal connectivity during emotion regulation links stress-reactive rumination and adolescent depressive symptoms.

Abstract: Rumination in response to stress (stress-reactive rumination) has been linked to higher levels of depressive symptoms in adolescents. However, no work to date has examined the neural mechanisms connecting stress-reactive rumination and adolescent depressive symptoms. The present work attempted to bridge this gap through an fMRI study of 41 adolescent girls (Mage=15.42, SD=0.33) - a population in whom elevated levels of depressive symptoms, rumination, and social stress sensitivity are displayed. During the scan, participants completed two tasks: an emotion regulation task and a social stress task. Using psychophysiological interaction (PPI) analyses, we found that positive functional connectivity between the amygdala and ventrolateral prefrontal cortex (VLPFC) during the emotion regulation task mediated the association between stress-reactive rumination and depressive symptoms. These results suggest that stress-reactive rumination may interfere with the expression and development of neural connectivity patterns associated with effective emotion regulation, which may contribute, in turn, to heightened depressive symptoms.

Analyses (3). Each lists only what NeuroStore's extraction states; a feature it is silent on is left out. 'Model fit over' is where the model was estimated (an estimate at every voxel of the whole brain, or of a region only). 'Inference over' or 'Inference restricted to' is where significance was tested, which can be a subset of where the model was fit, as in a small-volume correction.

Shared by all analyses:
  Result: association
  Connectivity: connectivity method gppi; inference target connectivity parameter; seed regions bilateral amygdala
  Model fit over: whole brain
  Inference over: whole brain
  Regions: bilateral amygdala (defined by atlas)
  Task: Emotion Regulation Task; design: block; stimuli: NimStim photographs of women expressing negative and positive emotions; half African American and half European American models; instructions: Passively observe faces in passive blocks; in active blocks match the facial expression to one of two emotion labels and select the correct label with a button response.
  Participants: n = 41; age mean 15.42, sd 0.33; 41 female, 0 male
  Measure: connectivity strength (functional bold)
  Design: allocation single arm; assignment structure single group
  Coordinate space: MNI

Analysis 28946039-LXSwqQNwfDYc: Stress-Reactive Rumination
  Contrast: NegLabel > NegObserve [cross subject regression, within-group]
  Thresholding: AFNI 3dFWHMx spatial autocorrelation function and 3dClustSim cluster-size correction, following Eklund et al. (2016); p < 0.005; cluster extent 66; cluster-level
  Model: whole brain PPI regression; fixed-effects general linear model; terms: stress-reactive rumination; emotion regulation condition
  Reported peaks: 4 (Table tbl0005)

Analysis 28946039-Vk2XzEHgKBiD: Depressive Symptoms
  Contrast: NegLabel > NegObserve [cross subject regression, within-group]
  Thresholding: AFNI 3dFWHMx spatial autocorrelation function and 3dClustSim cluster-size correction, following Eklund et al. (2016); p < 0.005; cluster extent 66; cluster-level
  Model: whole brain PPI regression; fixed-effects general linear model; terms: depressive symptoms; emotion regulation condition
  Reported peaks: 2 (Table tbl0005)

Analysis 28946039-sUA92UWTkNNY: Whole-brain regression with stress-reactive rumination for the PosLabel > PosObserve contrast in the PPI with the amygdala as a seed region.
  Contrast: PosLabel > PosObserve [cross subject regression, within-group]
  Thresholding: AFNI 3dFWHMx spatial autocorrelation function and 3dClustSim cluster-size correction, following Eklund et al. (2016); p < 0.005; cluster extent 71; cluster-level
  Model: whole brain PPI regression; fixed-effects general linear model; terms: stress-reactive rumination; emotion regulation condition
  Reported peaks: 2 (Table tbl0010)
