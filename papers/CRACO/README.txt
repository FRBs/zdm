########## INTRODUCTION ########

This README file describes code which creates CRACO survey
files and associated data, and generates plots analysing
CRACO performance.

The first problem we need to address is changing ASKAP conditions.
The zDm code relies on each "survey" having a characteristic 
duration, frequency range, telescope beam, time resolution etc.

However, CRACO conditions vary greatly, with time, beam setup,
number of channels, integration time etc. Much of the code
here therefore aims to condense many of these variables
via simple scaling relationships into a small set of
survey files, with two characteristic frequenices
(900 and 1300 MHz) and a small number of integration times,
in units of 1.7ms.

It does this by using simple scaling relationships for:
- bandwidth
- RFI fraction
- beam setup
- number of antennas
to scale effective observing time to nominal values of the above.


####### HOW IT WORKS ########

These files process logs from CRACO observation files (in "Logs/"), and generate necessary inputs to zDM

The scripts are currently set up to do this for survey data of integer multiples of 1.7ms
time integration, i.e. 3.4, 6.8, 13.6 etc

Please regenerate the data by running through in the following order:

#0: get log files
There are two log files used for this work. Firstly, the observations logfile - please see 
https://github.com/Andywang201605/craco_zdm_modelling/blob/main/frb/CRACO_FRB_zdm.derived.csv
and 
https://github.com/Andywang201605/craco_zdm_modelling/blob/main/data/craco_survey_86250_db.csv
(note the date on the latter file - this will be updates)

Save these files to the "Logs/" directory

#1: get_configs
This routine reads in the log file, updates it with derived data, and re-saves it under Logs. It then looks up unique observing configurations, and prints them to screen

The current logfile is craco_survey_86250_db.csv

Produces "Logs/configs_*.csv" "Logs/itsamp_*.csv", where
* is 1,2,4,8,16,64 are the time durations, in units of 1.728ms,
of CRACO integrations

This also generates level 0 weights:
    df["w_tot"] = df["w_nant"] * df["w_goodfrac"] * df["w_bandwidth"]
    df["t_eff"] = df["tobs"] * df["w_tot"]
based on number of antennas, good fraction, and bandwidth
This is to correctly weight factors used directly in zdm simulations,
i.e. beams, search DMs, etc.

#2: sim_configs
The routine loops over all previously identified configs (above), and generates
CRACO beams for them. Note these beams do not care about integration time
Thus, only new configs need to be generated when a new setup is detected in the
log files. These configs are stored in BeamHistogram.

#3: weight_configs.py

MANUAL #1: copy zdm/data/BeamData/CRACO_900_bins.npy to BeamHistograms/craco_histogram_bins.npy

This loads in beam histograms, and weights them according to weights derived in Logs/configs_*.dat.
It then generates final beam patters for CRACO 900 and CRACO 1300 MHz observations.
The weights are added to the logfiles, Logs/configs_*.csv and Logs/itsamp_*.csv

These are output in zdm/data/BeamData

This also outputs the total effective beam sensitivity (\int B^-1.5 d \Omega).
Note this is relative - still TBD what the correct normalisation should be.

#4: plot_beams
This simply plots the previously generated beams. It also generates numerous plots of the individual components, and a plot including the primary beamshape only.

Plots are generated in Plots/


#5: python make_dm_response.py
Calculates a DM mask, which represents the different limitations of maximum DM over the survey. This should be copied to zdm/data/Efficiencies/

The units of the mask are in effective deg^2 hrs.


#6 gen_diagnostics.py
This generates plots of mean frequency etc etc, and averaged weightings
factors over the entire survey

It also generates FRB surveys.

It also prints some latex tables to screen to be used for the Wang et al CRACO paper

#8 plot_[900 or 1300]_alternatives.py and plot_[900 or 1300]_improvements.py
Calculates total rates, and plots zDM curves, for various alternative configurations of CRACO, in order to evalaute the effect of various inefficiencies or future improvements

Or, create the ICS-like options, where FRBs have identical DM and width response to ICS observations.

It also creates .npy files which save the width and dm efficiency info.
These are written to disk, and read in by gen_diagnostics.

These two plotting scripts may also contain old code for calculating different alternative
setups and configurations.

They print out some relative rates of different surveys too.

####### Now it's time to actually make the CRACO surveys!!! ############


#9: re-run gen_diagnostics.py, which will now take in the width and dm efficiency, and use the printed tables now
with these factors estimated

#10 plot_ASKAP_CRACO.py
This script plots the rate of FRB detections for these different surveys

Copy down the numbers into the rate table in the appendix




