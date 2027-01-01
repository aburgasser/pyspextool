# Functions for batch reduction using pyspextool
# General procedure:
# - read in files in a given folder and process into a log file and batch driver file
#  -- subprocesses: files --> database, database --> log, database --> driver
# - user checks logs and driver files to ensure they are correct
# - run through reduction steps based on driver file
#  -- subprocesses: 
#	--> read driver 
#	--> do all calibrations (--> QA) 
#	--> conduct pairwise subtraction (--> QA)
#	--> extract standards (--> QA) 
#	--> extract targets (--> QA) 
#	--> combine spectra (--> QA) 
#	--> flux/telluric correction (--> QA)
#	--> merge SXD/LXD (--> QA)
#	--> rename files (--> QA)
#

# NOTE: WORKING DRAFT
# CHANGES:
# - process folder improvements
#  o dealing with failure to change names and resulting confusion over fix/move and standard match
#  o ensuring flat/wave aligns with mode AND slit
# - driver file improvements
#  o set psf width
#  o set number of sources
# - test A-SKY reductions
# - batch reduction order
#  o finish pairwise subtraction before going onto extraction (if interrupted)
# - other tasks
#  o finish docstrings
#  o readthedocs

# standard packages
import copy
from datetime import datetime
import getpass
import glob
from io import StringIO
import logging
logger = logging.getLogger(__name__)
import os
import re
import shutil
import sys
import warnings
import yaml

# external packages
from astropy.coordinates import SkyCoord,match_coordinates_sky
#from astropy.coordinates import Angle,SkyCoord,Galactic,BarycentricTrueEcliptic,match_coordinates_sky,search_around_sky
from astropy.io import fits
from astroquery.simbad import Simbad
Simbad.TIMEOUT = 60
from astropy.table import Table
from astropy.time import Time
from astropy.utils.exceptions import AstropyWarning
warnings.simplefilter('ignore', category=AstropyWarning)
from astroquery.xmatch import XMatch
XMatch.TIMEOUT = 180 # time out for XMatch search
import astropy.units as u
#import ast
import numpy as np
import pandas as pd
pd.set_option('mode.chained_assignment',None) # suppress pandas warnings

# imports from other parts of pyspextool
import pyspextool as ps
from pyspextool import config as setup
from pyspextool.io.read import read_flat_fits
from pyspextool.batch import qa
from pyspextool.io.files import extract_filestring,make_full_path
from pyspextool.io.read import read_spectra_fits
from pyspextool.utils.arrays import numberList
from pyspextool.io.simbad_mirrors import simbad_available
from pyspextool.pyspextoolerror import pySpextoolError
from pyspextool.plot.plot_spectra import plot_spectra

VERSION = '2026 Dec17'

ERROR_CHECKING = True
DIR = os.path.dirname(os.path.abspath(__file__))
CODEDIR = ps.__path__[0]

MOVING_MAXSEP = 15. # max separation for fixed target in arcsec
MOVING_ANGRATE = 15. # max moving rate for fixed target in arcsec/hr
MOVING_MINTIME = 0.2 # min time for moving rate for fixed target in arcsec/hr
SKIP_ANGSTEP = 3600. # separation in arcsec indicating this is a movement without change in name
INSTRUMENT_DATE_SHIFT = Time('2014-07-01').mjd # date spex --> uspex
ARC_NAME = 'arc_lamp'
FLAT_NAME = 'flat_lamp'
DRIVER_DEFAULT_FILENAME = 'driver.txt'
BACKUP_INSTRUMENT_DATA_URL = 'https://drive.google.com/drive/folders/1hxWS9a4G41qh9d_tk_eAx2aOmJrKvPe6?usp=sharing'
BACKUP_REDUCTION_DATA_URL = 'https://drive.google.com/drive/folders/1fK345gOCKHtffluiFjPLUuRYbS7tK_yl?usp=sharing'

# matching targets to standards
MATCH_STATS = {
	'AIRMASS': {'scale': 0.1, 'limit': 0.25},
	'MJD': {'scale': 1/12, 'limit': 1/6.},
	'SEPARATION': {'scale': 10, 'limit': 25.}
}
# largest airmass difference between a source and the calibrations closest in file number
CALIBRATION_AIRMASS_LIMIT = 0.5

# dead readout channels in the original SpeX detector
DEAD_COLUMN_THRESHOLD = 0.1 # dead if below this fraction of the neighboring columns
DEAD_COLUMN_MIN_COUNTS = 10. # minimum counts for this comparison
DEAD_COLUMN_FOLDER_SUFFIX = '_repaired'
# a dead channel is 64 columns; more than this in one frame is a partial readout, which cannot be repaired
DEAD_COLUMN_MAX = 64

# smallest number of flats that makes a usable flat field
CALIBRATION_MIN_FLATS = 2

# arc frames with the lamp on and off
ARC_LAMP_KEYWORD = 'ARG_SRC'
ARC_PAIR_SETTINGS = ['GRAT','SLIT','ITIME','CO_ADDS','DIVISOR']

# spectral types of solar-type standards for moving targets; any luminosity class, so giants are included
SOLAR_STANDARD_RANGE = ['F5','G8']

# common moving targts (upper case only)
COMMON_MOVING_TARGETS = ['MERCURY','VENUS','JUPITER','SATURN','URANUS','NEPTUNE','PLUTO','EUROPA','CALLISTO','GANYMEDE','IO','TITAN','TRITON','CERES','PALLAS']

# modes to ignore
IGNORE_MODES = ['LongSO','LowRes60','ShortSO']
IGNORE_SLITS = ['0.3x60','0.5x60','0.8x60','1.6x60','3.0x60','Mirror']

# this is the data to extract from header, with options for header keywords depending on when file was written
HEADER_DATA={
	'UT_DATE': ['DATE_OBS'],
	'UT_TIME': ['TIME_OBS'],
#	'MJD': ['MJD_OBS'],
	'NAME': ['OBJECT','TCS_OBJ'],
	'RA': ['RA','TCS_RA'],
	'DEC': ['DEC','TCS_DEC'],
	'HA': ['HA','TCS_HA'],
	'PA': ['POSANGLE'],
	'AIRMASS': ['AIRMASS','TCS_AM'],
	'INTEGRATION': ['ITIME'],
	'COADDS': ['CO_ADDS'],
	'SLIT': ['SLIT'],
	'MODE': ['GRAT'],
	'BEAM': ['BEAM','NOD'],
	'PARALLACTIC': ['TCS_PA'],
	'PROGRAM': ['PROG_ID'],
	'OBSERVER': ['OBSERVER'],
	'TYPE': ['DATATYPE'],
}

# these are default parameters for generating the log
LOG_PARAMETERS = {
	'FILENAME': 'log.csv',
	'COLUMNS' : ['FILE','NOD','NAME','TYPE','FIX-MOVE','PS-EX','RA','DEC','SHORTNAME',\
		'UT_DATE','UT_TIME','MJD','AIRMASS','INTEGRATION','COADDS','INSTRUMENT','SLIT','MODE','PROGRAM','OBSERVER',\
		'LIT_SEP','LIT_NAME','LIT_SPT','LIT_BMAG','LIT_VMAG','LIT_JMAG','LIT_HMAG','LIT_KMAG'],
	'HTML_TEMPLATE_FILE' : os.path.join(DIR,'log_template.html'),
	'BASE_HTML': r'<!DOCTYPE html>\n<html lang="en">\n\n<head>\n<title>SpeX Log</title>\n</head>\n\n<body>\n<h1>SpeX Log</h1>\n\n[TABLE]\n\n</body>\n</html>',	
}

# these are default batch reduction parameters applied to all reductions for a given dataset
BATCH_PARAMETERS = {
	'INSTRUMENT': 'spex',
	'DATA_FOLDER': '',
	'REPAIRED_FILES': 'None',
	'SUBTRACTED_ARCS': 'None',
	'DROPPED_FILES': 'None',
	'CALS_FOLDER': '',
	'PROC_FOLDER': '',
	'QA_FOLDER': '',
	'QA_IMAGE_FOLDER': 'images',
	'QA_SPECTRA_FOLDER': 'spectra',
	'FLAT_FILE_PREFIX': 'flat',
	'ARC_FILE_PREFIX': 'arc',
	'SCIENCE_FILE_PREFIX': 'spc',
	'SPECTRA_FILE_PREFIX': 'spectra',
	'COMBINED_IMAGE_FILE_PREFIX': 'combim',
	'COMBINED_SPECTRA_FILE_PREFIX': 'combspec',
	'COMBINED_SPECTRA_IMAGE_FILE_PREFIX': 'spectra-combim',
	'TELLURIC_FILE_PREFIX': 'telluric',
	'CALIBRATED_FILE_PREFIX': 'calspec',
	'CALIBRATED_FILE_SUFFIX': 'comb',
	'MERGED-ORDERS_FILE_PREFIX': 'merged-orders',
	'MERGED-ORDERS_FILE_SUFFIX': 'merged-orders',
	'PROGRAM': '',
	'OBSERVER': '',
	'PLOT_TYPE': '.png', 
	'CALIBRATIONS': True,
	'PROFILE-CHECK': True,
	'EXTRACT': True,
	'COMBINE': True,
	'FLUXTELL': True,
	'MERGE': True,
	'RENAME': True,
	'PAUSE': False,
	'OVERWRITE': False,
}

EXTRACTION_NODS = ['A-B','A','A-SKY']

# NEW DRIVER FORMAT
# these are required parameters for standard sequences
STANDARD_PARAMETERS_REQUIRED = {
	'KEY': 'STD_SET',
	'MODE': 'SXD',
	'SLIT': '0.8x15',
	'FIX-MOVE': 'fixed',
	'PS-EX': 'ps',
	'NOD': 'A-B',
	'NAME': 'target',
	'SPT': 'A0V',
	'BMAG': -99,
	'VMAG': -99.,
	'PREFIX': 'spc',
	'FILES': '1-2',
	'FLAT_FILE': 'flat.fits',
	'WAVECAL_FILE': 'wavecal.fits',
	'OPTIONS': 'None',
	}

# these are required parameters for target sequences
TARGET_PARAMETERS_REQUIRED = {
	'KEY': 'SCI_SET',
	'MODE': 'SXD',
	'SLIT': '0.8x15',
	'FIX-MOVE': 'fixed',
	'PS-EX': 'ps',
	'NOD': 'A-B',
	'NAME': 'target',
	'PREFIX': 'spc',
	'FILES': '1-2',
	'FLAT_FILE': 'flat.fits',
	'WAVECAL_FILE': 'wavecal.fits',
	'STD_NAME': 'standard',
	'STD_SPT': 'standard',
	'STD_FILES': '3-4',
	'OPTIONS': 'None',
	}

# OLD DRIVER FORMAT
# these are required parameters for target-calibration sequences
# kept for backwards capability
OLD_KEY = 'OBS_SET'
OBSERVATION_PARAMETERS_REQUIRED = {
	'KEY': 'OBS_SET',
	'MODE': 'SXD',
	'TYPE': 'fixed-ps',
	'REDUCTION_MODE': 'A-B',
	'NAME': 'target',
	'PREFIX': 'spc',
	'FILES': '1-2',
	'FLAT_FILE': 'flat.fits',
	'WAVECAL_FILE': 'wavecal.fits',
	'STD_REDUCTION_MODE': 'A-B',
	'STD_NAME': 'standard',
	'STD_SPT': '',
	'STD_B': -99,
	'STD_V': -99.,
	'STD_PREFIX': 'spc',
	'STD_FILES': '1-2',
	'STD_FLAT_FILE': 'flat.fits',
	'STD_WAVECAL_FILE': 'wavecal.fits',
	'OPTIONS': 'None',
	}

# these are optional parameters applied to individual targets
NO_SOURCE = 'No source found' # start of the error given by define_aperture_parameters() if there is no trace
SIGNAL_LIMIT = 0.25 # spectra with less than this fraction of the typical signal of the set are flagged
LAMP_DARK_LIMIT = 0.05 # lamp frames with less than this fraction of the typical signal have no light
TELLURIC_TYPES = ['A0 V','reflectance','basic']
EXTRACTION_PARAMETERS_OPTIONAL = {
#	'USE_STORED_SOLUTION': False,
	'INDIVIDUAL': {'alt':['IND','EACH','SINGLE'], 'default':True},
	'COMBINE_SETS': {'alt':['COMBINESETS','COMBSETS'], 'default':True},
	'IMCOMBINE': {'alt':['COMBINEIMAGE','COMBIMAGE','COMBIM','IMAGECOMBINE','IMCOMB'], 'default':False},
	'ORDERS': {'alt':['ORDER','ORD'], 'default':None},
	'SCALE_ORDER': {'alt':['SCLORDER','SCALE','SORDER','SCLORD'], 'default':None},
	'SCALE_WAVELENGTH_RANGE': {'alt':[], 'default':None},
	'NAPS': {'alt':['NSRC','NSOURCES','NPEAKS'], 'default':2},
	'APERTURE_METHOD': {'alt':[], 'default':'psAminB'},
	'APERTURE_POSITIONS': {'alt':[], 'default':[3.7,11.2]},
	'APERTURE': {'alt':['APER','AP'], 'default':1.5},
	'PSF_RADIUS': {'alt':['PSF','PSF_WIDTH','WIDTH'], 'default':1.5},
	'BACKGROUND_RADIUS': {'alt':['BACKGROUND','BACK'], 'default':2.5},
	'BACKGROUND_WIDTH': {'alt':[], 'default':4.},
	'BACKGROUND_REGIONS': {'alt':[], 'default':None},
	'SCALE_RANGE': {'alt':[], 'default':[1.0,1.5]},
	'SKY': {'alt':['SKY_FILE'], 'default':None},
	'TELLURIC': {'alt':['CORRECTION','CORRECTION_TYPE'], 'default':None},
}



# these are default parameters for QA page creation
QA_PARAMETERS = {
	'FOLDER': 'qa',
	'FILENAME': 'index.html',
	'TEMPLATE_FILE': os.path.join(DIR,'qa_template.html'),
	'SOURCE_TEMPLATE_FILE': os.path.join(DIR,'qa_source_template.html'),
	'SINGLE_PLOT_TEMPLATE_FILE': os.path.join(DIR,'qa_singleplot_template.html'),
	'CSS_FILE' : os.path.join(DIR,'qa.css'),
	'PLOT_TYPE': '.png',
	'NIMAGES': 3,
	'IMAGE_WIDTH': 300,
	'MKWC_ARCHIVE_URL': 'http://mkwc.ifa.hawaii.edu/forecast/mko/archive/index.cgi',
	'HTML_TABLE_HEAD': '<table width=100%>\n <tr>\n',
	'HTML_TABLE_TAIL': ' </tr>\n</table>\n',
}


# SIMBAD COLS - first value is the votable name, second value is the returned name
SIMBAD_COLS = {
#	'SIMBAD_SEP': ['angDist','SEP'], # not returned by SIMBAD; added in later
	'LIT_NAME': ['main_id','MAIN_ID'],
	'LIT_SPT': ['sp_type','SP_TYPE'],
#	'SIMBAD_CLASS': ['otype','OTYPE'],
	'LIT_BMAG': ['B','FLUX_B'],
	'LIT_VMAG': ['V','FLUX_V'],
#	'LIT_GMAG': ['G','FLUX_G'],
	'LIT_JMAG': ['J','FLUX_J'],
	'LIT_HMAG': ['H','FLUX_H'],
	'LIT_KMAG': ['K','FLUX_K'],
	# 'NAME': ['main_id','MAIN_ID'],
	# 'TYPE': ['sptype','SP_TYPE'],
	# 'CLASS': ['otype','OTYPE'],
	# 'BMAG': ['fluxdata(B)','FLUX_B'],
	# 'VMAG': ['fluxdata(V)','FLUX_V'],
	# 'GMAG': ['fluxdata(G)','FLUX_G'],
	# 'JMAG': ['fluxdata(J)','FLUX_J'],
	# 'HMAG': ['fluxdata(H)','FLUX_H'],
	# 'KMAG': ['fluxdata(K)','FLUX_K'],
}

# All-sky Compiled Catalog v3 from Karchenko 2001
STANDARD_ACC_FILE = os.path.join(DIR,'../data','acc.csv')
ACC_COLS = {
	'LIT_SEP': 'SEPARATION',
	'LIT_NAME': 'NAME',
	'LIT_SPT': 'SPT',
	'LIT_BMAG': 'BMAG',
	'LIT_VMAG': 'VMAG',
	'LIT_JMAG': 'JMAG',
	'LIT_HMAG': 'HMAG',
	'LIT_KMAG': 'KMAG',
}
# what to exclude when searching for standard information
SIMBAD_EXCLUDE = ['Planet','Galaxy','QSO','Cluster*','Association','Stream','MouvGroup','GlobCluster','OpenCluster','BrightestCG','RadioG','LowSurfBrghtG','BlueCompactG','StarburstG','StarburstG','EmissionG','AGN','Seyfert','Seyfert1','Seyfert2','LINER','InteractingG','PairG','GroupG','Compact_Gr_G','ClG','protoClG','SuperClG','Void','Transient','HI','Maser','gammaBurst','PartofG','Unknown','Region','**']
SIMBAD_RADIUS = 30*u.arcsecond

# legacy download constants
LEGACY_FOLDER = 'irtfdata.ifa.hawaii.edu'
IRSA_FOLDER = 'IRTF'
IRSA_PREFIX = 'sbd.'
REDUCTION_FOLDERS = ['data','cals','proc','qa']
QA_IMAGE_FOLDER = 'images'
QA_SPECTRA_FOLDER = 'spectra'
DEFAULT_TARGET_NAMES = ['','Object_Observed']
OBSERVER_SCHEDULE_FILE = os.path.join(DIR,'observer_schedule.csv')
#TYCHO_FILE = os.path.join(DIR,'tycho.csv')

###################################
######### HELPER FUNCTIONS ########
###################################

def formatDate(date,output='YYYYMMDD'):
	'''
	Simple date conversion scheme
	Output is format YYYYMMDD
	'''
	dt = str(date)
	m,d,y = 0,0,0
	if '/' in dt:
		m,d,y = dt.split('/') 
		y,m,d = int(y),int(m),int(d)
	elif '-' in dt:
		y,m,d = dt.split('-')
		y,m,d = int(y),int(m),int(d)
	else:
		if len(dt)==6: y,m,d = int(dt[:2]),int(dt[2:4]),int(dt[-2:])
		elif len(dt)==8: y,m,d = int(dt[:4]),int(dt[4:6]),int(dt[-2:])
		else: pass
# didn't work		
	if d==0: 
		logger.warning('Could not convert date {}'.format(date))
		return date
	if output=='YYYYMMDD': 
		if y<2000: y=y+2000
		return '{}{}{}'.format(str(y).zfill(4),str(m).zfill(2),str(d).zfill(2))
	elif output=='YYMMDD': 
		if y>2000: y=y-2000
		return '{}{}{}'.format(str(y).zfill(2),str(m).zfill(2),str(d).zfill(2))
	elif output=='MM/DD/YY': 
		if y>2000: y=y-2000
		return '{}/{}/{}'.format(str(m).zfill(2),str(d).zfill(2),str(y).zfill(2))
	elif output=='MM/DD/YYYY': 
		if y<2000: y=y+2000
		return '{}/{}/{}'.format(str(m).zfill(2),str(d).zfill(2),str(y).zfill(4))
	else: 
		logger.warning('Do not recognize output format {}; try "YYMMDD","YYYYMMDD","MM/DD/YY", or "MM/DD/YYYY"'.format(output))
		return date


def quickMatch(coord,cat,quicksep=1*u.deg,minsep=30.*u.arcsecond,raCol='RA',deCol='DEC',maxnum=10000,closest=True,brightest='',verbose=False):
	'''
	Purpose
	-------
	Conducts a quick match between a SkyCoord object and a pandas dataframe that contains RA & DEC keywords
	Used for matching source targets to list of standards, but potentially useable for other matching strategies

	Parameters
	----------
	coord : astropy.coordinate.Skycoord
		Skycoord object for source to be matched

	cat : pandas.DataFrame
		pandas DataFrame containing list of objects to match
		must contain `raCol` and `deCol` keywords that match to RA and Declination coordinates in units of degrees

	quicksep : unitted float, default=1*u.deg
		Coarse separation scale to narrow down search of catalog; set to a negative value or zero to remove this constraint

	minsep : unitted float, default=30.*u.arcsecond
		Minimum permitted separation to return a value; set to a negative value or zero to remove this constraint

	raCol : str, default='RA'
		Column name in cat that contains the RA values in units of degrees

	deCol : str, default='DEC'
		Column name in cat that contains the Declination values in units of degrees

	closest : bool, default=True
		Return the closet match, otherwise return all matches within the quicksep scale

	brightest : str, default=''
		Name of a magnitude column. If given, the brightest match within minsep comes first instead of the closest. 
		Catalogs can have a star twice, and the telescope is pointed at the bright one.

	maxnum : int, default=10000
		Maximum number of rows allowed after quick cut; if list exceeds this, return null output

	verbose : bool, default=False
		Set to True to return verbose output

	Outputs
	-------
	dict or list or None
		If successful and closest = True, returns single dictionary containing the closest match to coord in cat
		if successful and closest = False, returns array of dictionaries in order of separation
		if not successful, returns None

	Example
	-------
	TBD

	Dependencies
	------------
	astropy.coordinate.SkyCoord
	astropy.table.Table
	pandas
	'''	

# check inputs
	if not isinstance(coord,SkyCoord): 
		logger.warning(' Input coordinate must be a SkyCoord object, you passed {}'.format(type(coord)))
		return None
# convert astropy table
	if isinstance(cat,Table): 
		try: cat.to_pandas()
		except: logger.warning(' Could not convert input table into pandas dataframe')
# read in file
	if isinstance(cat,str): 
		try: cat = pd.read_csv(str)
		except: logger.warning(' Could not read in catalog file {}'.format(cat))
	if not isinstance(cat,pd.DataFrame):
		logger.warning(' Catalog must be a pandas dataframe, you passed {}'.format(type(cat)))
		return None
# check for columns
	if raCol not in list(cat.columns):
		logger.warning(' Catalog must contain RA values in column name {}; either rename column or pass `raCol` keyword'.format(type(raCol)))
		return None
	if deCol not in list(cat.columns):
		logger.warning(' Catalog must contain DEC values in column name {}; either rename column or pass `deCol` keyword'.format(type(deCol)))
		return None
# check and convert separation parameters
	if not isinstance(quicksep,u.quantity.Quantity):
		try: quicksep = quicksep*u.degree
		except: 
			logger.warning(' Could not convert `quicksep` keyword {} into degrees'.format(quicksep))
			return None
	quicksep = quicksep.to(u.degree)
	if not isinstance(minsep,u.quantity.Quantity):
		try: minsep = minsep*u.arcsecond
		except: 
			logger.warning(' Could not convert `minsep` keyword {} into degrees'.format(minsep))
			return None
	minsep = minsep.to(u.arcsecond)

# conduct coarse cut
	if verbose==True: logger.info(' Input catalog has {} entries'.format(len(cat)))
	if quicksep.value > 0:
		dps = cat[np.absolute(cat[raCol]-coord.ra.deg)<=quicksep.value]
		dps = dps[np.absolute(dps[deCol]-coord.dec.deg)<=quicksep.value]
	else: dps = copy.deepcopy(cat)
	if verbose==True: logger.info(' {} entries in catalog within {}'.format(len(dps),quicksep))
	if len(dps)==0:
		if verbose==True: logger.warning(' No entries remain; you may want to increase `quicksep` value'.format(quicksep))
		return None
	if len(dps)>int(maxnum):
		if verbose==True: logger.warning(' Exceeded maximum number of rows = {:.0f}; you may want to reduce `quicksep` value'.format(maxnum))
		return None

# compute separations
	dps['SEPARATION'] = [coord.separation(SkyCoord(dps[raCol].iloc[i],dps[deCol].iloc[i],unit="deg")).to(minsep.unit).value for i in range(len(dps))]
	if minsep.value>0: 
		dps = dps[dps['SEPARATION']<=minsep.value]
		if verbose==True: logger.info(' {} entries in catalog within {}'.format(len(dps),minsep))
	if len(dps)==0:
		if verbose==True: logger.warning(' No entries remain; you may want to increase `minsep` value')
		return None
	dps.sort_values('SEPARATION',inplace=True)
	if brightest!='':
		mag = pd.to_numeric(dps[brightest],errors='coerce')
		if mag.notna().any(): dps = pd.concat([dps.loc[[mag.idxmin()]],dps.drop(mag.idxmin())])
	dps.reset_index(inplace=True,drop=True)

# return dict or list of dicts
	if closest==True: 
		if verbose==True: logger.info(' Returning closest entry at separation of {:.1f} arcseconds'.format(dps['SEPARATION'].iloc[0]))
		return dict(dps.iloc[0])
	else:
		output = []
		for i in range(len(dps)): output.append(dict(dps.iloc[i]))
		if verbose==True: logger.info(' Returning {} closest entries'.format(len(dps)))
		return output



#########################################
######### ORGANIZE ARCHIVE DATA #########
#########################################

def organize(folder,outfolder='',makecopy=False,overwrite=False,verbose=ERROR_CHECKING):
	'''
	Purpose
	-------
	Organizes set of fits data files into distinct reduction datasets
	Specifically moves files from infolder into a data folder within a top level folder set by date
	If data are from IRTF Legacy archive or IRSA Archive, will automatically go to these settings
	Also creates proc, cals, and qa folders

	Parameters
	----------
	folder : str
		full path to the folder containing the data

	outfolder : str, default=''
		string indicating top-level organization folder under which data, cals, proc, and qa folders will be created
		if empty string, current directory is assumed 

	makecopy : bool, default=True
		If True, then copies data files; otherwise moves them

	overwrite : bool, default=False
		If True, overwrites files that are already in target directory, otherwise skips

	verbose : bool, default=ERROR_CHECKING
		Set to True to return verbose output

	Outputs
	-------
	None

	Example
	-------
	>>> from pyspextool.batch import batch
	>>> dpath = '/Users/me/spex/reductions/data/'
	>>> batch.organize(dpath)

	From command line:

	> python batch.cl --organize

	Dependencies
	------------
	astropy.io.fits
	glob
	os.path
	shutil
	batch.organizeLegacy()
	batch.organizeIRSA()
	'''	

# First look to see if LEGACY_FOLDER or IRSA_FOLDER is in the infolder path
	if LEGACY_FOLDER in folder: 
		if verbose==True: logger.info('Detected IRTF Legacy archive path {} in input path; using organizeLegacy'.format(LEGACY_FOLDER))
		organizeLegacy(folder,outfolder=outfolder,verbose=verbose,makecopy=makecopy,overwrite=overwrite)
	if IRSA_FOLDER in folder: 
		if verbose==True: logger.info('Detected IRTF IRSA archive path {} in input path; using organizeLegacy'.format(IRSA_FOLDER))
		organizeIRSA(folder,outfolder=outfolder,verbose=verbose,makecopy=makecopy,overwrite=overwrite)

# Generate a list of all fits files in folder
	fits_paths = glob.glob(os.path.join(folder, '*.fits'))
	fits_paths.sort()
	fits_files = [os.path.basename(f) for f in fits_paths]

# define folders based on file date (requires file read - can take a while)
	fits_outfolders = []
	for f in fits_paths:
		ofld = ''
		hdu = fits.open(f,ignore_missing_end=True)
		hd = hdu[0].header
		hdu.close()
		for k in HEADER_DATA['UT_DATE']:
			if k in list(hd.keys()): ofld+=hd[k].replace('/','').replace('-','')
		for k in HEADER_DATA['PROGRAM']:
			if k in list(hd.keys()): ofld+='-'+hd[k].replace('/','').replace('-','').replace(' ','')
		fits_outfolders.append(ofld)
	all_outfolders = list(set(fits_outfolders))

# make the necessary output folders
	for f in all_outfolders:
		output_folder = os.path.join(outfolder,f)
		if os.path.exists(output_folder)== False: 
			os.makedirs(output_folder)
			if verbose==True: logger.info('Creating folder {}'.format(output_folder))

# create other folders
		for rf in REDUCTION_FOLDERS:
			rfolder = os.path.join(output_folder,rf)
			if os.path.exists(rfolder) == False:
				os.makedirs(rfolder)
				if verbose==True: logger.info('Creating folder {}'.format(rfolder))
		data_folder = os.path.join(output_folder,REDUCTION_FOLDERS[0])

# run through fits files and copy relevant files over
		for i,fl in enumerate(fits_paths):
			if fits_outfolders[i]==f:
				if os.path.exists(os.path.join(data_folder,os.path.basename(fl)))==False or overwrite==True: 
					if makecopy==False: shutil.move(fl,data_folder)
					else: shutil.copy2(fl,data_folder)
				else: logger.warning('WARNING: fits file {} already exists in {}; move this file or set overwrite to True'.format(os.path.basename(fl),data_folder))

		if verbose==True: logger.info('\nOrganization complete; data and reduction folders can be found in {}\n\n'.format(output_folder))
	return



def organizeLegacy(folder,expand=LEGACY_FOLDER,outfolder='',verbose=ERROR_CHECKING,makecopy=False,overwrite=False):
	'''
	Purpose
	-------
	Organizes files downloaded from the IRTF Legacy database into distinct datasets
	Specifically moves files into a data folder within a top level folder set by date and program number
	Also creates proc, cals, and qa folders

	Parameters
	----------
	folder : str
		full path to the folder containing the downloaded LEGACY_FOLDER, into which other folders will be organized

	outfolder : str, default='dataset'
		string indicating top-level organization folder under which data, cals, proc, and qa folders will be created 

	makecopy : bool, default=True
		If True, then copies data files; otherwise moves them

	overwrite : bool, default=False
		If True, overwrites files that are already in target directory, otherwise skips

	verbose : bool, default=ERROR_CHECKING
		Set to True to return verbose output

	Outputs
	-------
	None

	Example
	-------
	>>> from pyspextool.batch import batch
	>>> dpath = '/Users/me/spex/reductions/'
	>>> batch.organizeLegacy(dpath)

	From command line:

	> python batch.cl --organize-legacy

	Dependencies
	------------
	astropy.io.fits
	glob
	os.path
	shutil
	'''	

# Look for 'irtfdata.ifa.hawaii.edu' folder in the current directory
	base_folder = os.path.join(folder, expand)
	if not os.path.exists(base_folder):
		logger.warning(" Error: {} folder not found in the directory {}, no action".format(expand,base_folder))
		return

# Generate a list of all unique folders containing fits files
	fits_folders = glob.glob(os.path.join(base_folder, '**', '*.fits'), recursive=True)
	fits_folders = [os.path.dirname(fits_file) for fits_file in fits_folders]
	fits_folders = list(set(fits_folders))
	fits_folders.sort()
#	for f in fits_folders: print(f)

# go through each of the folders, determine the UT date and program number if available, to generate a sorted list
	for i,f in enumerate(fits_folders):
		loop,cntr,skip,prefix = True,1,False,''
		if verbose==True: logger.info(' Organizing data folder {}'.format(f))
# check for files in original data folder
		ofiles = glob.glob(os.path.join(f,'*.fits'))
		if len(ofiles)==0: skip=True
		else: ofile = np.random.choice(ofiles)
# generate top level folder name from UT date of random fits file if outfolder not provided
		if outfolder=='':
			hdu = fits.open(ofile,ignore_missing_end=True)
			hd = hdu[0].header
			hdu.close()
			for k in HEADER_DATA['UT_DATE']:
				if k in list(hd.keys()): prefix = hd[k].replace('/','').replace('-','')
		else: prefix = copy.deepcopy(outfolder)
		prefix = os.path.join(folder,prefix)
# iteratively add suffix, checking for repeat folders
		while loop==True and skip==False:
			output_folder = os.path.abspath(prefix+'-{:.0f}'.format(cntr))
			data_folder = os.path.join(output_folder,'data')
			loop=False
# folder present - check if random file from initial folder is in moved-to folder
			if os.path.exists(data_folder) == True:
				nfiles = glob.glob(os.path.join(data_folder,'*.fits'))
# if file there and overwrite = False skip it
				if os.path.basename(ofile) in [os.path.basename(n) for n in nfiles]:
					if overwrite==False: 
						if verbose==True: logger.info(' Found file {} in existing data folder {}; set overwrite to True to overwrite'.format(os.path.basename(ofile),data_folder))
						skip=True
# if file not there iterate on a new folder
				else: 
					cntr+=1
					loop=True

# move data
		if skip==False:
# make output folder
			if os.path.exists(output_folder) == False:
				os.makedirs(output_folder)
				if verbose==True: logger.info(' Creating folder {}'.format(output_folder))
# if path exists, just move/copy and rename fits folder
			if os.path.exists(data_folder) == False: 
				if makecopy==False: shutil.move(f, data_folder)
				else: shutil.copytree(f,data_folder)
# otherwise move files, being careful of overwriting 			
			else: 
				for df in glob.glob(os.path.join(f,'*.fits')): 
					if makecopy==False: shutil.move(df,data_folder)
					else: shutil.copy2(df,data_folder)
			if verbose==True: logger.info(' Moved/copied legacy data folder {} to {}'.format(f,data_folder))

# create other folders
			for rf in REDUCTION_FOLDERS[1:]:
				rfolder = os.path.join(output_folder,rf)
				if os.path.exists(rfolder) == False:
					os.makedirs(rfolder)
					if verbose==True: logger.info(' Creating folder {}'.format(rfolder))

			if verbose==True: logger.info(' Organization complete; data and reduction folders can be found in {}\n\n'.format(output_folder))
		else:
			if verbose==True: logger.info(' Skipping folder {}\n\n'.format(f))
	return



def organizeIRSA(folder,expand=IRSA_FOLDER,outfolder='',verbose=ERROR_CHECKING,makecopy=True,overwrite=False):
	'''
	Purpose
	-------
	Organizes files downloaded from the IRTF IRSA archive database into distinct datasets based on date and program
	Specifically moves files into a data folder within a top level folder set by date and program number
	Also creates proc, cals, and qa folders

	Parameters
	----------
	folder : str
		full path to the folder containing the downloaded IRSA_FOLDER, into which other folders will be organized

	outfolder : str, default=''
		string indicating top-level organization folder under which data, cals, proc, and qa folders will be created 
		if empty string, assumes current directory

	makecopy : bool, default=True
		If True, then copies data files; otherwise moves them

	overwrite : bool, default=False
		If True, overwrites files that are already in target directory, otherwise skips

	verbose : bool, default=ERROR_CHECKING
		Set to True to return verbose output

	Outputs
	-------
	None

	Example
	-------
	>>> from pyspextool.batch import batch
	>>> dpath = '/Users/me/spex/reductions/'
	>>> batch.organizeIRSA(dpath)

	From command line:
	> python batch.cl --organize-irsa


	Dependencies
	------------
	glob
	os.path
	shutil
	'''	

# Look for 'irtfdata.ifa.hawaii.edu' folder in the current directory
	base_folder = os.path.join(folder, expand)
	if not os.path.exists(base_folder):
		logger.warning("Error: {} folder not found in the directory {}, no action".format(expand,base_folder))
		return

# Generate a list of all unique folders containing fits files
	# fits_folders = glob.glob(os.path.join(base_folder, '**', '*.fits'), recursive=True)
	# fits_folders = [os.path.dirname(fits_file) for fits_file in fits_folders]
	# fits_folders = list(set(fits_folders))
	# fits_folders.sort()

# Generate a list of all fits files
	fits_paths = glob.glob(os.path.join(base_folder, '**', '*.fits'), recursive=True)
	fits_paths.sort()
	fits_files = [os.path.basename(f) for f in fits_paths]
# first check
	if fits_files[0][:len(IRSA_PREFIX)]!=IRSA_PREFIX:
		raise pySpextoolError("ERROR: IRSA archive file prefix {} not found with first file".format(IRSA_PREFIX))


# define folders based on program number and date based on typical fits file name
	padstr = ''
	fits_programs = [x.split('.')[1] for x in fits_files]
	fits_dates = [x.split('.')[2] for x in fits_files]
	if len(fits_dates[0])==6: padstr='20'
	fits_folders = [padstr+x.split('.')[2]+'-'+x.split('.')[1] for x in fits_files]
	fits_folders = list(set(list(fits_folders)))
	fits_folders.sort()


# # make the necessary output folders
	for f in fits_folders:
		output_folder = os.path.join(folder,f)
		if os.path.exists(output_folder)== False: 
			os.makedirs(output_folder)
			if verbose==True: logger.info('Creating folder {}'.format(output_folder))

# create other folders
		for rf in REDUCTION_FOLDERS:
			rfolder = os.path.join(output_folder,rf)
			if os.path.exists(rfolder) == False:
				os.makedirs(rfolder)
				if verbose==True: logger.info('Creating folder {}'.format(rfolder))
		data_folder = os.path.join(output_folder,REDUCTION_FOLDERS[0])

# run through fits files and copy relevant file over
		mtchstr = f.split('-')[1]+'.'+f.split('-')[0][len(padstr):]
		mtch = [s for s in fits_paths if mtchstr in s]
		if verbose==True: logger.info('Copying {} files in {}'.format(len(mtch),data_folder))
		for i,fl in enumerate(mtch): 
			if os.path.exists(os.path.join(data_folder,os.path.basename(fl)))==False or overwrite==True: 
				if makecopy==False: shutil.move(fl,data_folder)
				else: shutil.copy2(fl,data_folder)
			else: logger.warning('Fits file {} already exists in {}; move this file or set overwrite to True'.format(os.path.basename(fl),data_folder))

		if verbose==True: logger.info(' Organization complete; data and reduction folders can be found in {}\n\n'.format(output_folder))
	return




##################################
######### RAW DATA CHECKS ########
##################################


def findDeadColumns(image,threshold=DEAD_COLUMN_THRESHOLD):
	'''
	Purpose
	-------
	Finds dead readout channels in a raw image from the original SpeX detector. Each 512x512 quadrant is
	read through 8 channels, so a dead channel leaves every 8th column of one quadrant close to zero.
	The brightest pixels in each channel are compared to the average of the columns on either side.

	Parameters
	----------
	image : numpy array
		raw image in its original orientation, divided by the number of reads

	threshold : float, default=DEAD_COLUMN_THRESHOLD
		channels with a median ratio to their neighbors below this value are dead

	Outputs
	-------
	list of dead columns, each given as (first row of quadrant, column)
	'''
	dead = []
	if image.shape!=(1024,1024): return dead
	for r in [0,512]:
		for c in [0,512]:
			quad = image[r:r+512,c:c+512]
			left,right = np.roll(quad,1,axis=1),np.roll(quad,-1,axis=1)
			left[:,0],right[:,-1] = right[:,0],left[:,-1]
			faint = np.minimum(left,right)
			for k in range(8):
				f = faint[:,k::8]
				bright = f>=max(np.percentile(f,95),DEAD_COLUMN_MIN_COUNTS)
				if np.sum(bright)<200: continue
				ratio = np.median(quad[:,k::8][bright]/(0.5*(left+right)[:,k::8][bright]))
				if ratio<threshold: dead.extend([(r,c+i) for i in range(k,512,8)])
	return dead


def standardClass(spt):
	'''
	Purpose
	-------
	Gives the type of standard that a star can be used as, from its spectral type. The luminosity class is not used, 
	so dwarfs, giants and supergiants are all accepted.

	Parameters
	----------
	spt : str
		spectral type, e.g. 'A0V', 'G5III' or 'F5/6V'

	Outputs
	-------
	'A' for B and A stars, 'G' for F and G stars within SOLAR_STANDARD_RANGE, 
	or '-' if the star is not a standard or has no F or G subtype
	'''
	match = re.match(r'(?:sd|esd|d|g|c|k)?([OBAFGKM])(\d+(?:\.\d+)?)?',str(spt).strip())
	if match==None: return '-'
	if match.group(1) in ['A','B']: return 'A'
	if match.group(1) not in ['F','G'] or match.group(2)==None: return '-'
	number = lambda letter,subtype: 'FG'.index(letter)*10+float(subtype)
	low,high = [number(x[0],x[1:]) for x in SOLAR_STANDARD_RANGE]
	return 'G' if low<=number(*match.groups())<=high else '-'


def dropPartialReadouts(dp,files):
	'''
	Purpose
	-------
	Takes frames with a partial readout out of the reduction by setting their type to "ignore" in the log. For a target 
	or standard the other frame of the A-B pair is dropped too, so that the remaining pairs stay together. Calibration
	frames keep their type, so that the calibration set is not split; batchReduce() leaves them out.

	Parameters
	----------
	dp : pandas DataFrame
		log entries, in the order in which they were taken; this is changed in place

	files : list
		names of the raw files with a partial readout

	Outputs
	-------
	list of all of the files that are dropped, including the other frames of the pairs
	'''
	dropped = []
	for file in files:
		if len(dp[dp['FILE']==file])==0: continue
		row = dp[dp['FILE']==file].iloc[0]
		if row['TYPE']=='ignore' and file not in dropped: continue
		if row['TYPE'] in ['target','standard']:
			same = list(dp.loc[(dp['NAME']==row['NAME']) & (dp['MODE']==row['MODE']) & ((dp['TYPE']==row['TYPE']) | dp['FILE'].isin(dropped)),'FILE'])
			ind = same.index(file)
			dropped.extend(same[ind-ind%2:ind-ind%2+2])
		else: dropped.append(file)
		logger.warning(' Raw file {} ({}) has a partial readout and is dropped from the reduction{}'.format(file,row['NAME'],', with its A-B pair' if row['TYPE'] in ['target','standard'] else ''))
	dropped = sorted(set(dropped))
	dp.loc[dp['FILE'].isin(dropped) & (dp['TYPE']!='calibration'),'TYPE'] = 'ignore'
	return dropped


def matchArcPairs(files):
	'''
	Purpose
	-------
	Pairs each arc frame taken with the argon lamp on with the closest frame taken with it off. The state of the lamp 
	is read from the header (ARC_LAMP_KEYWORD), not from the file name. Both frames must be in the same unbroken run of 
	arc file numbers and have the same settings.

	Parameters
	----------
	files : list
		paths to raw files; those that are not arc frames are skipped

	Outputs
	-------
	list of (lamp-on file, lamp-off file)
	'''
	info = {}
	for file in files:
		match = re.match(r'arc.*?(\d+)\.[ab]\.fits$',os.path.basename(file))
		if match==None: continue
		with fits.open(file,ignore_missing_end=True) as hdu:
			hdu[0].verify('silentfix')
			header = hdu[0].header
		header = {k: str(header.get(k,'')).strip() for k in [ARC_LAMP_KEYWORD,*ARC_PAIR_SETTINGS]}
		info[int(match.group(1))] = {'file': file, 'lamp': header.pop(ARC_LAMP_KEYWORD).upper(), 'settings': header}
		if os.path.basename(file).startswith('arc_on') and info[int(match.group(1))]['lamp']=='OFF':
			logger.warning(' {} has {} = Off in its header, so it is not used as a lamp-on frame; check if it shows arc lines'.format(os.path.basename(file),ARC_LAMP_KEYWORD))
	pairs = []
	for num in sorted(info):
		if info[num]['lamp']!='ON': continue
		run = [num]
		while run[0]-1 in info: run.insert(0,run[0]-1)
		while run[-1]+1 in info: run.append(run[-1]+1)
# prefer the frame that follows if two are equally close
		off = [n for n in run if info[n]['lamp']=='OFF' and info[n]['settings']==info[num]['settings']]
		if len(off)>0: pairs.append((info[num]['file'],info[min(off,key=lambda n: (abs(n-num),-n))]['file']))
		elif True in [info[n]['lamp']=='OFF' and info[n]['settings']['GRAT']==info[num]['settings']['GRAT'] for n in run]:
			logger.warning(' No lamp-off frame with the same settings found for {}; not subtracted'.format(os.path.basename(info[num]['file'])))
	return pairs


def repairData(folder,outfolder=''):
	'''
	Purpose
	-------
	Checks all raw files in a folder for dead columns. If there are any, creates a second data folder that has
	repaired copies of the affected files and links to all of the other files. Dead columns are replaced by the
	average of the columns on either side. The original files are not changed.

	Parameters
	----------
	folder : str
		path to the folder containing the raw data

	outfolder : str, default=''
		path to the folder for the repaired data; if empty string, adds "_repaired" to the data folder name

	Outputs
	-------
	folder to use for the reduction (the original folder if nothing was repaired), and the numbers of the repaired
	files as a string, e.g. '139-154' (empty if nothing was repaired)

	Arc lamp frames that have a matching frame with the lamp off (see matchArcPairs) are also subtracted here, to remove
	the thermal background in LXD. The result is saved in the second data folder under the name of the lamp-on frame 
	(arc_on0037 becomes arc0037), and the third output gives the numbers of these frames.

	Frames with more than DEAD_COLUMN_MAX dead columns have a partial readout. They are not repaired; the fourth output is
	the list of their names, for dropPartialReadouts().
	'''
	if outfolder=='': outfolder = folder.rstrip('/'+os.sep)+DEAD_COLUMN_FOLDER_SUFFIX
	files = sorted(glob.glob(os.path.join(folder,'*.fits')))
	repaired,partial = [],[]
	for file in files:
		if '.movie.' in os.path.basename(file): continue
		with fits.open(file,ignore_missing_end=True) as hdu:
			hdu[0].verify('silentfix')
			if hdu[0].header.get('NAXIS1')!=1024: continue
			raw = hdu[0].data
			dead = findDeadColumns(raw/float(hdu[0].header.get('DIVISOR',1)))
			if len(dead)==0: continue
			if len(dead)>DEAD_COLUMN_MAX:
				partial.append(os.path.basename(file))
				continue
			image = raw.astype(float)
			fixed = copy.deepcopy(image)
			for r,c in dead:
				sides = [i for i in [c-1,c+1] if i>=0 and i<image.shape[1]]
				fixed[r:r+512,c] = np.mean(image[r:r+512,sides],axis=1)
			if np.issubdtype(raw.dtype,np.integer): fixed = np.round(fixed)
			hdu[0].data = fixed.astype(raw.dtype)
			hdu[0].header['DEADFIX'] = (len(dead),'Dead columns replaced by average of neighbors')
			hdu[0].header['HISTORY'] = 'pyspextool batch: repaired copy of {}'.format(os.path.basename(file))
			hdu[0].header['HISTORY'] = 'Dead columns {}-{}, rows {}-{}'.format(dead[0][1],dead[-1][1],dead[0][0],dead[-1][0]+511)
			os.makedirs(outfolder,exist_ok=True)
			outfile = os.path.join(outfolder,os.path.basename(file))
			if os.path.lexists(outfile): os.remove(outfile) # never write through a link to the original
			hdu.writeto(outfile,output_verify='silentfix')
			repaired.append(os.path.basename(file))

# subtract arc on/off pairs, using the repaired copies if there are any
	arcs = []
	for file,off in matchArcPairs(files):
		pair = [os.path.join(outfolder,os.path.basename(f)) if os.path.basename(f) in repaired else f for f in [file,off]]
		with fits.open(pair[0],ignore_missing_end=True) as hdu, fits.open(pair[1],ignore_missing_end=True) as hduoff:
			for h in [hdu,hduoff]: h[0].verify('silentfix')
			if hdu[0].data.shape!=hduoff[0].data.shape:
				logger.warning(' {} and {} have different sizes; not subtracted'.format(os.path.basename(file),os.path.basename(off)))
				continue
			hdu[0].data = hdu[0].data-hduoff[0].data
			hdu[0].header['ARCDIFF'] = (True,'Arc lamp on minus arc lamp off')
			hdu[0].header['HISTORY'] = 'pyspextool batch: {} minus {}'.format(os.path.basename(file),os.path.basename(off))
			os.makedirs(outfolder,exist_ok=True)
			outfile = os.path.join(outfolder,re.sub(r'^arc_on(?=\d)','arc',os.path.basename(file)))
			if os.path.lexists(outfile): os.remove(outfile) # never write through a link to the original
			hdu.writeto(outfile,output_verify='silentfix')
			arcs.append(int(re.search(r'(\d+)\.[ab]\.fits$',file).group(1)))
	arcs = numberList(sorted(arcs)) if len(arcs)>0 else ''
	if arcs!='': logger.info(' Subtracted arc on/off pairs {} are in {}'.format(arcs,outfolder))
	if len(repaired)==0 and arcs=='': return folder,'','',partial

# link to the other files, or copy if links are not possible
	for file in files:
		outfile = os.path.join(outfolder,os.path.basename(file))
		if os.path.basename(file) in repaired or os.path.lexists(outfile): continue
		try: os.symlink(os.path.relpath(file,outfolder),outfile)
		except OSError: shutil.copy2(file,outfile)
	if len(repaired)==0: return outfolder,'',arcs,partial
	numbers = numberList(sorted(set([int(re.search(r'(\d{1,4})(\.[ab])?\.fits$',f).group(1)) for f in repaired])))
	logger.warning(' Dead detector columns in raw files {}; repaired copies are in {}'.format(numbers,outfolder))
	return outfolder,numbers,arcs,partial


def ignoreDarkLamps(dp,signal):
	'''
	Purpose
	-------
	Finds flat and arc lamp frames without light, and sets their type to "ignore" in the log. A frame is dark if its 
	signal is less than LAMP_DARK_LIMIT times the median for the same lamp, mode and slit on that night.

	Parameters
	----------
	dp : pandas DataFrame
		log entries; this is changed in place

	signal : dict
		signal in each lamp frame, as given by lampSignal(); the keys are the file names

	Outputs
	-------
	list of the files that were ignored
	'''
	cals = dp[(dp['TYPE']=='calibration') & dp['FILE'].isin(list(signal.keys()))]
	ignored = []
	for _,dps in cals.groupby(['NAME','MODE','SLIT']):
		values = np.array([signal[f] for f in dps['FILE']])
		dark = values<LAMP_DARK_LIMIT*np.nanmedian(values)
		ignored+=list(dps['FILE'][dark])
	if len(ignored)>0:
		dp.loc[dp['FILE'].isin(ignored),'TYPE'] = 'ignore'
		logger.warning(' Lamp frames without light set to ignore: {}'.format(', '.join(sorted(ignored))))
	return ignored


def lampSignal(image,itime=1.):
	'''
	Purpose
	-------
	Measures the light in a flat or arc lamp frame: the range between the faint and bright pixels, per second. The 
	brightest 0.5% are not used because they include hot pixels.

	Parameters
	----------
	image : ndarray
		raw image

	itime : float, default=1.
		integration time in seconds

	Outputs
	-------
	float
	'''
	low,high = np.nanpercentile(image,[25,99.5])
	return (high-low)/itime


def ignoreIncompleteCalibrations(dp):
	'''
	Purpose
	-------
	Finds calibration sets that have no arcs, or fewer than CALIBRATION_MIN_FLATS flats, and sets their type to "ignore" 
	in the log. A set is an unbroken run of calibration file numbers in one mode.

	Parameters
	----------
	dp : pandas DataFrame
		log entries; this is changed in place

	Outputs
	-------
	list of the sets that were ignored, e.g. ['353-354']
	'''
	cals = dp[(dp['TYPE']=='calibration') & dp['NAME'].isin([FLAT_NAME,ARC_NAME])]
	number = [re.search(r'(\d+)\.[ab]\.fits',str(x)) for x in cals['FILE']]
	cals = cals.loc[np.array([x!=None for x in number],dtype=bool)].assign(NUMBER=[int(x.group(1)) for x in number if x!=None])
	ignored = []
	for m in sorted(set(cals['MODE'])):
		dpm = cals[cals['MODE']==m].sort_values('NUMBER')
		for _,dps in dpm.groupby((dpm['NUMBER'].diff()>1).cumsum()):
			nflat,narc = np.sum(dps['NAME']==FLAT_NAME),np.sum(dps['NAME']==ARC_NAME)
			if nflat>=CALIBRATION_MIN_FLATS and narc>0: continue
			ignored.append('{:.0f}-{:.0f}'.format(dps['NUMBER'].min(),dps['NUMBER'].max()))
			dp.loc[dps.index,'TYPE'] = 'ignore'
			logger.warning(' Calibration set {} in mode {} is incomplete ({:.0f} flats, {:.0f} arcs); set to ignore'.format(ignored[-1],m,nflat,narc))
	return ignored


def matchCalibrations(dpcals,dpsrc,prefer=''):
	'''
	Purpose
	-------
	Chooses the calibration set for a source. This is the set with the closest file number, unless its airmass 
	differs from the source by more than CALIBRATION_AIRMASS_LIMIT. The slit image moves on the 
	detector as the telescope moves, so in that case the set closest in airmass and time is used instead.

	For a target, the set used by its standard comes first. Different flats leave a pixel-to-pixel ripple when the target
	is divided by the standard. It is not used if its airmass is outside of the limit and another set is closer.

	Parameters
	----------
	dpcals : pandas DataFrame
		log entries for the calibrations in the same mode as the source

	dpsrc : pandas DataFrame
		log entries for the source

	prefer : str, default=''
		calibration set used by the standard, e.g. '129-131'

	Outputs
	-------
	string giving the first and last file number of the calibration set
	'''
	cnum = np.array(dpcals['FILE_NUMBER'])
	cnum1 = cnum[np.where(np.abs(cnum-np.roll(cnum,1))>1)]
	cnum2 = cnum[np.where(np.abs(cnum-np.roll(cnum,-1))>1)]
	csets = ['{:.0f}-{:.0f}'.format(a,b) for a,b in zip(cnum1,cnum2)]
	ical = np.argmin(np.abs(cnum1-np.median(dpsrc['FILE_NUMBER'])))
	if prefer in csets: ical = csets.index(prefer)

# differences in airmass and time; without these keep the closest file number
	delta = {}
	for k in ['AIRMASS','MJD']:
		if k not in list(dpcals.columns) or k not in list(dpsrc.columns): return csets[ical]
		cval = np.array(pd.to_numeric(dpcals[k],errors='coerce'))
		sval = np.array(pd.to_numeric(dpsrc[k],errors='coerce'))
		if np.all(np.isfinite(cval))==False or np.all(np.isfinite(sval))==False: return csets[ical]
		cset = np.array([np.median(cval[(cnum>=a)&(cnum<=b)]) for a,b in zip(cnum1,cnum2)])
		delta[k] = np.abs(cset-np.median(sval))
	if delta['AIRMASS'][ical]<=CALIBRATION_AIRMASS_LIMIT: return csets[ical]

	inew = np.argmin(delta['AIRMASS']/MATCH_STATS['AIRMASS']['scale']+delta['MJD']/MATCH_STATS['MJD']['scale'])
	name = '{} ({:.0f}-{:.0f})'.format(dpsrc['NAME'].iloc[0],np.min(dpsrc['FILE_NUMBER']),np.max(dpsrc['FILE_NUMBER']))
	if inew!=ical: logger.warning(' Calibration set {} is {} {} but its airmass differs by {:.2f}; using {} instead'.format(csets[ical],'used by the standard of' if prefer in csets else 'closest to',name,delta['AIRMASS'][ical],csets[inew]))
	if delta['AIRMASS'][inew]>CALIBRATION_AIRMASS_LIMIT: logger.warning(' Calibration set {} for {} has an airmass difference {:.2f} greater than {:.2f}'.format(csets[inew],name,delta['AIRMASS'][inew],CALIBRATION_AIRMASS_LIMIT))
	return csets[inew]



#################################
######### PROCESS FOLDER ########
#################################

def processFolder(folder,verbose=False):
	'''
	Purpose
	-------
	Reads in fits files from a data folder and organizes into pandas dataframe 
	with select keywords from headers defined in HEADER_DATA

	Parameters
	----------
	folder : str
		full path to the data folder containing the fits files

	verbose : bool, default=False
		Set to True to return verbose output

	Outputs
	-------
	pandas DataFrame containing the main header elements of the fits data files

	Example
	-------
	>>> from pyspextool.batch import batch
	>>> dpath = '/Users/adam/data/spex/20200101/data/'
	>>> dp = batch.processFolder(dpath)
	>>> print(dp[:4])

					   FILE	 UT_DATE		  UT_TIME TARGET_NAME		   RA  \
		0	spc0001.a.fits  2003-05-21  05:46:06.300712   1104+1959  11:04:01.12   
		1	spc0002.b.fits  2003-05-21  05:48:25.591305   1104+1959  11:04:01.08   
		2	spc0003.b.fits  2003-05-21  05:50:42.924982   1104+1959  11:04:01.06   
		3	spc0004.a.fits  2003-05-21  05:53:02.194063   1104+1959  11:04:01.08   

	Dependencies
	------------
	astropy.coordinates
	astropy.io
	astropy.time
	astropy.units
	glob
	os.path
	pandas
	'''
# error checking folder 
	if os.path.isdir(folder) == False: 
		raise pySpextoolError('Cannot folder find {}'.format(folder))
	if folder[-1] != '/': folder=folder+'/'

# read in files, with accounting for .gz files
	files = glob.glob(folder+'/*.fits')
	gzflag = 0
	if len(files) == 0: 
		files = glob.glob(folder+'/*.fits.gz')
		gzflag = 1
	if len(files) == 0: 
		raise pySpextoolError('Cannot find any .fits data files in {}'.format(folder))

# run through each file header and populate the dataframe
	hpar = {}
	for k in list(HEADER_DATA.keys()): hpar[k] = []
	hpar['FILE'] = []
	partial = []
	signal = {}
	for i,f in enumerate(files):
		hpar['FILE'].append(os.path.basename(f))
		hdu = fits.open(f,ignore_missing_end=True)
		hdu[0].verify('silentfix')
		header = hdu[0].header
		if header.get('NAXIS1')==1024 and '.movie.' not in f:
			if len(findDeadColumns(hdu[0].data/float(header.get('DIVISOR',1))))>DEAD_COLUMN_MAX: partial.append(os.path.basename(f))
		if re.match(r'(flat|arc)(?!_off)',os.path.basename(f)):
			try: signal[os.path.basename(f)] = lampSignal(hdu[0].data/float(header.get('DIVISOR',1)))
			except Exception as e: logger.warning(' Could not measure the light in {}: {}'.format(os.path.basename(f),e))
		hdu.close()
		for k in list(HEADER_DATA.keys()):
			ref = ''
			for ii in HEADER_DATA[k]:
				if ii in list(header.keys()) and ref=='': ref=ii
			if ref!='': hpar[k].append(str(header[ref]))
			else: 
				hpar[k].append(ref)
				if verbose==True and i==0:
					logger.warning('Could not find keywords {} in file {}'.format(HEADER_DATA[k],f))

# arcs/flats
		if 'arc' in hpar['FILE'][-1]:
			hpar['NAME'][-1] = ARC_NAME
			hpar['TYPE'][-1] = 'calibration'
		if 'flat' in hpar['FILE'][-1]: 
			hpar['NAME'][-1] = FLAT_NAME
			hpar['TYPE'][-1] = 'calibration'

# generate pandas data frame
	dp = pd.DataFrame()
	for k in list(hpar.keys()): dp[k] = hpar[k]
	dp.sort_values(by='FILE',inplace=True,ignore_index=True)

# some formatting cleanup on names
	for k in ['.',',',' ']:
		dp['NAME'] = [x.replace(k,'_') for x in dp['NAME']]

# BEAM --> NOD
	if 'BEAM' in list(dp.columns): dp.rename(columns={'BEAM':'NOD'},inplace=True)

# update some of the mode names
	dp['MODE'] = ['SXD' if 'SHORTXD' in x.upper() else x for x in dp['MODE']]
	dp['MODE'] = ['Prism' if 'LOWRES' in x.upper() else x for x in dp['MODE']]
	dp['MODE'] = [x.replace('Long','L') for x in dp['MODE']]
	for x in ['INTEGRATION','COADDS']: dp[x] = [float(k) for k in dp[x]]

# fix coordinate strings
	for k in ['RA','DEC']: dp[k] = [x.strip() for x in dp[k]]
# missing coordinates: use the nearest file with the same name, or 0 if there is none
	missing = (dp['RA']=='') | (dp['DEC']=='')
	for i in dp.index[missing]:
		same = dp.index[(dp['NAME']==dp.loc[i,'NAME']) & ~missing]
		ref = same[np.argmin(np.abs(same-i))] if len(same)>0 else None
		for k,zero in [('RA','00:00:00'),('DEC','+00:00:00')]: dp.loc[i,k] = dp.loc[ref,k] if ref is not None else zero
		logger.warning(' No RA or DEC in the header of {}; using {}'.format(dp.loc[i,'FILE'],'the position in {}'.format(dp.loc[ref,'FILE']) if ref is not None else '0, 0'))
	dp['DEC'] = ['+{}'.format(x) if x[0] not in ['-','+'] else x for x in dp['DEC']]
	dp['RA'] = ['+{}'.format(x) if x[0] not in ['+'] else x for x in dp['RA']]
	# for i in range(len(dp)):
	# 	if (dp['DEC'].iloc[i])[0] not in ['-','+']: dp['DEC'].iloc[i] = '+'+dp['DEC'].iloc[i]
#		if dp.loc[i,'RA'][0]=='+': dp.loc[i,'RA'] = dp.loc[i,'RA'][1:]

# generate ISO 8601 time string and sort
	dp['DATETIME'] = [dp['UT_DATE'].iloc[i]+'T'+dp['UT_TIME'].iloc[i] for i in range(len(dp))]
	dp['MJD'] = [Time(d,format='isot', scale='utc').mjd for d in dp['DATETIME']]
	dp['INSTRUMENT'] = ['spex']*len(dp)
	if dp['MJD'].iloc[0]>INSTRUMENT_DATE_SHIFT: dp['INSTRUMENT'] = ['uspex']*len(dp)
	dp.sort_values('DATETIME',inplace=True)
	dp.reset_index(inplace=True,drop=True)

# ignore certain modes and slits
	dp.loc[dp['MODE'].isin(IGNORE_MODES),'TYPE'] = 'ignore'
	dp.loc[dp['SLIT'].isin(IGNORE_SLITS),'TYPE'] = 'ignore'

# alternate filename or shortname to replace target name if needed
	dp['SHORTNAME'] = ['J{}{}'.format(((dp['RA'].iloc[i]).replace(':','').replace('+',''))[:4],((dp['DEC'].iloc[i]).replace(':',''))[:5]) for i in range(len(dp))]
	if dp['INSTRUMENT'].iloc[0]=='uspex': nint=5
	else: nint =4
	dp['ALTNAME'] = [(x.replace('.a.fits','').replace('.b.fits','')[:-nint]).upper() for x in dp['FILE']]
	altnames = list(set(list(dp['ALTNAME'])))
	for x in ['ARC','FLAT']:
		if x in altnames: altnames.remove(x)
	if len(altnames)<=1: dp['ALTNAME'] = dp['SHORTNAME']
	for x in DEFAULT_TARGET_NAMES:
		dps = dp[dp['NAME']==x]
		if len(dps)>0:
			dps.reset_index(inplace=True)
			for i in range(len(dps)):
				dp.loc[dp['FILE']==dps['FILE'].iloc[i],'NAME'] = dps['ALTNAME'].iloc[i]

# target names
	names = list(set(list(dp['NAME'])))
	if ARC_NAME in names: names.remove(ARC_NAME)
	else: 
		if verbose==True: logger.warning('No arc lamp files identified in {}'.format(folder))
	if FLAT_NAME in names: names.remove(FLAT_NAME)
	else: 
		if verbose==True: logger.warning('No flat lamp files identified in {}'.format(folder))
# critical failure - only calibration files
	if len(names)==0:
		ignoreIncompleteCalibrations(dp)
		if verbose==True: logger.warning('No science files identified in {}'.format(folder))
		return dp

# fixed/moving - determined by range of position and motion of source
# uses SKIP_ANGSTEP to identify cases where user forgot to change source name
	dp['FIX-MOVE'] = ['fixed']*len(dp)
	dp['PS-EX'] = ['ps']*len(dp)
	for n in names:
		dps = dp[dp['NAME']==n]
		dpsa = dps[dps['NOD']=='A']
		if len(dpsa)>1:	
#			try:
			dpsa.reset_index(inplace=True)
			pos1 = SkyCoord(dpsa['RA'].iloc[0]+' '+dpsa['DEC'].iloc[0],unit=(u.hourangle, u.deg))
			pos2 = SkyCoord(dpsa['RA'].iloc[-1]+' '+dpsa['DEC'].iloc[-1],unit=(u.hourangle, u.deg))
			dx = pos1.separation(pos2).to(u.arcsec)
			time1 = Time(dpsa['DATETIME'].iloc[0],format='isot', scale='utc')
			time2 = Time(dpsa['DATETIME'].iloc[-1],format='isot', scale='utc')
			dt = (time2-time1).to(u.hour)
# very big move ==> likely failure to change name of target	
			if dx.value > SKIP_ANGSTEP:
				if verbose==True: logger.warning('Detected a jump of dx={:.1f} arcsec implying name change from {} failure; substituting in additional names...'.format(dx,n))
				for jjj in range(len(dps)-1):
					pos2 = SkyCoord(dps['RA'].iloc[jjj+1]+' '+dps['DEC'].iloc[jjj+1],unit=(u.hourangle, u.deg))
					if pos1.separation(pos2).to(u.arcsec).value > SKIP_ANGSTEP:
						dp.loc[dp['FILE']==dps['FILE'].iloc[jjj+1],'NAME'] = dps['ALTNAME'].iloc[jjj+1]
			elif dx.value > MOVING_MAXSEP or ((dx/dt).value>MOVING_ANGRATE and dt.value > MOVING_MINTIME):
				dp.loc[dp['NAME']==n,'FIX-MOVE'] = 'moving'
				if verbose==True: logger.info('{}: dx={:.1f} arcsec, dt={:.2f} hr, pm={:.2f} arcsec/hr = {}'.format(n,dx,dt,dx/dt,dp.loc[dp['NAME']==n,'FIX-MOVE']))
			else: pass
#			print('{} dx={:.1f} vs {:.1f} dx/dt={:.1f} vs {:.1f} dt={:.2f} dx? {} dx max?  {} dx/dt? {} label={}'.format(n,dx.value,MOVING_MAXSEP,(dx/dt).value,MOVING_ANGRATE,dt.value,dx.value > SKIP_ANGSTEP,dx.value > MOVING_MAXSEP,((dx/dt).value>MOVING_ANGRATE and dt.value > 0.1),list(dp.loc[dp['TARGET_NAME']==n,'FIX-MOVE'])[0]))
			# except Exception as e:
			# 	if verbose==True: logger.info('\tWarning: exception {} encountered for file {}; assuming fixed source'.format(e,dpsa['FILE'],iloc[0]))

# add source information based on All-sky Compiled Catalogue of 2.5 million stars, 3rd version (Kharchenko 2001)
	dp_acc = pd.read_csv(STANDARD_ACC_FILE)
	for x in list(ACC_COLS.keys()): dp[x] = ['-']*len(dp)
	for n in names:
		dpsel = dp[dp['NAME']==n]
		if len(dpsel)>0:
			dpsel.reset_index(inplace=True)
			coord = SkyCoord(dpsel['RA'].iloc[0]+' '+dpsel['DEC'].iloc[0],unit=(u.hourangle, u.deg))
			matched = quickMatch(coord,dp_acc,closest=True,brightest=ACC_COLS['LIT_VMAG'])
			if matched!=None:
				for x in list(ACC_COLS.keys()): 
					dp.loc[dp['NAME']==n,x] = str(matched[ACC_COLS[x]]).replace(' ','')
	dp['STD_CLASS'] = [standardClass(x) for x in dp['LIT_SPT']]

# set INITIAL target type based on integration time - VERY BAD GUESS
	dp.loc[dp['TYPE']=='','TYPE'] = 'target'
	dp.loc[(dp['TYPE']=='target') & (dp['MODE']=='Prism') & (dp['INTEGRATION']<=10),'TYPE'] = 'standard'
	dp.loc[(dp['TYPE']=='target') & (dp['MODE']=='SXD') & (dp['INTEGRATION']<=30),'TYPE'] = 'standard'
	dp.loc[(dp['TYPE']=='target') & (dp['MODE']=='LXD') & (dp['INTEGRATION']<=5),'TYPE'] = 'standard'

# some common moving targets
	for n in names:
		if n.upper() in COMMON_MOVING_TARGETS: 
			dp.loc[dp['NAME']==n,'FIX-MOVE'] = 'moving'
			dp.loc[dp['NAME']==n,'TYPE'] = 'target'

# any standards?
	dps = dp[dp['TYPE']=='standard']
	if len(dps)==0:
		dp.loc[dp['STD_CLASS']=='A','TYPE']='standard'
		dp.loc[dp['STD_CLASS']=='G','TYPE']='standard'

# are sources predominantly fixed or moving? determines the data type
	fmguess = 'fixed'
	dpt = dp[dp['TYPE']=='target']
	dps = dp[dp['TYPE']=='standard']
	dps = dps[dps['STD_CLASS']!='-']
	if len(dpt)>0 and len(dps)>0: 
		dpt.reset_index(inplace=True)
		dps.reset_index(inplace=True)
		dptf = dpt[dpt['FIX-MOVE']=='fixed']
		dptm = dpt[dpt['FIX-MOVE']=='moving']
		dpsa = dps[dps['STD_CLASS']=='A']
		dpsg = dps[dps['STD_CLASS']=='G']
		if len(dptm)>=len(dptf) or len(dpsg)>=len(dpsa): fmguess = 'moving'

# adjust accordingly
	logger.info(' Targets appear to be primarily {} sources'.format(fmguess))
	if fmguess=='fixed':
		dp.loc[(dp['STD_CLASS']=='A') & (dp['TYPE']=='target'),'TYPE'] = 'standard'
		dp.loc[(dp['STD_CLASS']!='A') & (dp['TYPE']=='standard'),'TYPE'] = 'target'
		#dp.loc[(dp['TYPE']=='target') & (dp['FIX-MOVE']=='moving'),'FIX-MOVE'] = 'fixed'
	else:
		dp.loc[(dp['STD_CLASS']=='G') & (dp['TYPE']=='target'),'TYPE'] = 'standard'
		dp.loc[(dp['STD_CLASS']!='G') & (dp['TYPE']=='standard'),'TYPE'] = 'target'
		dp.loc[(dp['TYPE']=='target') & (dp['FIX-MOVE']=='fixed'),'FIX-MOVE'] = 'moving'
# standards are stars, even if the pointing changed between two visits
	dp.loc[dp['TYPE']=='standard','FIX-MOVE'] = 'fixed'


# if standard guess was wrong, reset all standards back to targets
	# dpt = dp[dp['TYPE']=='target']
	# if len(dpt)==0: dp.loc[dp['TYPE']=='standard','TYPE'] = 'target'

# program and PI info (based on code by Evan Watson)
# NOTE: in this realization we're assuming its the same program and PI for the entire folder
# this overrules what is header
	obs_sch = pd.read_csv(OBSERVER_SCHEDULE_FILE, usecols=['MJD START','MJD END','PROGRAM','PI'])
	mjd = dp['MJD'].iloc[0]
	obs_sch = obs_sch[obs_sch['MJD START']<mjd]
	obs_sch = obs_sch[obs_sch['MJD END']>mjd]
	obs_sch.reset_index(inplace=True)
	if len(obs_sch)>0:
		dp['PROGRAM'] = [obs_sch['PROGRAM'].iloc[0]]*len(dp)
		dp['OBSERVER'] = [obs_sch['PI'].iloc[0]]*len(dp)

# Now run through standards and targets and determine if there are any odd sets/repeated ABs
# ignore any that are clearly repeats
	for x in ['target','standard']:
		dps = dp[dp['TYPE']==x]
# missing? throw a warning
		if len(dps)==0: 
			if verbose==True: logger.warning('No {}s present in list; be sure to check driver file carefully'.format(x))
		else:
			names = list(set(list(dps['NAME'])))
			for n in names:
				dpsel = dps[dps['NAME']==n]
				dpsel.reset_index(inplace=True)
				cnt = 0
				while cnt<len(dpsel)-1:
					if dpsel.loc[cnt,'NOD']==dpsel.loc[cnt+1,'NOD']:
						dp.loc[dp['FILE']==dpsel.loc[cnt,'FILE'],'TYPE']='ignore'
						logger.info(' Repeat pointing; setting file {} for source {} to ignore'.format(dpsel.loc[cnt,'FILE'],n))
						cnt+=1
					else: cnt+=2
# check last pair
				dpsel = dpsel[dpsel['TYPE']!='ignore']
				if len(dpsel)>1:
					dpsel.reset_index(inplace=True)
					if dpsel.loc[len(dpsel)-1,'NOD']==dpsel.loc[len(dpsel)-2,'NOD']:
						dp.loc[dp['FILE']==dpsel.loc[len(dpsel)-1,'FILE'],'TYPE']='ignore'
						logger.info(' Repeat pointing; setting file {} for source {} to ignore'.format(dpsel.loc[len(dpsel)-1,'FILE'],n))


# drop frames with a partial readout
	dropPartialReadouts(dp,partial)

# ignore lamp frames taken with the lamp off
	ignoreDarkLamps(dp,signal)

# ignore calibration sets without flats or arcs
	ignoreIncompleteCalibrations(dp)

# No standards? throw a warning
	dpt = dp[dp['TYPE']=='standard']
	if len(dpt)==0: 
		if verbose==True: logger.warning('No standards present in list; be sure to check driver file carefully')


	return dp




##############################
####### LOG GENERATION #######
##############################

def logTablestyle(val):
	'''
	Plotting style for pandas dataframe for html display
	NOT ACTUALLY SURE THIS IS DOING ANYTHING
	'''
	color='white'
	if isinstance(val,str) == True:
		if 'LowRes' in val: color='blue'
		if 'SXD' in val: color='green'
		if 'LXD' in val: color='red'
	return 'background-color: {}'.format(color)


def writeLog(dp,log_file='',options={},verbose=ERROR_CHECKING):
	'''
	Purpose
	-------
	Takes in dataFrame from processFolder and generates a log file based on 
	select header values defined in LOG_COLUMNS parameter in LOG_PARAMETERS

	Parameters
	----------
	dp : pandas DataFrame
		output of processFolder

	log_file : str, default=LOG_DEFAULT_FILENAME
		full path to output log file; 
		allowed file formats are .csv, .htm, .html, .json, .psv, .tab, .tex, .tsv, .txt, .xls, .xlsx 

	options : dict, default = {}
		options for log generation parameters that override defaults given in LOG_PARAMETERS,

	verbose : bool, default=ERROR_CHECKING
		Set to True to return verbose output

	Outputs
	-------
	No explicit returns; log file is output as specified by file extension

	Example
	-------
	>>> from pyspextool.batch import batch
	>>> dpath = '/Users/adam/data/spex/20200101/data/'
	>>> dp = batch.processFolder(dpath)
	>>> batch.writeLog(dp,dpath+'log.html',verbose=True)
		
		log written to /Users/adam/projects/spex_archive/testing/spex-prism/log.html
		
	Dependencies
	------------
	copy
	os.path
	pandas
	'''
# update default parameters with options
	parameters = copy.deepcopy(LOG_PARAMETERS)
	parameters.update(options)
	if log_file != '': parameters['FILENAME'] = log_file

# downselect columns to save out; by default
	if len(parameters['COLUMNS']) > 0:
		try: dpout = dp[parameters['COLUMNS']]
		except: 
			dpout = copy.deepcopy(dp)
			if verbose==True: 
				logger.warning(' Could not select subset of columns {} from data frame, saving all columns'.format(parameters['COLUMNS']))
				logger.warning(' Actual columns = {}'.format(dp.columns))
	else: dpout = copy.deepcopy(dp)

# fix for RA and DEC for proper formatting
# catch is for rare cases where telescope data is missed
	for x in ['RA','DEC']:
		if x in list(dpout.columns):
			for i,y in enumerate(dpout[x]):
				try: 
					if str(y)[0] not in ['-','+']: dpout[x].iloc[i]='+{}'.format(str(y))
				except Exception as e: 
					if verbose==True: logger.warning('\n\n{} error: {} for file {} is missing\n'.format(e,x,dpout['FILE'].iloc[i]))

# FIX FOR PATHOLOGICAL CASE WHERE NO TARGET NAMES ARE GIVEN
	if 'NAME' in list(dpout.columns) and 'TYPE' in list(dpout.columns):
		dpouts = dpout[dpout['TYPE'] != 'calibration']
		dpouts.reset_index(inplace=True)
		tnames = list(set(list(dpouts['NAME'])))
		tnames = [str(x) for x in tnames]
		if len(tnames)==1 and len(dpouts)>50:
			if verbose==True: logger.warning('Only one target name {} suggesting an issue with labeling'.format(tnames[0]))
			if 'RA' in list(dpout.columns) and 'DEC' in list(dpout.columns):
				for i in range(len(dpout)):
					if tnames[0] in dpout['NAME'].iloc[i]:
						dpout['NAME'].iloc[i] = ('J{}{}'.format((dpout['RA'].iloc[i])[:6],(dpout['DEC'].iloc[i])[:6])).replace('J+','J').replace(':','')
				if verbose==True: logger.info('Replaced target names with coordinate short names')

# add on a NOTES column
	dpout['NOTES'] = ['']*len(dpout)

# save depends on file name
	ftype = parameters['FILENAME'].split('.')[-1]
	if ftype in ['xls','xlsx']: dpout.to_excel(parameters['FILENAME'],index=False)	
	elif ftype in ['csv']: dpout.to_csv(parameters['FILENAME'],sep=',',index=False)	
	elif ftype in ['tsv','txt','tab']: dpout.to_csv(parameters['FILENAME'],sep='\t',index=False)	
	elif ftype in ['psv']: dpout.to_csv(parameters['FILENAME'],sep='|',index=False)	
	elif ftype in ['tex']: dpout.to_latex(parameters['FILENAME'],longtable=True,index=False)	
	elif ftype in ['json']: dpout.to_json(parameters['FILENAME'])	
	elif ftype in ['htm','html']:
		dpout.style.apply(logTablestyle(True))
		if parameters['HTML_TEMPLATE_FILE'] != '' and os.path.exists(parameters['HTML_TEMPLATE_FILE']):
			with open(parameters['HTML_TEMPLATE_FILE'],'r') as f: dphtml = f.read()
		else: dphtml = copy.deepcopy(parameters['BASE_HTML'])
		for x in ['INSTRUMENT','UT_DATE']:
			if x in list(dp.columns): 
				dphtml = dphtml.replace('[{}]'.format(x),dp[x].iloc[0])
		dphtml = dphtml.replace('[TABLE]',dpout.to_html(classes='table table-striped text-center',index=False,bold_rows=True))
		with open(parameters['FILENAME'],'w') as f: f.write(dphtml)
	else: raise pySpextoolError('Could not write out to {}; unknown file format'.format(parameters['FILENAME']))

	if verbose==True: logger.info(' log written to {}'.format(parameters['FILENAME']))
	return


# simple quick converter
def log_to_html(infile,outfile='',html_template_file=LOG_PARAMETERS['HTML_TEMPLATE_FILE'],verbose=ERROR_CHECKING):
# read in based on file type
	ftype = infile.split('.')[-1]
	if ftype in ['xls','xlsx']: dp = pd.read_excel(infile)	
	elif ftype in ['csv']: dp = pd.read_csv(infile,sep=',')	
	elif ftype in ['tsv','txt','tab']: dp = pd.read_csv(infile,sep='\t')	
	elif ftype in ['psv']: dp = pd.read_csv(infile,sep='|')	
	else: 
		if verbose==True: logger.warning(' Cannot read in file {}; no conversion done'.format(infile))
	if outfile=='': outfile = infile.replace('.'+ftype,'.html')

# make table
#	dp.style.apply(logTablestyle(True))
	dptbl = dp.to_html(classes='table table-striped text-center',index=False,bold_rows=True)
# use template - should include tags [TABLE], [INSTRUMENT], and [UT_DATE]
	if html_template_file != '' and os.path.exists(html_template_file):
		with open(html_template_file,'r') as f: dphtml = f.read()
		for x in ['INSTRUMENT','UT_DATE']:
			if x in list(dp.columns): 
				dphtml = dphtml.replace('[{}]'.format(x),dp[x].iloc[0])
		dphtml = dphtml.replace('[TABLE]',dptbl)
		with open(outfile,'w') as f: f.write(dphtml)
# just output table
	else: 
		with open(outfile,'w') as f: f.write(dptbl)

	if verbose==True: logger.info(' log written to {}'.format(outfile))
	return	


#############################
##### BATCH DRIVER FILE #####
#############################

# TO BE ADDED:
# - OPTIONS FOR EXTRACTING/REDUCING STANDARD IN NON-REGULAR WAYS (A-SKY, ORDERS, IMCOMBINE)
def readDriver(
	driver_file:str,
	options:dict={},
	update:bool=True,
	verbose:bool=ERROR_CHECKING):
	'''
	Purpose
	-------
	Reads in batch driver file into a dictionary for processing

	Parameters
	----------
	driver_file : str
		full path to output file for batch driver

	options : dict, default = {}
		options for batch reduction parameters that override defaults given in BATCH_PARAMETERS,
		but are themselves overridden by what is in batch driver file

	verbose : bool, default=ERROR_CHECKING
		set to True to return verbose output

	Outputs
	-------
	Returns dictionary of batch reduction parameters

	Example
	-------
	>>> from pyspextool.batch import batch
	>>> import yaml
	>>> driver_file = '/Users/adam/projects/spex_archive/testing/150512/proc/driver.txt'
	>>> params = batch.readDriver(driver_file)
	>>> print(yaml.dump(params))
		
		ARC_FILE_PREFIX: arc-
		CALIBRATED_FILE_PREFIX: calspec
		CAL_FOLDER: /Users/adam/projects/spex_archive/testing/150512/cals/
		CAL_SETS: 34-39,70-75,92-97,114-119,142-147
		COMBINED_SPECTRA_FILE_PREFIX: combspec
		DATA_FOLDER: /Users/adam/projects/spex_archive/testing/150512/data/
		...
		
	Dependencies
	------------
	copy
	os.path
	pandas
	yaml
	'''
# check presence of file
	if os.path.exists(driver_file)==False:
		raise pySpextoolError('Cannot find batch driver file {}; check path'.format(driver_file))

# update default parameters with passed options
	parameters = copy.deepcopy(BATCH_PARAMETERS)
	parameters.update(options)

# read in
	f = open(driver_file,'r')
	lines = f.readlines()
	f.close()

# check if this is an OLD format or NEW format based on presence of OBSERVATION_PARAMETERS_REQUIRED['KEY']
	klines = list(filter(lambda x: OLD_KEY in x, lines))
# old format
	if len(klines)>0:
#		raise pySpextoolError('This is based on old driver format; need to add in adaption code')
		if update==True:
			_ = _driverConvert(driver_file,driver_file.replace('.txt','_updated.txt'))
#		parameters.update(newpar)
			driver_file = driver_file.replace('.txt','_updated.txt')
			f = open(driver_file,'r')
			lines = f.readlines()
			f.close()
		else:
			raise pySpextoolError('driver file {} is in an old format; re-run batch with --rebuild-driver option'.format(driver_file))

# extract keyword = value lines outside target observations and use to update parameters
	lines = list(filter(lambda x: (x != ''), lines))
	lines = list(filter(lambda x: (x != '\n'), lines))
	lines = list(filter(lambda x: (x[0] != '#'), lines))
	klines = list(filter(lambda x: STANDARD_PARAMETERS_REQUIRED['KEY'] not in x, lines))
	klines = list(filter(lambda x: TARGET_PARAMETERS_REQUIRED['KEY'] not in x, klines))
	klines = list(filter(lambda x: ('=' in x), klines))
	klines = [l.replace(' ','').replace('\n','') for l in klines]
	new_kpar = dict([l.strip().split('=') for l in klines])
	parameters.update(new_kpar)

# standard extraction parameters
	slines = list(filter(lambda x: STANDARD_PARAMETERS_REQUIRED['KEY'] in x, lines))
	dpstd = pd.read_csv(StringIO(''.join(slines)),delimiter=r'\s+',names=list(STANDARD_PARAMETERS_REQUIRED.keys()))

# standard extraction parameters
	slines = list(filter(lambda x: TARGET_PARAMETERS_REQUIRED['KEY'] in x, lines))
	dpsrc = pd.read_csv(StringIO(''.join(slines)),delimiter=r'\s+',names=list(TARGET_PARAMETERS_REQUIRED.keys()))

# add optional parameters as needed for both modes
	for dp in [dpstd,dpsrc]:		
		for k in list(EXTRACTION_PARAMETERS_OPTIONAL.keys()): dp[k] = [EXTRACTION_PARAMETERS_OPTIONAL[k]['default']]*len(dp)

# add options if present
		for i,optcol in enumerate(dp['OPTIONS']):
			optlist = [o.split('=') for o in str(optcol).replace('None','').replace('nan','').split(';')]
			options = {}
			for opt in optlist:
				if len(opt)==2: options[str(opt[0]).upper()]=opt[1]
# special for guess apertures
			for k in ['GUESS','TRY','MAYBE']:
				if k in list(options.keys()):
					dp.at[dp.index[i],'APERTURE_METHOD'] = 'guess'
					dp.at[dp.index[i],'APERTURE_POSITIONS'] = [float(x) for x in options[k].split(',')]
					del options[k]
# special for fixed apertures
			for k in ['FIXED','FORCE','FIX']:
				if k in list(options.keys()):
					dp.at[dp.index[i],'APERTURE_METHOD'] = 'fixed'
					dp.at[dp.index[i],'APERTURE_POSITIONS'] = [float(x) for x in options[k].split(',')]
					del options[k]
# number of apertures
			par = 'NAPS'
			napsset = False
			kys = [par,*EXTRACTION_PARAMETERS_OPTIONAL[par]['alt']]
			for k in kys:
				if k in list(options.keys()):
					try: 
						dp.at[dp.index[i],par] = int(options[k])
						napsset = True
					except: logger.warning(' Could not interpret {} = {} which must be an int; retaining {}'.format(par,options[k],dp[par].iloc[i]))
					del options[k]
# telluric correction type, if not the default for fixed (A0 V) or moving (reflectance) targets
			par = 'TELLURIC'
			for k in [par,*EXTRACTION_PARAMETERS_OPTIONAL[par]['alt']]:
				if k in list(options.keys()):
					val = [x for x in TELLURIC_TYPES if x.replace(' ','').upper()==str(options[k]).replace(' ','').replace('_','').upper()]
					if len(val)==0: raise pySpextoolError('{} = {} for {} {} must be one of A0V, reflectance or basic'.format(k,options[k],dp['NAME'].iloc[i],dp['FILES'].iloc[i]))
					dp.at[dp.index[i],par] = val[0]
					del options[k]
# nodding mode
			for k in ['NOD','SUB','SUBTRACT']:
				if k in list(options.keys()):
					if str(options[k]).strip().upper() in EXTRACTION_NODS:
						dp.at[dp.index[i],'NOD'] = str(options[k]).strip().upper()
					del options[k]

# without a B beam there is one aperture unless NAPS is set; given positions determine the number of apertures
			npos = len(dp['APERTURE_POSITIONS'].iloc[i])
			nset = dp['NAPS'].iloc[i] if napsset==True else None
			if nset is not None and nset<1: raise pySpextoolError('NAPS = {} for {} {} must be 1 or more'.format(nset,dp['NAME'].iloc[i],dp['FILES'].iloc[i]))
			if dp['APERTURE_METHOD'].iloc[i] in ['guess','fixed']:
				if nset is not None and nset!=npos: raise pySpextoolError('NAPS = {} for {} {} but {} aperture positions are given; fix the driver'.format(nset,dp['NAME'].iloc[i],dp['FILES'].iloc[i],npos))
				dp.at[dp.index[i],'NAPS'] = npos
			elif str(dp['NOD'].iloc[i]).upper()!='A-B':
				if nset is None: dp.at[dp.index[i],'NAPS'] = 1
			elif nset is not None and nset!=2: 
				logger.warning(' NAPS = {} for {} {} is not used in A-B mode without positions; give all of them, e.g. guess=3.7,11.2'.format(nset,dp['NAME'].iloc[i],dp['FILES'].iloc[i]))

# each aperture needs its own guess, so A-B needs two numbers, e.g. guess=3.7,11.2
			if dp['APERTURE_METHOD'].iloc[i]=='guess' and str(dp['NOD'].iloc[i]).upper()=='A-B' and len(dp['APERTURE_POSITIONS'].iloc[i])<2:
				logger.warning(' Only one guess position for {} {} in A-B mode, so only one of the two spectra in each pair will be extracted; give two, e.g. guess=3.7,11.2'.format(dp['NAME'].iloc[i],dp['FILES'].iloc[i]))

# downselect orders and set scaling order (don't do for prism!)
			if str(dp['MODE'].iloc[i]).upper() != 'PRISM':
				for par in ['ORDERS','SCALE_ORDER']:
					kys = [par,*EXTRACTION_PARAMETERS_OPTIONAL[par]['alt']]
					for k in kys:
						if k in list(options.keys()): 
							dp.loc[i,par] = int(options[k]) if par=='SCALE_ORDER' else str(options[k]).strip()
							del options[k]

# do individual extractions or combine images? (True/False)
			for par in ['INDIVIDUAL','IMCOMBINE','COMBINE_SETS']:
				kys = [par,*EXTRACTION_PARAMETERS_OPTIONAL[par]['alt']]
				for k in kys:
					if k in list(options.keys()): 
						if str(options[k]).upper() in ['TRUE','YES','Y','T']: dp.at[dp.index[i],par] = True
						if str(options[k]).upper() in ['FALSE','NO','N','F']: dp.at[dp.index[i],par] = False
						del options[k]
# no background subtraction, or fixed parts of the slit in arcsec, e.g. background=0.5-2.5,12-14
			nobackground = False
			for k in ['BACKGROUND_RADIUS',*EXTRACTION_PARAMETERS_OPTIONAL['BACKGROUND_RADIUS']['alt']]:
				if k in list(options.keys()):
					if str(options[k]).strip().upper() in ['NONE','NO','FALSE','OFF']:
						nobackground = True
						del options[k]
					elif re.match(r'^[\d.]+-[\d.]+(,[\d.]+-[\d.]+)*$',str(options[k]).strip())!=None:
						dp.at[dp.index[i],'BACKGROUND_REGIONS'] = str(options[k]).strip()
						del options[k]
# set aperture, psf, background widths
			for par in ['APERTURE','PSF_RADIUS','BACKGROUND_RADIUS','BACKGROUND_WIDTH']:
				kys = [par,*EXTRACTION_PARAMETERS_OPTIONAL[par]['alt']]
				for k in kys:
					if k in list(options.keys()): 
						try: dp.at[dp.index[i],par] = float(options[k])
						except: logger.warning(' Could not interpret {} = {} which must be an float; retaining {}'.format(par,options[k],dp[par].iloc[i]))
						del options[k]
# number of the sky frame to subtract from each image in A-SKY mode
			for k in ['SKY',*EXTRACTION_PARAMETERS_OPTIONAL['SKY']['alt']]:
				if k in list(options.keys()):
					try: dp.at[dp.index[i],'SKY'] = int(options[k])
					except: logger.warning(' Could not interpret SKY = {} which must be one file number'.format(options[k]))
					del options[k]
# background=none turns off the background subtraction; optimal extraction needs it, so the spectrum is a sum within psf
			if nobackground==True:
				for par in ['BACKGROUND_RADIUS','BACKGROUND_WIDTH']: dp.at[dp.index[i],par] = np.nan
				dp.at[dp.index[i],'APERTURE'] = max(float(dp['APERTURE'].iloc[i]),float(dp['PSF_RADIUS'].iloc[i]))
				dp.at[dp.index[i],'PSF_RADIUS'] = dp['APERTURE'].iloc[i]
# checks on psf and aperture radii
			if float(dp['APERTURE'].iloc[i]) > float(dp['PSF_RADIUS'].iloc[i]):
				dp.at[dp.index[i],'PSF_RADIUS'] = dp['APERTURE'].iloc[i]
				logger.info(' Increased PSF_RADIUS for source {} to match APERTURE = {}'.format(dp['NAME'].iloc[i],dp['APERTURE'].iloc[i]))
			if float(dp['APERTURE'].iloc[i]) > float(dp['BACKGROUND_RADIUS'].iloc[i]):
				dp.at[dp.index[i],'BACKGROUND_RADIUS'] = float(dp['APERTURE'].iloc[i])+0.05
				logger.info(' Increased BACKGROUND_RADIUS for source {} to match APERTURE = {}'.format(dp['NAME'].iloc[i],dp['APERTURE'].iloc[i]))

# NEED TO CHECK IF ALL STANDARDS REFERENCED IN SCIENCE SETS ARE PRESENT IN STANDARD SETS

# save off parameters
	parameters['STANDARDS']=dpstd.to_dict(orient='list')
	parameters['TARGETS']=dpsrc.to_dict(orient='list')
#	print(parameters)
	
	return parameters


def _driverConvert(
	old_file:str=DRIVER_DEFAULT_FILENAME,
	new_file:str=None,
	log_file:str=None,
	check:bool=True,
	verbose:bool=ERROR_CHECKING):
	'''
	Purpose
	-------
	Converts driver file from original version to new version (Nov 2026)
	'''
# check presence of file
	if os.path.exists(old_file)==False:
		raise pySpextoolError('Cannot find driver file {}; check path'.format(old_file))
	if new_file==None: new_file = old_file.replace('.txt','_updated.txt')

# read in log file
	logdata = pd.DataFrame()
	if log_file!=None:
		if os.path.exists(log_file)==True:
			try: 
				logdata = pd.read_csv(log_file)
				logdata['FILENUM'] = [int(x.split('.')[-3]) for x in logdata['FILE']]
			except: logger.warning(' Could not read in log file {}'.format(log_file))

# read in entire original file
	f = open(old_file,'r')
	lines = f.readlines()
	f.close()

# open new file for writing
	try: f = open(new_file,'w')
	except: raise pySpextoolError('Cannot write updated driver file {}'.format(new_file))

# all lines not OBS_SET
	slines = list(filter(lambda x: OLD_KEY not in x, lines))
	slines = list(filter(lambda x: '# Science' not in x, slines))
	slines = list(filter(lambda x: '#	Mode	Target Type' not in x, slines))
	for line in slines: f.write(line)

# work on only the science lines
	slines = list(filter(lambda x: OBSERVATION_PARAMETERS_REQUIRED['KEY'] in x, lines))
	dporig = pd.read_csv(StringIO(''.join(slines)),delimiter=r'\s+',names=list(OBSERVATION_PARAMETERS_REQUIRED.keys()))

# target information
	dpsrc = dporig[['MODE','STD_NAME','STD_SPT','STD_FILES','OPTIONS']]
	dpsrc['OPTIONS'] = [str(x).replace('nan','None') for x in dpsrc['OPTIONS']]
	for x in ['KEY','SLIT']: dpsrc[x] = [TARGET_PARAMETERS_REQUIRED[x]]*len(dpsrc)
	for x in ['NAME','PREFIX','FILES','FLAT_FILE','WAVECAL_FILE']: dpsrc[x] = dporig[x]
	dpsrc['FIX-MOVE'] = [x.split('-')[0] for x in dporig['TYPE']]
	dpsrc['PS-EX'] = [x.split('-')[1] for x in dporig['TYPE']]
	dpsrc['NOD'] = dporig['REDUCTION_MODE']
	dpsrc['SLIT'] = [TARGET_PARAMETERS_REQUIRED['SLIT']]*len(dpsrc)
	if len(logdata)==0 or 'FILENUM' not in logdata.columns or 'SLIT' not in logdata.columns:
		logger.warning(' Assuming default slit size of {}'.format(TARGET_PARAMETERS_REQUIRED['SLIT']))
	else:
		for i,file in enumerate(dpsrc['FILES']):
			logsel = logdata[logdata['FILENUM']==int(file.split('-')[0])]
			if len(logsel)>0: 
				logsel.reset_index(index=False)
				dpsrc['SLIT'].iloc[i] = str(logsel['SLIT'].iloc[0])
			else: 
				if verbose==True: logger.info(' Could not determine slit for source files {}; assuming default slit size of {}'.format(file,TARGET_PARAMETERS_REQUIRED['SLIT']))
	dpsrc = dpsrc[list(TARGET_PARAMETERS_REQUIRED.keys())]

# standard information
	dpstd = dporig[['MODE']]
	for x in ['KEY','SLIT','OPTIONS','FIX-MOVE','PS-EX','OPTIONS']: dpstd[x] = [STANDARD_PARAMETERS_REQUIRED[x]]*len(dpstd)
	for x in ['NAME','PREFIX','FILES','FLAT_FILE','WAVECAL_FILE','SPT']: dpstd[x] = dporig['STD_{}'.format(x)]
	for x in ['BMAG','VMAG']: dpstd[x] = dporig['STD_{}'.format(x[0])]
	dpstd['NOD'] = dporig['STD_REDUCTION_MODE']
	dpstd['SLIT'] = dpsrc['SLIT']
	if len(logdata)>0 and 'FILENUM' not in logdata.columns and 'SLIT' not in logdata.columns:
		for i,file in enumerate(dpstd['FILES']):
			logsel = logdata[logdata['FILENUM']==int(file.split('-')[0])]
			if len(logsel)>0: 
				logsel.reset_index(index=False)
				dpstd['SLIT'].iloc[i] = str(logsel['SLIT'].iloc[0])
			else: 
				if verbose==True: logger.info(' Could not determine slit for standard files; assuming same as science targets')
	dpstd = dpstd[list(STANDARD_PARAMETERS_REQUIRED.keys())]

# output all of the standards
	f.write('\n# Standard star observations\n')
	f.write('#\b'+dpstd.to_string(index=False)[1:]+'\n')

# output all of the sources
	f.write('\n# Science observations\n')
	f.write('#\b'+dpsrc.to_string(index=False)[1:]+'\n')

# done!
	f.close()

# report out location
	if verbose==True: 
		logger.info(' Updated batch instruction file written to {}'.format(new_file))

# if check=True, read back in and return parameters
	if check==True:
		return readDriver(new_file,verbose=verbose,update=False)


# 	lines = list(filter(lambda x: (x != ''), lines))
# 	lines = list(filter(lambda x: (x != '\n'), lines))
# 	lines = list(filter(lambda x: (x[0] != '#'), lines))

# # extract keyword = value lines outside target observations and use to update parameters
# 	klines = list(filter(lambda x: ('=' in x), lines))
# 	klines = list(filter(lambda x: OBSERVATION_PARAMETERS_REQUIRED['KEY'] not in x, klines))
# 	klines = [l.replace(' ','').replace('\n','') for l in klines]
# 	new_kpar = dict([l.strip().split('=') for l in klines])
# 	parameters.update(new_kpar)

# insert the individual science sets
# 	parameters = {}
# 	slines = list(filter(lambda x: OBSERVATION_PARAMETERS_REQUIRED['KEY'] in x, lines))
# 	for i,sline in enumerate(slines):
# 		spar = copy.deepcopy(OBSERVATION_PARAMETERS_REQUIRED)
# 		for k in list(EXTRACTION_PARAMETERS_OPTIONAL.keys()):
# 			for x in ['STD','TARGET']: spar['{}_{}'.format(x,k)] = EXTRACTION_PARAMETERS_OPTIONAL[k]['default']
# # update with global batch parameters			
# 		for k in list(spar.keys()):
# 			if k in list(parameters.keys()):
# 				if parameters[k]!='': spar[k] = parameters[k]
# # update with passed required parameters			
# 		rpars = sline.replace('\n','').split('\t')
# 		if len(rpars) < len(list(OBSERVATION_PARAMETERS_REQUIRED.keys())):
# #			if verbose==True: logger.warning('Line\n{}\ncontains fewer than the required parameters\n{}; skipping'.format(sline,OBSERVATION_PARAMETERS_REQUIRED))
# 			if verbose==True: logger.warning('Line\n{}\ncontains fewer than the required parameters; skipping'.format(sline))
# 		else:
# 			for ii,k in enumerate(list(OBSERVATION_PARAMETERS_REQUIRED.keys())): spar[k] = rpars[ii+1]
# # update with optional parameters			
# 			opars = list(filter(lambda x: ('=' in x), rpars))
# 			new_opar = dict([l.strip().split('=') for l in opars])
# 			for k in list(new_opar.keys()): new_opar[k.upper()] = new_opar.pop(k)
# # process special cases
# # Use guess apertures
# 			for k in ['GUESS','TRY','MAYBE']:
# 				if k in list(new_opar.keys()):
# 					new_opar['TARGET_APERTURE_METHOD'] = 'guess'
# 					new_opar['TARGET_APERTURE_POSITIONS'] = [float(x) for x in new_opar[k].split(',')]
# # Use fixed apertures
# 			for k in ['FORCE','FIXED','FIX']:
# 				if k in list(new_opar.keys()):
# 					new_opar['TARGET_APERTURE_METHOD'] = 'fixed'
# 					new_opar['TARGET_APERTURE_POSITIONS'] = [float(x) for x in new_opar[k].split(',')]
# # override for subtraction mode - necessary?
# 			if 'SUB' in list(new_opar.keys()):
# 				new_opar['TARGET_REDUCTION_MODE'] = new_opar['SUB'].strip()
# # shorthand for order/orders
# 			for k in ['ORDER','ORDERS']:
# 				if k in list(new_opar.keys()): new_opar['TARGET_ORDERS'] = new_opar[k]
# # shorthand for STANDARD order/orders
# 			for k in ['STDORDER','STDORDERS']:
# 				if k in list(new_opar.keys()): new_opar['STD_ORDERS'] = new_opar[k]
# # shorthand for order used to scale science spectra
# 			for k in ['SCLORDER','SCALE']:
# 				if k in list(new_opar.keys()): 
# 					try:
# 						x = int(new_opar[k])
# 						new_opar['TARGET_SCALE_ORDER'] = x
# 					except: logger.warning(' Could not interpret scaling order {} which must be an int; retaining {}'.format(new_opar[k],new_opar['TARGET_SCALE_ORDER']))
# # shorthand for order used to scale STANDARD spectra
# 			for k in ['STDSCLORDER','STDSCALE']:
# 				if k in list(new_opar.keys()): 
# 					try:
# 						x = int(new_opar[k])
# 						new_opar['STD_SCALE_ORDER'] = x
# 					except: logger.warning(' Could not interpret scaling order {} which must be an int; retaining {}'.format(new_opar[k],new_opar['STD_SCALE_ORDER']))
# # shorthand for individual extractions
# 			for k in ['INDIVIDUAL','IND','EACH']:
# 				if k in list(new_opar.keys()): 
# 					if 'TRUE' in str(new_opar[k]).upper(): new_opar['INDIVIDUAL'] = True
# 					else: new_opar['INDIVIDUAL'] = False
# # shorthand for combining images before extraction
# 			for k in ['COMBINEIMAGE','COMBIMAGE','COMBIM','IMAGECOMBINE','IMCOMBINE','IMCOMB']:
# 				if k in list(new_opar.keys()): 
# 					if 'TRUE' in str(new_opar[k]).upper(): new_opar['IMCOMBINE'] = True
# 					else: new_opar['IMCOMBINE'] = False
# # if target/std prefix not given, assumed targets
# 			for k in list(EXTRACTION_PARAMETERS_OPTIONAL.keys()):
# 				if k in list(new_opar.keys()): new_opar['TARGET_{}'.format(k)] = new_opar[k]
# # preserve type information (string conversion)
# 			for k in list(EXTRACTION_PARAMETERS_OPTIONAL.keys()):
# 				for x in ['TARGET','STD']:
# 					if '{}_{}'.format(x,k) in list(new_opar.keys()):
# 						if isinstance(EXTRACTION_PARAMETERS_OPTIONAL[k]['default'],int):
# 							new_opar['{}_{}'.format(x,k)] = int(new_opar['{}_{}'.format(x,k)])
# 						if isinstance(EXTRACTION_PARAMETERS_OPTIONAL[k]['default'],float):
# 							new_opar['{}_{}'.format(x,k)] = float(new_opar['{}_{}'.format(x,k)])
# 			spar.update(new_opar)
# # checks on psf and aperture radii
# 		for x in ['TARGET','STD']:
# 			if spar['{}_APERTURE'.format(x)] > spar['{}_PSF_RADIUS'.format(x)]: 
# 				spar['{}_PSF_RADIUS'.format(x)] = spar['{}_APERTURE'.format(x)]
# 				if verbose==True: logger.info(' Increased {}_PSF_RADIUS to match {}_APERTURE = {}'.format(x,x,spar['{}_APERTURE'.format(x)]))
# 			if spar['{}_APERTURE'.format(x)] > spar['{}_BACKGROUND_RADIUS'.format(x)]: 
# 				spar['{}_BACKGROUND_RADIUS'.format(x)] = spar['{}_APERTURE'.format(x)]+0.05
# 				if verbose==True: logger.info(' Increased {}_BACKGROUND_RADIUS to match {}_APERTURE = {}'.format(x,x,spar['{}_APERTURE'.format(x)]))

# 		parameters['{}-{}'.format(OBSERVATION_PARAMETERS_REQUIRED['KEY'],str(i+1).zfill(4))] = spar

# some specific parameters that need format conversation
# THESE COMMANDS ARE NO LONGER USED
	# for k in ['qa_write','qa_show']:
	# 	if k in list(parameters.keys()): parameters[k] = bool(parameters[k])

# report out parameters
	# if verbose==True:
	# 	print('\nDriver parameters:')
	# 	print(yaml.dump(parameters))

	return parameters


def writeDriver(dp,driver_file='driver.txt',data_folder='',options={},create_folders=False,comment='',check=ERROR_CHECKING,verbose=ERROR_CHECKING):
	'''
	Purpose
	-------
	Writes the batch driver file based on pandas DataFrame input from processFolder and 
	additional user-supplied options

	Parameters
	----------
	dp : pandas DataFrame
		output of processFolder

	driver_file : str, default = 'driver.txt'
		full path to output file for batch driver

	data_folder : str, default = ''
		full path to data folder containing raw science files

	options : dict, default = {}
		options for driver parameter that override defaults given in BATCH_PARAMETERS

	create_folders: bool, default = False
		if set to True, create proc, cals, and qa folders if they don't exist

	comment: str, default = ''
		comment string to add to head of driver file for information purposes

	check : bool, default=ERROR_CHECKING
		set to True to check contents of driver file by reading it in and returnin parameters

	verbose : bool, default=ERROR_CHECKING
		set to True to return verbose output

	Outputs
	-------
	If check==True, returns dictionary of batch reduction parameters (output of readDriver)
	otherwise returns nothing; in either case, writes contents to file specified by driver_file


	Example
	-------
	(1) Create from processFolder output:

	>>> from pyspextool.batch import batch
	>>> dpath = '/Users/adam/projects/spex_archive/testing/spex-prism/data/'
	>>> driver_file = '/Users/adam/projects/spex_archive/testing/spex-prism/proc/driver.txt'
	>>> dp = batch.processFolder(dpath,verbose=False)
	>>> pars = batch.writeDriver(dp,driver_file=driver_file,data_folder=dpath,create_folders=True,check=True,verbose=True)
			
			Created CALS_FOLDER folder /Users/adam/projects/spex_archive/testing/spex-prism/cals/
			Created PROC_FOLDER folder /Users/adam/projects/spex_archive/testing/spex-prism/proc/
			Created QA_FOLDER folder /Users/adam/projects/spex_archive/testing/spex-prism/qa/

			Batch instructions written to /Users/adam/projects/spex_archive/testing/spex-prism/proc/driver.txt, please this check over before proceeding

			Driver parameters:
			ARC_FILE_PREFIX: arc
			CALIBRATED_FILE_PREFIX: calspec
			CALS_FOLDER: /Users/adam/projects/spex_archive/testing/spex-prism/cals
			CAL_SETS: 15-20
			...

	(2) Create from previously created log file:
	>>> from pyspextool.batch import batch
	>>> import pandas
	>>> dpath = '/Users/adam/projects/spex_archive/testing/spex-prism/data/'
	>>> log_file = '/Users/adam/projects/spex_archive/testing/spex-prism/proc/logs.csv'
	>>> driver_file = '/Users/adam/projects/spex_archive/testing/spex-prism/proc/driver.txt'
	>>> dp = pandas.read_csv(log_file,sep=',')
	>>> pars = batch.writeDriver(dp,driver_file=driver_file,data_folder=dpath,create_folders=True, check=True, verbose=True)

			Batch instructions written to /Users/adam/projects/spex_archive/testing/spex-prism/proc/driver.txt, please this check over before proceeding

			Driver parameters:
			ARC_FILE_PREFIX: arc
			CALIBRATED_FILE_PREFIX: calspec
			CALS_FOLDER: /Users/adam/projects/spex_archive/testing/spex-prism/cals
			CAL_SETS: 15-20
			...
		
	Dependencies
	------------
	copy
	numpy
	os.path
	pandas
	readDriver()
	'''
# manage default options
	driver_param = copy.deepcopy(BATCH_PARAMETERS)
	driver_param.update(options)
	if data_folder != '': driver_param['DATA_FOLDER'] = data_folder

# check folders
	if os.path.exists(driver_param['DATA_FOLDER'])==False:
		raise pySpextoolError('Cannot find data folder {}: you must include this in batch driver file'.format(driver_param['DATA_FOLDER']))
	for x in ['CALS_FOLDER','PROC_FOLDER','QA_FOLDER']:
# if blank, create cals, proc, and qa folders parallel to data folder
		if driver_param[x]=='': 
			driver_param[x] = os.path.join(os.path.split(driver_param['DATA_FOLDER'])[0],(x.split('_')[0]).lower())
		if os.path.exists(driver_param[x])==False:
			if create_folders==True: 
				os.mkdir(driver_param[x])
				if verbose==True: logger.info('Created {} folder {}'.format(x,driver_param[x]))
			else: raise pySpextoolError('Folder {} does not exist; either create or set keyword create_folders to True'.format(driver_param[x]))

# get information from first line of log
	dpc = copy.deepcopy(dp)
	for x in ['INSTRUMENT','UT_DATE','OBSERVER','PROGRAM']:
		driver_param[x] = dpc[x].iloc[0]

# some naming swap outs based on old stuff
	for x in ['TARGET_NAME','TARGET_TYPE']:
		if x in list(dpc.columns): dpc.rename(columns={x:x.split('_')[-1]},inplace=True)
	for k in ['.',',',' ']:
		dpc['NAME'] = [x.replace(k,'_') for x in dpc['NAME']]

# initial setup
	ps.pyspextool_setup(driver_param['INSTRUMENT'])

# backwards compatability for old Log format
	for x in list(dpc.columns):
		if 'SIMBAD' in x: 
			if 'TYPE' in x: dpc = dpc.rename(columns={x: x.replace('SIMBAD_TYPE','LIT_SPT')})
			else: dpc = dpc.rename(columns={x: x.replace('SIMBAD','LIT')})
#			print(x,dpc[x.replace('SIMBAD','LIT')])


# movie files are data cubes and cannot be reduced
	movie = np.array(['.movie.' in str(x) for x in dpc['FILE']])
	if np.sum(movie)>0:
		logger.warning(' Skipping {:.0f} movie files'.format(np.sum(movie)))
		dpc = dpc[~movie].reset_index(drop=True)

# leave out calibration sets without flats or arcs, for logs made before this was checked
	ignoreIncompleteCalibrations(dpc)

# some file name work
	dpc['PREFIX'] = [x.replace('.a.fits','').replace('.b.fits','') for x in dpc['FILE']]
	# n=4
	# if driver_param['INSTRUMENT']=='uspex': n=5
	dpc['FILE_NUMBER'] = [int(x[-setup.state['nint']:]) for x in dpc['PREFIX']]
	dpc['PREFIX'] = [x[:-setup.state['nint']] for x in dpc['PREFIX']]

# set up default prefixes for flats and arcs
	dps = dpc[dpc['NAME']==FLAT_NAME]
	dps.reset_index(inplace=True)
	if len(dps)>0: driver_param['FLAT_FILE_PREFIX'] = dps['PREFIX'].iloc[0]
	else: logger.warning(' Found no flat field frames')
	dps = dpc[dpc['NAME']==ARC_NAME]
	dps.reset_index(inplace=True)
	if len(dps)>0: driver_param['ARC_FILE_PREFIX'] = re.sub(r'^arc_(on|off)$','arc',dps['PREFIX'].iloc[0])
	else: logger.info(' Found no arc frames')
	dps = dpc[dpc['NAME']!=FLAT_NAME]
	dps = dps[dps['NAME']!=ARC_NAME]
	dps.reset_index(inplace=True)
	if len(dps)>0: driver_param['SCIENCE_FILE_PREFIX'] = dps['PREFIX'].iloc[0]
	else: logger.info(' Found no science files')

# write out instructions
	try: f = open(driver_file,'w')
	except: raise pySpextoolError('Cannot write to {}, check file path and permissions'.format(driver_file))
	f.write('# pyspextool batch reduction driver file for {} observations on {}\n'.format(dpc['INSTRUMENT'].iloc[0],dpc['UT_DATE'].iloc[0]))
	f.write('# Code version {}\n'.format(VERSION))
	f.write('# Driver file created on {} by {}\n'.format(datetime.now().strftime("%Y-%m-%d %H:%M:%S"),getpass.getuser()))
	if comment!='': f.write('# {}\n'.format(comment.replace('\n','\n# ')))

# observational information
	f.write('\n# Observational information\n')
	for x in ['INSTRUMENT','UT_DATE','PROGRAM','OBSERVER']:
		f.write('{} = {}\n'.format(x,str(driver_param[x])))

# files & folders
	f.write('\n# Folders and files\n')
	for x in ['DATA_FOLDER','CALS_FOLDER','PROC_FOLDER','QA_FOLDER']:
		f.write('{} = {}\n'.format(x,str(driver_param[x])))
	if str(driver_param['REPAIRED_FILES']) not in ['','None']:
		f.write('# Dead detector columns were repaired in copies of these raw files; the originals are not changed\n')
		f.write('REPAIRED_FILES = {}\n'.format(driver_param['REPAIRED_FILES']))
	if str(driver_param['DROPPED_FILES']) not in ['','None']:
		f.write('# These raw files are not used, because of a partial readout of the frame or of its A-B pair\n')
		f.write('DROPPED_FILES = {}\n'.format(driver_param['DROPPED_FILES']))
	if str(driver_param['SUBTRACTED_ARCS']) not in ['','None']:
		f.write('# These arc frames were made by subtracting the frame with the lamp off from the one with it on\n')
		f.write('SUBTRACTED_ARCS = {}\n'.format(driver_param['SUBTRACTED_ARCS']))
	for x in ['SCIENCE_FILE_PREFIX','SPECTRA_FILE_PREFIX','COMBINED_SPECTRA_FILE_PREFIX','TELLURIC_FILE_PREFIX','CALIBRATED_FILE_PREFIX','MERGED-ORDERS_FILE_PREFIX']:
		f.write('{} = {}\n'.format(x,str(driver_param[x])))

# modes
	srcmodes = list(set(list(dpc['MODE'])))
	for ignm in IGNORE_MODES: srcmodes = [i for i in srcmodes if i != ignm]
	srcmodes.sort()

# cal sets - determine here but print below
# sets in different modes are separate even if their file numbers follow each other
	dpcal = dpc[dpc['TYPE']=='calibration']
	dpcal.reset_index(inplace=True)
	runs = []
	for m in sorted(set(dpcal['MODE'])):
		fnum = np.unique(dpcal.loc[dpcal['MODE']==m,'FILE_NUMBER'])
		for run in np.split(fnum,np.flatnonzero(np.diff(fnum)>1)+1):
			if len(run)>1: runs.append((run[0],run[-1]))
	cal_sets = ','.join(['{:.0f}-{:.0f}'.format(a,b) for a,b in sorted(runs)])

# no cal sets? close it up
	if cal_sets=='':
		if verbose==True: logger.warning(' No calibration files identified; check the observational logs')
		f.close()
		return

# print out cal sets
	f.write('\n# Lamp calibrations\n')
	for x in ['FLAT_FILE_PREFIX','ARC_FILE_PREFIX']:
		f.write('{} = {}\n'.format(x,driver_param[x]))
	f.write('CAL_SETS = {}\n'.format(cal_sets))


# science targets
	dps = dpc[dpc['TYPE']=='target']
	dps.reset_index(inplace=True)
	tnames = list(set(list(dps['NAME'])))
	tnames = [str(x) for x in tnames]
	fnums = []
	for n in tnames:
		dpsel = dps[dps['NAME']==n]
		dpsel.reset_index(inplace=True)
		fnums.append(int(dpsel['FILE_NUMBER'].iloc[0]))
	tnames = [x for _,x in sorted(zip(fnums,tnames))]

# no targets - close it up
	if len(tnames)==0:
		if verbose==True: logger.warning(' No science files identified; you may need to update the observational logs')
		f.close()
		return

# standard sources
	dps = dpc[dpc['TYPE']=='standard']
	dps.reset_index(inplace=True)
	snames = list(set(list(dps['NAME'])))
	snames = [str(x) for x in snames]
	fnums = []
	for n in snames:
		dpsel = dps[dps['NAME']==n]
		dpsel.reset_index(inplace=True)
		fnums.append(int(dpsel['FILE_NUMBER'].iloc[0]))
	snames = [x for _,x in sorted(zip(fnums,snames))]

# no standards? - give a warning
	if len(snames)==0:
		if verbose==True: logger.warning(' No standard sources; you may need to update the observational logs')
		f.close()
		return

# standard sequences - separate by mode
	std_sets_set=[]
	for m in srcmodes:
		dps = dpc[dpc['MODE']==m]
		for n in snames:
			dpx = dps[dps['NAME']==n]
			dpx = dpx[dpx['TYPE']=='standard']
			if len(dpx)>0:
				dpx.reset_index(inplace=True)
				fnum = np.array(dpx['FILE_NUMBER'])
# PROBLEM HERE WHEN THERE IS ONLY 2 STANDARDS - FIGURE OUT A DIFFERENT CONSTRAINT			
				if len(fnum)==2: std_sets_set.append('{:.0f}-{:.0f}'.format(np.min(fnum),np.max(fnum)))
				elif len(fnum)>2:
					calf1 = fnum[np.where(np.abs(fnum-np.roll(fnum,1))>1)]
					calf2 = fnum[np.where(np.abs(fnum-np.roll(fnum,-1))>1)]
					for i in range(len(calf1)): 
						if calf1[i]!=calf2[i]: std_sets_set.append('{:.0f}-{:.0f}'.format(calf1[i],calf2[i]))
				else: pass
#	std_sets_set.sort()
	std_sets_set = [k for _,k in sorted(zip([int(xxx.split('-')[0]) for xxx in std_sets_set],std_sets_set))]
	std_sets = ''
	for k in std_sets_set: std_sets+=','+k
	std_sets = std_sets[1:]

# output all of the standards
	f.write('\n# Standard star observations\n')
	obsd,stdmatch = {},{}
	for k in list(STANDARD_PARAMETERS_REQUIRED.keys()): obsd[k] = []
	for k in ['FILES','MODE','SLIT','NAME','SPT','AIRMASS','MJD','COORDINATE','CALS']: stdmatch[k] = []
	# for st in std_sets_set:
	# 	fnum = std_sets_set.split(',')[0]).split('-')

	for st in std_sets_set:
		dpstd = dpc[dpc['FILE_NUMBER']>=int(st.split('-')[0])]
		dpstd = dpstd[dpstd['FILE_NUMBER']<=int(st.split('-')[-1])]
		if len(dpstd)>1:
			dpstd.reset_index(inplace=True)
# data for driver
			for k in list(STANDARD_PARAMETERS_REQUIRED.keys()): obsd[k].append(STANDARD_PARAMETERS_REQUIRED[k])
			obsd['FILES'][-1] = st
			for k in ['MODE','NAME','SLIT','FIX-MOVE','PREFIX']: 
				if k in list(dpstd.columns): obsd[k][-1] = (dpstd[k].iloc[0]).replace(',','_')
			for k in ['SPT','BMAG','VMAG']: 
				if 'LIT_{}'.format(k) in list(dpstd.columns): obsd[k][-1] = str(dpstd['LIT_{}'.format(k)].iloc[0])
				if obsd[k][-1] =='nan': logger.warning(' Standard {} for mode {} has no {}'.format(n,m,k))
# assign calibrations
			dpcals = dpcal[dpcal['MODE']==obsd['MODE'][-1]]
			if len(dpcals)==0: 
				if verbose==True: logger.warning(' No calibration files associated with mode {}'.format(dpstd['MODE'].iloc[i]))
				cs = cal_sets.split(',')[0]
			else:
				dpcals.reset_index(inplace=True)
				cs = matchCalibrations(dpcals,dpstd)
			obsd['FLAT_FILE'][-1] = 'flat{}.fits'.format(cs)
			obsd['WAVECAL_FILE'][-1] = 'wavecal{}.fits'.format(cs)
# data for standard matching
			stdmatch['CALS'].append(cs)
			for k in ['FILES','MODE','SLIT','NAME','SPT']: stdmatch[k].append(obsd[k][-1])
			for k in ['AIRMASS','MJD']: 
				if k in list(dpstd.columns): stdmatch[k].append(dpstd[k].iloc[0])
				else: 
					if k in list(STANDARD_PARAMETERS_REQUIRED.keys()): stdmatch[k].append(STANDARD_PARAMETERS_REQUIRED[k])
					else: stdmatch[k].append('')
			if 'RA' in list(dpstd.columns) and 'DEC' in list(dpstd.columns):
				stdmatch['COORDINATE'].append(SkyCoord(str(dpstd['RA'].iloc[0]).replace('+','')+' '+str(dpstd['DEC'].iloc[0]),unit=(u.hourangle, u.deg)))
			else: stdmatch['COORDINATE'].append(None)
	dpmatch = pd.DataFrame.from_dict(stdmatch)

# add to driver file
#	for k in list(obsd.keys()): print(k,len(obsd[k]))
	dpstd = pd.DataFrame.from_dict(obsd)
	f.write('#'+dpstd.to_string(index=False)[1:]+'\n')

# 	for m in srcmodes:
# 		dps = dpc[dpc['MODE']==m]
# 		for n in snames:
# 			dpstd = dps[dps['TARGET_NAME']==n]
# 			if len(dpstd)>1:
# 				dpstd.reset_index(inplace=True)
# 				obsd['MODE'].append(str(m))
# 				obsd['NAME'].append(str(n))
# 				obsd['FILES'].append(numberList(np.array(dpstd['FILE_NUMBER'])))
# 				for k in ['KEY','NOD','OPTIONS','PS-EX']: obsd[k].append(STANDARD_PARAMETERS_REQUIRED[k])
# 				for k in ['SLIT','FIX-MOVE','PREFIX']: 
# 					if k in list(dpstd.columns): obsd[k].append(str(dpstd[k].iloc[0]))
# 					else: obsd[k].append(STANDARD_PARAMETERS_REQUIRED[k])
# 				for k in ['SPT','BMAG','VMAG']: 
# 					if str(dpstd['LIT_{}'.format(k)].iloc[0])=='nan': logger.warning(' Standard {} for mode {} has no {}'.format(n,m,k))
# 					obsd[k].append(str(dpstd['LIT_{}'.format(k)].iloc[0]))
# 				# obsd['SLIT'].append(str(dpstd.loc[0,'SLIT']))
# 				# obsd['FIX-MOVE'].append(str(dpstd.loc[0,'FIX-MOVE']))
# 				# obsd['PREFIX'].append(str(dpstd.loc[0,'PREFIX']))

# # assign calibrations
# 				dpcals = dpcal[dpcal['MODE']==m]
# 				dpcals.reset_index(inplace=True)
# 				if len(dpcals)==0: 
# 					if verbose==True: logger.warning(' No calibration files associated with mode {}'.format(dpstd['MODE'].iloc[i]))
# 					cs = cal_sets.split(',')[0]
# 				else:
# 					cnum = np.array(dpcals['FILE_NUMBER'])
# 					cnum1 = cnum[np.where(np.abs(cnum-np.roll(cnum,1))>1)]
# 					cnum2 = cnum[np.where(np.abs(cnum-np.roll(cnum,-1))>1)]
# 					ical = np.argmin(np.abs(cnum1-np.median(dpstd['FILE_NUMBER'])))
# 					cs = '{:.0f}-{:.0f}'.format(cnum1[ical],cnum2[ical])
# 				obsd['FLAT_FILE'].append('flat{}.fits'.format(cs))
# 				obsd['WAVECAL_FILE'].append('wavecal{}.fits'.format(cs))
#	for k in list(obsd.keys()): print(k,len(obsd[k]))


# output all of the targets
	f.write('\n# Science observations\n')
#	f.write('\n#\tMode\tType\tNod\tName\tPrefix\tFiles\tFlat\tWavecal\tStd Name\tStd Files\tDiff Airmass\tOptions (key=value)\n#\n'.zfill(len(OBSERVATION_PARAMETERS_REQUIRED['KEY'])))

	obsd = {}
	matchtext = '\n# Target-Standard matching\n#\n' # optional text to report target-std match

	for k in list(TARGET_PARAMETERS_REQUIRED.keys()): obsd[k] = []
	for m in srcmodes:
		dps = dpc[dpc['MODE']==m]
		# dpstds = dps[dps['TARGET_TYPE']=='standard']
		# dpstds.reset_index(inplace=True)
		for n in tnames:
			dpsrc = dps[dps['NAME']==n]
			dpsrc = dpsrc[dpsrc['TYPE']=='target']
			if len(dpsrc)>0:
				dpsrc.reset_index(inplace=True)
				obsd['MODE'].append(str(m))
				obsd['NAME'].append(str(n).replace(',','_'))
				obsd['FILES'].append(numberList(np.array(dpsrc['FILE_NUMBER'])))
				for k in ['KEY','NOD','OPTIONS','PS-EX']: obsd[k].append(TARGET_PARAMETERS_REQUIRED[k])
				for k in ['SLIT','FIX-MOVE','PREFIX']: 
					if k in list(dpsrc.columns): obsd[k].append(str(dpsrc[k].iloc[0]))
					else: obsd[k].append(TARGET_PARAMETERS_REQUIRED[k])
				# obsd['FIX-MOVE'].append(str(dpsrc.loc[0,'FIX-MOVE']))
				# obsd['PREFIX'].append(str(dpsrc.loc[0,'PREFIX']))

# assign flux stds based on closest in airmass (0.2), time (2 hr) and position (10 degree) for first std in set
# first check if any standards with this mode 
				dpstdx = dpmatch[dpmatch['MODE']==dpsrc['MODE'].iloc[0]]
				if len(dpstdx)==0: 
					logger.warning(' No flux standard files associated with mode {}'.format(dpsrc['MODE'].iloc[0]))
					obsd['STD_NAME'].append('UNKNOWN')
					obsd['STD_SPT'].append('UNKNOWN')
					obsd['STD_FILES'].append('UNKNOWN')
					stdcal = ''
#					obsd['DIFF_AIRMASS'].append(0.)
				else:
					dpstdx.reset_index(inplace=True)
					src_coord = SkyCoord(dpsrc['RA'].iloc[0]+' '+dpsrc['DEC'].iloc[0],unit=(u.hourangle, u.deg))
					for k in list(MATCH_STATS.keys()):
						if k=='SEPARATION': 
							dpstdx['DELTA_{}'.format(k)] = [src_coord.separation(iii).to(u.degree).value/MATCH_STATS[k]['scale'] for iii in dpstdx['COORDINATE']]
						else: 
							src_val = np.nanmedian(np.array([float(iii) for iii in dpsrc[k]]))
							dpstdx['DELTA_{}'.format(k)] = [np.abs(float(iii)-src_val)/MATCH_STATS[k]['scale'] for iii in dpstdx[k]]
					dpstdx['MATCH_STAT'] = dpstdx['DELTA_AIRMASS']+dpstdx['DELTA_MJD']+dpstdx['DELTA_SEPARATION']
					matchref = np.argmin(dpstdx['MATCH_STAT'])
#					print(dpstdx,matchref)
					for k in ['FILES','NAME','SPT']:
						obsd['STD_{}'.format(k)].append(dpstdx[k].iloc[matchref])
					stdcal = dpstdx['CALS'].iloc[matchref]
# SOME WARNINGS
					for k in list(MATCH_STATS.keys()):
						if dpstdx['DELTA_{}'.format(k)].iloc[matchref]>MATCH_STATS[k]['limit']/MATCH_STATS[k]['scale']: 
							logger.warning(' Best standard match {} to {} has a {} difference {:.2f} greater than {:.2f}'.format(obsd['STD_NAME'][-1],obsd['NAME'][-1],k,dpstdx['DELTA_{}'.format(k)].iloc[matchref]*MATCH_STATS[k]['scale'],MATCH_STATS[k]['limit']))
					if dpstdx['SLIT'].iloc[matchref]!=obsd['SLIT'][-1]:
							logger.warning(' Best standard match {} has slit of {}, different from {} slit of {}'.format(obsd['STD_NAME'][-1],dpstdx['SLIT'].iloc[matchref],obsd['NAME'][-1],obsd['SLIT'][-1]))
					matchtext+='# {} {} ({}) -> {} ({}): dz={:.2f}, separation={:.1f} deg, dtime={:.1f} hr\n'.format(\
						obsd['MODE'][-1],obsd['NAME'][-1],obsd['FILES'][-1],obsd['STD_NAME'][-1],obsd['STD_FILES'][-1],dpstdx['DELTA_AIRMASS'].iloc[matchref]*MATCH_STATS['AIRMASS']['scale'],dpstdx['DELTA_SEPARATION'].iloc[matchref]*MATCH_STATS['SEPARATION']['scale'],dpstdx['DELTA_MJD'].iloc[matchref]*MATCH_STATS['MJD']['scale']*24.)

# assign calibrations; use those of the standard if possible
				dpcals = dpcal[dpcal['MODE']==m]
				dpcals.reset_index(inplace=True)
				if len(dpcals)==0: 
					if verbose==True: logger.warning(' No calibration files associated with mode {}'.format(dpsrc['MODE'].iloc[0]))
					cs = cal_sets.split(',')[0]
				else:
					cs = matchCalibrations(dpcals,dpsrc,prefer=stdcal)
				obsd['FLAT_FILE'].append('flat{}.fits'.format(cs))
				obsd['WAVECAL_FILE'].append('wavecal{}.fits'.format(cs))

					# fn = sfnum[np.argmin(diff)]
					# ssets = std_sets.split(',')
					# sfnum = [int(x.split('-')[0]) for x in ssets]
					# diff = []
					# for fn in sfnum:
					# 	dpstdx = dpstds[dpstds['FILE_NUMBER']==int(fn)]
					# 	if len(dpstdx)>0:
					# 		dpstdx.reset_index(inplace=True)
					# 		diff.append(\
					# 			np.abs(float(dpstdx['AIRMASS'].iloc[0])-np.nanmedian(am))/0.2+\
					# 			np.abs(float(dpstdx['MJD'].iloc[0])-np.nanmedian(mjd))*12.+\
					# 			src_coord.separation(SkyCoord(str(dpstdx['RA'].iloc[0]).replace('+','')+' '+str(dpstdx['DEC'].iloc[0]),unit=(u.hourangle, u.deg))).to(u.degree).value/10.)
					# 	else: diff.append(1.e9)
					# fn = sfnum[np.argmin(diff)]
					# w = [x.split('-')[0]==str(fn) for x in ssets]
					# ssets = np.array(ssets)
					# if len(ssets[w])==0:
					# 	logger.warning(' Problem matching standard in file {:.0f} to standard sets {}\nCheck your log'.format(fn,std_sets))
					# 	obsd['STD_FILES'].append(ssets[0])
					# 	dpstdx = dpstds[dpstds['FILE_NUMBER']==int(stdf1[0])]
					# else: 
					# 	obsd['STD_FILES'].append(ssets[w][0])
					# 	dpstdx = dpstds[dpstds['FILE_NUMBER']==int(fn)]
					# dpstdx.reset_index(inplace=True)
					# obsd['STD_NAME'].append(dpstdx['TARGET_NAME'].iloc[0])
					# obsd['STD_SPT'].append(dpstdx['LIT_SPT'].iloc[0])


#OLD OLD
					# fnum = np.array(dpstds['FILE_NUMBER'])
					# calf1 = fnum[np.where(np.abs(fnum-np.roll(fnum,1))>1)]
					# ssets = np.array(std_sets.split(','))
					# fnum = np.array(dpstds['FILE_NUMBER'])
					# stdf1 = np.array(fnum[np.where(np.abs(fnum-np.roll(fnum,1))>1)])
					# if len(stdf1)==0: stdf1 = [fnum[0]]
	#				print(stdf1)
	#				calf2 = fnum[np.where(np.abs(fnum-np.roll(fnum,-1))>1)]
					# 
					# stdf1 = [x.split('-')[0] for x in ssets]
					# diff = []
					# for fn in stdf1:
					# 	dpstdx = dpstds[dpstds['FILE_NUMBER']==int(fn)]
					# 	dpstdx.reset_index(inplace=True)
					# 	diff.append(\
					# 		np.abs(float(dpstdx.loc[0,'AIRMASS'])-np.nanmedian(am))/0.2+\
					# 		np.abs(float(dpstdx.loc[0,'MJD'])-np.nanmedian(mjd))*12.+\
					# 		src_coord.separation(SkyCoord(str(dpstdx.loc[0,'RA']).replace('+','')+' '+str(dpstdx.loc[0,'DEC']),unit=(u.hourangle, u.deg))).to(u.degree).value/10.)
					# fn = stdf1[np.argmin(diff)]
					# w = [x.split('-')[0]==str(fn) for x in ssets]

#					obsd['DIFF_AIRMASS'].append('{:.2f}'.format(float(dpstdx.loc[0,'AIRMASS'])-np.nanmedian(am)))
	# 					dpstdx = dpstds[dpstds['FILE_NUMBER']==int(fn)]
	# 					dpstdx.reset_index(inplace=True)
	# 	#				print(len(dpstdx))
	# 					tname = str(dpstdx.loc[0,'TARGET_NAME'])
	# 	#				print(ss,tname)
	# 	# temporary fix while sorting out why this doesn't work in testing				
	# 					if 'SIMBAD_TYPE' in list(dpstds.keys()): tspt =  str(dpstdx.loc[0,'SIMBAD_TYPE'])
	# 					else: tspt = 'UNK'
	# 					if tspt=='nan': print('\n** WARNING **: Standard {} is missing a spectral type'.format(tname))
	# 					if 'SIMBAD_BMAG' in list(dpstds.keys()): tbmag = str(dpstdx.loc[0,'SIMBAD_BMAG'])
	# 					else: tbmag = 0.
	# 					if tbmag=='nan': print('\n** WARNING **: Standard {} is missing a B magnitude'.format(tname))
	# 					if 'SIMBAD_VMAG' in list(dpstds.keys()): tvmag = str(dpstdx.loc[0,'SIMBAD_VMAG'])
	# 					else: tvmag = 0.
	# 					if tvmag=='nan': print('\n** WARNING **: Standard {} is missing a V magnitude'.format(tname))
	# 					line+='\t{}\t{}\t{}\t{}\t{}\t{}\t{}\tflat{}.fits\twavecal{}.fits'.format(OBSERVATION_PARAMETERS_REQUIRED['STD_REDUCTION_MODE'],tname,tspt,tbmag,tvmag,str(dpstdx.loc[0,'PREFIX']),ss,cs,cs)
	# #				print(line)
	dp = pd.DataFrame.from_dict(obsd)
	f.write('#\b'+dp.to_string(index=False)[1:]+'\n')
	f.write(matchtext+'#\n')

# all other options
		# if len(extraction_options)>0:
		# 	for k in list(extraction_options.keys()): line+='\t{}={}'.format(k,extraction_options[k])

# space for notes
	f.write('\n# Reduction Notes\n')
	for i in range(5): f.write('# \n')

# done!
	f.close()

# report out location
	if verbose==True: 
		logger.info(' Batch instructions written to {}'.format(driver_file))

# if check=True, read back in and return parameters
	if check==True:
		return readDriver(driver_file,verbose=verbose)

	return






###################################
###### COMBINED SOURCE SETS #######
###################################

def combinedSets(parameters):
	'''
	Purpose
	-------
	Finds sources that are split into more than one set of files in the driver, for example to match each set to the 
	standard closest in time and airmass. Sets are grouped if they have the same name, mode, slit, type (fixed or 
	moving) and number of apertures. A set with the option combine_sets=False is left out.

	Parameters
	----------
	parameters : dict
		output of readDriver()

	Outputs
	-------
	list of dictionaries, one per source, with keywords
		NAME, MODE, SLIT, FIX-MOVE : from the driver
		INDEX : positions of the sets in parameters['TARGETS']
		SETS : first and last file number of each set, e.g. ['42-53','78-95']
		FILES : list of all of the file numbers
		SUFFIX : first and last of all of the file numbers, e.g. '42-95'
	'''
	targets = parameters['TARGETS']
	groups = {}
	for i in range(len(targets['FILES'])):
		if 'COMBINE_SETS' in list(targets.keys()) and targets['COMBINE_SETS'][i]==False: continue
# sets with different numbers of apertures cannot be combined
		naps = targets['NAPS'][i] if 'NAPS' in list(targets.keys()) else 1
		if naps>1 and str(targets['NOD'][i]).upper()=='A-B': naps = naps//2
		groups.setdefault(tuple([str(targets[k][i]) for k in ['NAME','MODE','SLIT','FIX-MOVE']]+[naps]),[]).append(i)
	output = []
	for key,index in groups.items():
		if len(index)<2: continue
		fnums = [extract_filestring(str(targets['FILES'][i]),'index') for i in index]
		group = dict(zip(['NAME','MODE','SLIT','FIX-MOVE'],key))
		group['INDEX'] = index
		group['SETS'] = ['{}-{}'.format(f[0],f[-1]) for f in fnums]
		group['FILES'] = sorted(set([n for f in fnums for n in f]))
		group['SUFFIX'] = '{}-{}'.format(group['FILES'][0],group['FILES'][-1])
		if group['SUFFIX'] in group['SETS']:
			logger.warning(' Combined file for {} would have the same name as set {}; not combined'.format(group['NAME'],group['SUFFIX']))
			continue
		output.append(group)
	return output


def checkSignal(files,limit=SIGNAL_LIMIT):
	'''
	Purpose
	-------
	Compares the signal in the extracted spectra of one source, and warns if some are much fainter than the others. This 
	finds images where the source was not in the slit, for example when one of the two beams missed it.

	Parameters
	----------
	files : list
		full paths of the spectra files

	limit : float
		files with less than this fraction of the upper quartile of the signal are listed

	Outputs
	-------
	list of the faint files
	'''
	signal = []
	for f in files:
		sp,info = read_spectra_fits(f)
		signal.append(np.nanmax([np.nanmedian(x[1]) for x in sp]))
	signal = np.array(signal)
	if len(signal)<2: return []
	faint = [os.path.basename(f) for f,x in zip(files,signal) if not x>=limit*np.nanpercentile(signal,75)]
	if len(faint)>0: logger.warning(' Little or no signal in {} compared to the other spectra of this source; check that it was in the slit, and leave these pairs out of the driver if not'.format(', '.join(faint)))
	return faint


def writeCSV(file,spectra,info):
	'''
	Purpose
	-------
	Writes the first order of each aperture to a csv file. The first aperture is saved with the name of the fits file, and the 
	others with -ap2, -ap3, etc. added to the name.

	Parameters
	----------
	file : str
		full path of the fits file

	spectra, info : ndarray, dict
		outputs of read_spectra_fits()

	Outputs
	-------
	None
	'''
	for k in range(int(info['napertures'])):
		suffix = '' if k==0 else '-ap{}'.format(k+1)
		np.savetxt(file.replace('.fits',suffix+'.csv'),spectra[k][:3].transpose(),header='wave,flux,unc',delimiter=',')
	return


def combineSets(group,parameters):
	'''
	Purpose
	-------
	Combines the individual calibrated spectra of all sets of a source, after the telluric and flux correction, and merges
	the orders if there is more than one. The files are named like those of one set, with the first and last file 
	number of all sets, e.g. calspec42-95.fits, merged-orders42-95.fits, and a copy with the source name.

	Parameters
	----------
	group : dict
		one of the outputs of combinedSets()

	parameters : dict
		output of readDriver()

	Outputs
	-------
	None
	'''
	proc = parameters['PROC_FOLDER']
	indexinfo = {'nint': setup.state['nint'], 'prefix': parameters['CALIBRATED_FILE_PREFIX'], 'suffix': '', 'extension': '.fits'}
	files = [f for f in make_full_path(proc,group['FILES'],indexinfo=indexinfo,exist=False) if os.path.exists(f)]
	present = [i for i in group['INDEX'] if len([f for f in make_full_path(proc,extract_filestring(str(parameters['TARGETS']['FILES'][i]),'index'),indexinfo=indexinfo,exist=False) if f in files])>0]
	if len(present)<len(group['INDEX']):
		logger.warning(' Individual calibrated spectra found for {} of {} sets of {}; not combined'.format(len(present),len(group['INDEX']),group['NAME']))
		return
	remake = lambda out,inp: parameters['OVERWRITE']==True or os.path.exists(out)==False or os.path.getmtime(out)<max([os.path.getmtime(f) for f in inp])

# combine
	calname = '{}{}'.format(parameters['CALIBRATED_FILE_PREFIX'],group['SUFFIX'])
	calfile = os.path.join(proc,calname+'.fits')
	orders = [read_spectra_fits(f)[1]['orders'] for f in files]
	common = sorted(set(orders[0]).intersection(*orders))
	if remake(calfile,files)==True:
		if len(common)==0:
			logger.warning(' The sets of {} have no order in common; not combined'.format(group['NAME']))
			return
# scale using the order chosen for the first set, or the middle one of those in all files
		scale = pd.to_numeric(parameters['TARGETS']['SCALE_ORDER'][group['INDEX'][0]],errors='coerce') if 'SCALE_ORDER' in list(parameters['TARGETS'].keys()) else None
		scale = int(scale) if scale in common else int(common[len(common)//2])
		if parameters['VERBOSE']==True: logger.info(' Combining {} calibrated spectra from {} sets of {}'.format(len(files),len(group['INDEX']),group['NAME']))
		ps.combine.combine(', '.join([os.path.basename(f) for f in files]),calname,scale_spectra=True,scale_order=scale,qa_write=True,verbose=parameters['VERBOSE'])
	elif parameters['VERBOSE']==True: logger.info(' {}.fits already created, skipping (use --overwrite option to remake)'.format(calname))
	products = [(calfile,'')]

# merge orders
	if max([len(o) for o in orders])>1:
		mername = '{}{}'.format(parameters['MERGED-ORDERS_FILE_PREFIX'],group['SUFFIX'])
		merfile = os.path.join(proc,mername+'.fits')
		if remake(merfile,[calfile])==True: ps.merge.merge(calname+'.fits',mername,qa_show=False,qa_write=True,verbose=parameters['VERBOSE'])
		products.append((merfile,'-'+parameters['MERGED-ORDERS_FILE_SUFFIX']))

# copies with the source name
	name = group['NAME']
	for k in [' ','_','/']: name=name.replace(k,'-')
	for k in [',',':',';','.','#']: name=name.replace(k,'')
	for infile,suffix in products:
		outname = '{}-{}_{}_{}_{}_{}{}'.format(parameters['INSTRUMENT'],group['MODE'].lower(),name,formatDate(parameters['UT_DATE']),parameters['PROGRAM'],group['SUFFIX'],suffix)
		outfile = os.path.join(proc,outname+'.fits')
		if remake(outfile,[infile])==False: continue
		shutil.copyfile(infile,outfile)
		sp,info = read_spectra_fits(outfile)
		writeCSV(outfile,sp,info)
		plot_spectra(infile,ytype='flux and uncertainty',title=outname,output_fullpath=os.path.join(parameters['QA_FOLDER'],outname+parameters['PLOT_TYPE']))
		if parameters['VERBOSE']==True: logger.info(' Wrote combined spectrum {}.fits'.format(outname))
	return


#############################
###### BATCH REDUCTION ######
#############################

def extractionSteps(spar,parameters):
	'''
	Purpose
	-------
	Lists the images to extract one at a time for one set in the driver.

	Parameters
	----------
	spar : dict
		parameters of the set, including NOD, PREFIX, FILES and SKY

	parameters : dict
		output of readDriver()

	Outputs
	-------
	list of (file numbers, files, outputfiles_info), where the last two are inputs for extract(). In A-B mode each step 
	is a pair of images; in A mode one image; in A-SKY mode one image and its sky image. The sky image is the one given by 
	the SKY option; without it, FILES must alternate between source and sky images.
	'''
	fnums = extract_filestring(str(spar['FILES']),'index')
	mode = str(spar['NOD']).upper()
	sky = pd.to_numeric(spar['SKY'],errors='coerce') if 'SKY' in list(spar.keys()) and spar['SKY'] is not None else np.nan
	nim = 1 if mode=='A' or (mode=='A-SKY' and np.isfinite(sky)) else 2
	if len(fnums)%nim!=0: raise pySpextoolError('Odd number of files ({}) for {} in {} mode; fix FILES in the driver'.format(spar['FILES'],spar['NAME'],mode))
	groups = [fnums[i:i+nim] for i in range(0,len(fnums),nim)]
	if mode!='A-SKY': return [(g,[spar['PREFIX'],','.join([str(n) for n in g])],parameters['SPECTRA_FILE_PREFIX']) for g in groups]

# sky images may have another prefix, so use full file names
	def rawfile(num):
		num = str(int(num)).zfill(setup.state['nint'])
		names = sorted([os.path.basename(f) for f in glob.glob(os.path.join(parameters['DATA_FOLDER'],'*{}.[ab].fits'.format(num)))])
		same = [f for f in names if f[:-len(num+'.a.fits')]==spar['PREFIX']]
		if len(same)==1: return same[0]
# a prefix can end in a digit, so only leave those out for other prefixes
		names = [f for f in names if not f[:-len(num+'.a.fits')][-1:].isdigit()]
		if len(names)!=1: raise pySpextoolError('Found {} raw files with number {} for {}'.format(len(names),num,spar['NAME']))
		return names[0]
	steps = []
	for g in groups:
		if len(g)==1: g = [g[0],int(sky)]
		output = ['{}{}'.format(parameters['SPECTRA_FILE_PREFIX'],str(n).zfill(setup.state['nint'])) for n in g]
		steps.append((g,','.join([rawfile(n) for n in g]),','.join(output)))
	return steps


## CURRENT PROJECT:
## run make QA page after each source
## generate all the subtracted images first, then all the extractions

def batchReduce(
	parameters:dict,
	verbose:bool=ERROR_CHECKING):
	'''
	THIS FUNCTION AND DOCSTRING NEED TO BE UPDATED
	Purpose
	-------
	Primary script for conducting a batch reduction of a data folder

	Parameters
	----------
	parameters : dict
		the dicttionary output of readDriver()

	verbose : bool, default=ERROR_CHECKING
		set to True to return verbose output

	Outputs
	-------
	If check==True, returns dictionary of batch reduction parameters (output of readDriver)
	otherwise returns nothing; in either case, writes contents to file specified by driver_file


	Example
	-------
	(1) Create from processFolder output:

	>>> from pyspextool.batch import batch
	>>> dpath = '/Users/adam/projects/spex_archive/testing/spex-prism/data/'
	>>> driver_file = '/Users/adam/projects/spex_archive/testing/spex-prism/proc/driver.txt'
	>>> dp = batch.processFolder(dpath,verbose=False)
	>>> pars = batch.writeDriver(dp,driver_file=driver_file,data_folder=dpath,create_folders=True,check=True,verbose=True)
			
			Created CALS_FOLDER folder /Users/adam/projects/spex_archive/testing/spex-prism/cals/
			Created PROC_FOLDER folder /Users/adam/projects/spex_archive/testing/spex-prism/proc/
			Created QA_FOLDER folder /Users/adam/projects/spex_archive/testing/spex-prism/qa/

			Batch instructions written to /Users/adam/projects/spex_archive/testing/spex-prism/proc/driver.txt, please this check over before proceeding

			Driver parameters:
			ARC_FILE_PREFIX: arc
			CALIBRATED_FILE_PREFIX: calspec
			CALS_FOLDER: /Users/adam/projects/spex_archive/testing/spex-prism/cals
			CAL_SETS: 15-20
			...

	(2) Create from previously created log file:
	>>> from pyspextool.batch import batch
	>>> import pandas
	>>> dpath = '/Users/adam/projects/spex_archive/testing/spex-prism/data/'
	>>> log_file = '/Users/adam/projects/spex_archive/testing/spex-prism/proc/logs.csv'
	>>> driver_file = '/Users/adam/projects/spex_archive/testing/spex-prism/proc/driver.txt'
	>>> dp = pandas.read_csv(log_file,sep=',')
	>>> pars = batch.writeDriver(dp,driver_file=driver_file,data_folder=dpath,create_folders=True, check=True, verbose=True)

			Batch instructions written to /Users/adam/projects/spex_archive/testing/spex-prism/proc/driver.txt, please this check over before proceeding

			Driver parameters:
			ARC_FILE_PREFIX: arc
			CALIBRATED_FILE_PREFIX: calspec
			CALS_FOLDER: /Users/adam/projects/spex_archive/testing/spex-prism/cals
			CAL_SETS: 15-20
			...
		
	Dependencies
	------------
	copy
	numpy
	os.path
	pandas
	readDriver()
	'''

############
## SET UP ##	
############

# default parameters
	if 'VERBOSE' not in list(parameters.keys()): parameters['VERBOSE']=verbose
	parameters['VERBOSE'] = (parameters['VERBOSE'] or verbose)
# backwards compatability
	if 'QA_CONTINUOUS' not in list(parameters.keys()): parameters['QA_CONTINUOUS'] = True
	if 'DRIVER_FILE' not in list(parameters.keys()) or 'LOG_FILE' not in list(parameters.keys()): parameters['QA_CONTINUOUS'] = False
# batch parameters
	for k in list(BATCH_PARAMETERS.keys()):
		if k not in list(parameters.keys()): parameters[k] = BATCH_PARAMETERS[k]

# set up instrument
	ps.pyspextool_setup(
		parameters['INSTRUMENT'],
		raw_path=parameters['DATA_FOLDER'],
		cal_path=parameters['CALS_FOLDER'],
		proc_path=parameters['PROC_FOLDER'],
		qa_path=parameters['QA_FOLDER'],
		qa_extension=parameters['PLOT_TYPE'],
		qa_show=False,
		qa_showblock=False,
		qa_write=True,
		verbose=parameters['VERBOSE'])

# make sure qa image and spectra folders are in place
	for x in ['QA_IMAGE_FOLDER','QA_SPECTRA_FOLDER']:
		if os.path.exists(os.path.join(parameters['QA_FOLDER'],parameters[x]))==False:
			os.mkdir(os.path.join(parameters['QA_FOLDER'],parameters[x]))

# make initial qa page
	if parameters['QA_CONTINUOUS']==True: 
		qa.makeQApage(parameters['DRIVER_FILE'],log_file=parameters['LOG_FILE'],verbose=parameters['VERBOSE'])
#		if parameters['VERBOSE']==True: logger.info(' Set up initial QA page')

##################
## CALIBRATIONS ##	
##################

# reduce all calibrations
	cal_sets = parameters['CAL_SETS'].split(',')
	dropped = [] if str(parameters['DROPPED_FILES']) in ['','None'] else extract_filestring(str(parameters['DROPPED_FILES']),'index')
	isdropped = lambda x: int(re.search(r'(\d{{{}}})\.[ab]\.fits$'.format(setup.state['nint']),x).group(1)) in dropped
	if parameters['CALIBRATIONS']==True:
		for cs in cal_sets:
# flats
			indexinfo = {'nint': setup.state['nint'], 'prefix': parameters['FLAT_FILE_PREFIX'],\
				'suffix': '.a', 'extension': '.fits'}
			temp_files = make_full_path(parameters['DATA_FOLDER'],cs, indexinfo=indexinfo,exist=False)
			indexinfo = {'nint': setup.state['nint'], 'prefix': parameters['FLAT_FILE_PREFIX'],\
				'suffix': '.b', 'extension': '.fits'}
			temp_files.extend(make_full_path(parameters['DATA_FOLDER'],cs, indexinfo=indexinfo,exist=False))
			temp_files = list(filter(lambda x: os.path.exists(x),temp_files))
			input_files = [x for x in temp_files if parameters['FLAT_FILE_PREFIX'] in x and isdropped(x)==False]
			if len(input_files)==0: raise pySpextoolError('Cannot find any of the flat files {}'.format(temp_files))
			fnum = [int(os.path.basename(f).replace(parameters['FLAT_FILE_PREFIX'],'').replace('.a.fits','').replace('.b.fits','')) for f in input_files]
			fstr = '{}'.format(numberList(fnum))

# if not present or overwrite, make the file
			if os.path.exists(os.path.join(parameters['CALS_FOLDER'],'flat{}.fits'.format(cs)))==False or parameters['OVERWRITE']==True:
				ps.extract.make_flat([parameters['FLAT_FILE_PREFIX'],fstr],'flat{}'.format(cs),qa_write=True)
			else:
				if parameters['VERBOSE']==True: logger.info(' flat{}.fits already created, skipping (use --overwrite option to remake)'.format(cs))

# wavecal
			indexinfo = {'nint': setup.state['nint'], 'prefix': parameters['ARC_FILE_PREFIX'],\
				'suffix': '.a', 'extension': '.fits'}
			temp_files = make_full_path(parameters['DATA_FOLDER'],cs, indexinfo=indexinfo,exist=False)
			indexinfo = {'nint': setup.state['nint'], 'prefix': parameters['ARC_FILE_PREFIX'],\
				'suffix': '.b', 'extension': '.fits'}
			temp_files.extend(make_full_path(parameters['DATA_FOLDER'],cs, indexinfo=indexinfo,exist=False))
			temp_files = list(filter(lambda x: os.path.exists(x),temp_files))
			input_files = [x for x in temp_files if parameters['ARC_FILE_PREFIX'] in x and isdropped(x)==False]
			if len(input_files)==0: raise pySpextoolError('Cannot find any of the arc files {}'.format(temp_files))
# if there are arc frames with the background subtracted, use only these
			diff_files = [f for f in input_files if fits.getheader(f,ignore_missing_end=True).get('ARCDIFF',False)==True]
			if len(diff_files)>0: input_files = diff_files
			fnum = [int(os.path.basename(f).replace(parameters['ARC_FILE_PREFIX'],'').replace('.a.fits','').replace('.b.fits','')) for f in input_files]
			fstr = '{}'.format(numberList(fnum))

# if not present or overwrite, make the file
			if os.path.exists(os.path.join(parameters['CALS_FOLDER'],'wavecal{}.fits'.format(cs)))==False or parameters['OVERWRITE']==True:

# For LXD we need to set sky files to one of the source sequences
# NOTE: THIS IS NOT THE BEST WAY TO DO THIS
				finfo = read_flat_fits(os.path.join(parameters['CALS_FOLDER'],'flat{}.fits'.format(cs)))
#				print(finfo)
				finfo['mode'] = finfo['mode'].replace('Long','L')
				if 'LXD' in finfo['mode']:
					if finfo['mode'] in parameters['TARGETS']['MODE']:
						key = parameters['TARGETS']['MODE'].index(finfo['mode'])
					# scikeys = list(filter(lambda x: TARGET_PARAMETERS_REQUIRED['KEY'] in x,list(parameters.keys())))
					# pkeys = list(filter(lambda x: parameters[x]['MODE']==finfo['mode'],scikeys))
						sky_files = [parameters['TARGETS']['PREFIX'][key], parameters['TARGETS']['FILES'][key]]
# in A-SKY mode the source can hide the sky lines, so use the sky images
						if str(parameters['TARGETS']['NOD'][key]).upper()=='A-SKY':
							sky_files = []
							for i in range(len(parameters['TARGETS']['MODE'])):
								spar = {k: parameters['TARGETS'][k][i] for k in list(parameters['TARGETS'].keys())}
								if spar['MODE']==finfo['mode'] and str(spar['NOD']).upper()=='A-SKY':
									sky_files.extend([str(st[1]).split(',')[1] for st in extractionSteps(spar,parameters)])
							sky_files = ','.join(sorted(set(sky_files)))
					# else:
					# 	print(finfo['mode'],parameters['TARGETS']['MODE'])
					# 	raise
#					print([parameters['ARC_FILE_PREFIX'],fstr],sky_files)
						ps.extract.make_wavecal([parameters['ARC_FILE_PREFIX'],fstr],'flat{}.fits'.format(cs),'wavecal{}'.format(cs),sky_files=sky_files,ignore_saturation_warning=True,qa_write=True)
					else: pySpextoolError(' LXD calibration error: cannot find any files with mode {} among target modes {}'.format(finfo['mode'],parameters['TARGETS']['MODE']))
				else:
					ps.extract.make_wavecal([parameters['ARC_FILE_PREFIX'],fstr],'flat{}.fits'.format(cs),'wavecal{}'.format(cs),qa_write=True)
			else:
				if parameters['VERBOSE']==True: logger.info(' wavecal{}.fits already created, skipping (use --overwrite option to remake)'.format(cs))


# make post-cal qa page
	if parameters['QA_CONTINUOUS']==True: 
		qa.makeQApage(parameters['DRIVER_FILE'],log_file=parameters['LOG_FILE'],cals_only=True,verbose=parameters['VERBOSE'])
		if parameters['VERBOSE']==True: logger.info(' QA page update with calibrations')



# TO DO - CHANGE THE ORDER OF THIS:
#  - DO ALL SOURCES:
#	- COMBINE --> MAKE QA PAGE
#	- CORRECT --> MAKE QA PAGE
#	- MERGE --> MAKE QA PAGE


###################
## PROFILE CHECK ##	
###################


# PRE-EXTRACT all standards and targets if we are doing QA checks throughout
	files = glob.glob(os.path.join(parameters['QA_FOLDER'],parameters['QA_IMAGE_FOLDER'],'*_profiles{}'.format(parameters['PLOT_TYPE'])))
	if len(files)==0 and parameters['PROFILE-CHECK']==True: 
		if verbose==True: logger.info(' Conducting initial profile check')
		reqkeys = {'STANDARDS': STANDARD_PARAMETERS_REQUIRED,'TARGETS': TARGET_PARAMETERS_REQUIRED}
		indexinfo_out = {'nint': setup.state['nint'], 'prefix': parameters['SPECTRA_FILE_PREFIX'], 'suffix': '', 'extension': '.fits'}
		for x in ['STANDARDS','TARGETS']:
			if x in list(parameters.keys()):
				if len(parameters[x]['FILES'])==0: logger.warning('No {} files to reduce'.format((x.lower())[-1]))
				for i,fset in enumerate(parameters[x]['FILES']):
					spar = {}
					for k in list(parameters[x].keys()): spar[k] = parameters[x][k][i]
					for k in list(reqkeys.keys()):
						if k not in list(spar.keys()): spar[k] = reqkeys[k]
					for k in list(EXTRACTION_PARAMETERS_OPTIONAL.keys()):
						if k not in list(spar.keys()): spar[k] = EXTRACTION_PARAMETERS_OPTIONAL[k]['default']
# some variants
					if spar['NOD'] not in ['A-B']: 
						if spar['APERTURE_METHOD']=='psAminB': spar['APERTURE_METHOD'] = 'auto'
					if spar['APERTURE_METHOD'] in ['auto','psAminB']: aperture_find = [spar['APERTURE_METHOD'],spar['NAPS']]
					else: aperture_find = [spar['APERTURE_METHOD'],spar['APERTURE_POSITIONS']]

# loop through each pair of images
					for fpair,infiles,outinfo in extractionSteps(spar,parameters):
						ofiles = make_full_path(parameters['PROC_FOLDER'], fpair, indexinfo=indexinfo_out,exist=False)
# check if first file of pair is present - skip if not overwriting
						if os.path.exists(ofiles[0])==True:
							if parameters['VERBOSE']==True: logger.info(' {} already created; skipping pair {}-{} (use --overwrite option to reextract)'.format(os.path.basename(ofiles[0]),fpair[0],fpair[-1]))
						else:
							if parameters['VERBOSE']==True: logger.info('\nMeasuring profiles for files {}'.format(','.join([str(n) for n in fpair])))

# subtraction and aperture trace only
							ps.extract.extract(
								reduction_mode=spar['NOD'],
								files=infiles, # do just a pair
								flat_fullname=spar['FLAT_FILE'],
								wavecal_fullname=spar['WAVECAL_FILE'],
								outputfiles_info=outinfo,
								identifyapertures_info=aperture_find,
								aperture_radii=spar['APERTURE'],
								correct_nonlinearity=True, # default, may not to make variable
#								detector_info={'correct_bias':True},
								flat_field=True, # default, may not to make variable
								noextract=True,
								qa_write=True,
								verbose=parameters['VERBOSE'])						


			else: logger.warning(' Did not find the {} dictionary in driver parameters - no {} to extract?'.format(x,x.lower()))

# update qa page
		if parameters['QA_CONTINUOUS']==True: 
			qa.makeQApage(parameters['DRIVER_FILE'],log_file=parameters['LOG_FILE'],verbose=parameters['VERBOSE'])
			if parameters['VERBOSE']==True: logger.info(' QA page updated with spatial profiles')

# THIS IS WHERE WE CAN ADD CHECK ON EXTRACTABILIY BASED ON TRACES

# prompt user to check 
		if parameters['PAUSE']==True:
			txt = input('\n\n\tCheck the profiles in the QA file {} and press return if you are ready to proceed\n\tor type CNTL-C to abort and edit the driver...\n\n'.format(os.path.join(parameters['QA_FOLDER'],QA_PARAMETERS['FILENAME'])))


#####################
## EXTRACT SPECTRA ##	
#####################

	if parameters['EXTRACT']==True:

# EXTRACT all standards and targets if we are doing QA checks throughout
		reqkeys = {'STANDARDS': STANDARD_PARAMETERS_REQUIRED,'TARGETS': TARGET_PARAMETERS_REQUIRED}
		for x in ['STANDARDS','TARGETS']:
			if x in list(parameters.keys()):
				if len(parameters[x]['FILES'])==0: logger.warning('No {} files to reduce'.format((x.lower())[-1]))
				for i,fset in enumerate(parameters[x]['FILES']):
					spar = {}
					for k in list(parameters[x].keys()): spar[k] = parameters[x][k][i]
					for k in list(reqkeys.keys()):
						if k not in list(spar.keys()): spar[k] = reqkeys[k]
					for k in list(EXTRACTION_PARAMETERS_OPTIONAL.keys()):
						if k not in list(spar.keys()): spar[k] = EXTRACTION_PARAMETERS_OPTIONAL[k]['default']
# some variants
					if spar['NOD'] not in ['A-B']: 
						if spar['APERTURE_METHOD']=='psAminB': spar['APERTURE_METHOD'] = 'auto'
					if spar['APERTURE_METHOD'] in ['auto','psAminB']: aperture_find = [spar['APERTURE_METHOD'],spar['NAPS']]
					else: aperture_find = [spar['APERTURE_METHOD'],spar['APERTURE_POSITIONS']]


# combine images first if called for
					if spar['IMCOMBINE']==True:
						tmp = re.split('[,-]',spar['FILES'])
						fsuf = '{}-{}'.format(tmp[0],tmp[-1])
						outfile = '{}{}'.format(parameters['COMBINED_IMAGE_FILE_PREFIX'],fsuf)
						if os.path.exists(os.path.join(parameters['PROC_FOLDER'],'{}.fits'.format(outfile)))==True and parameters['OVERWRITE']==False:
							if parameters['VERBOSE']==True: logger.info(' Combined image {}.fits already created (use --overwrite option to recreate)'.format(outfile))
						else:
							ps.extract.combine_images(
								files=[spar['PREFIX'],spar['FILES']],
								outputfile_rootname=outfile,
								reduction_mode=spar['NOD'],
								flatfield_fullname=spar['FLAT_FILE'],
								subtract_background=False,
								correct_nonlinearity=True,
								robust_sigma_threshold=8,
								qa_write=True, # default, may not to make variable
								verbose=parameters['VERBOSE'],
							)

# INSERT HERE GUESS ON +/- APERTURE SIGNS

# extract combined images
							infile = '{}{}'.format(parameters['COMBINED_IMAGE_FILE_PREFIX'],fsuf)
							outfile = '{}{}'.format(parameters['COMBINED_SPECTRA_FILE_PREFIX'],fsuf)
							if os.path.exists(os.path.join(parameters['PROC_FOLDER'],'{}.fits'.format(outfile)))==True and parameters['OVERWRITE']==False:
								if parameters['VERBOSE']==True: logger.info(' Extracted spectrum {}.fits already created (use --overwrite option to reextract)'.format(outfile))
							else:
								ps.extract.extract(
									reduction_mode=spar['NOD'],
									files='{}.fits'.format(infile),
									flat_fullname=spar['FLAT_FILE'],
									wavecal_fullname=spar['WAVECAL_FILE'],
									identifyapertures_info=aperture_find,
									aperture_radii=spar['APERTURE'],
									load_directory=parameters['PROC_FOLDER'],
									correct_nonlinearity=True, # default, may not to make variable
									outputfiles_info=outfile,
									write_rectified_orders=True, # default, may not to make variable
									aperture_signs=None, # default, may not to make variable
									include_orders=spar['ORDERS'],
									bg_annulus=[spar['BACKGROUND_RADIUS'],spar['BACKGROUND_WIDTH']],
									fix_badpixels=False, # default, may not to make variable
									psf_radius=spar['PSF_RADIUS'], # note: None ==> not optimal extraction, may need to be updated
	#								detector_info={'correct_bias':True},
									flat_field=True, # default, may not to make variable
									qa_write=True, # default, may not to make variable
									verbose=parameters['VERBOSE'],
								) 

# otherwise loop through each pair of images
					else:
						indexinfo = {'nint': setup.state['nint'], 'prefix': parameters['SPECTRA_FILE_PREFIX'], 'suffix': '', 'extension': '.fits'}
						nobackground = not np.isfinite(float(spar['BACKGROUND_RADIUS']))
						bgregions = spar['BACKGROUND_REGIONS'] if isinstance(spar['BACKGROUND_REGIONS'],str) else None
						for fpair,infiles,outinfo in extractionSteps(spar,parameters):
							files = make_full_path(parameters['PROC_FOLDER'], fpair, indexinfo=indexinfo,exist=False)
# check if first file of pair is present - skip if not overwriting
							if os.path.exists(files[0])==True and parameters['OVERWRITE']==False:
								if parameters['VERBOSE']==True: logger.info(' {} already created; skipping pair {}-{} (use --overwrite option to reextract)'.format(os.path.basename(files[0]),fpair[0],fpair[-1]))
							else:
								if parameters['VERBOSE']==True: logger.info('\nExtracting files {}'.format(','.join([str(n) for n in fpair])))

# INSERT HERE GUESS ON +/- APERTURE SIGNS

# now do the full extract
								try: ps.extract.extract(
									reduction_mode=spar['NOD'],
									files=infiles, # do just a pair
									flat_fullname=spar['FLAT_FILE'],
									wavecal_fullname=spar['WAVECAL_FILE'],
									outputfiles_info=outinfo,
									identifyapertures_info=aperture_find,
									aperture_radii=spar['APERTURE'],
									correct_nonlinearity=True, # default, may not to make variable
									write_rectified_orders=False, # default, may not to make variable
									aperture_signs=None, # default, may need to make variable
									include_orders=spar['ORDERS'],
									bg_annulus=None if nobackground==True or bgregions is not None else [spar['BACKGROUND_RADIUS'],spar['BACKGROUND_WIDTH']],
									bg_regions=bgregions,
									fix_badpixels=nobackground, # optimal extraction already leaves them out
									psf_radius=None if nobackground==True else spar['PSF_RADIUS'], # None ==> sum, not optimal extraction
	#								detector_info={'correct_bias':True},
									flat_field=True, # default, may not to make variable
									qa_write=True, # default, may not to make variable
									verbose=parameters['VERBOSE'],
									)
# one pair without a source does not stop the night; combine reports the missing files
								except pySpextoolError as e:
									if NO_SOURCE not in str(e): raise
									logger.warning(' Skipping files {} of {}: {}'.format(','.join([str(n) for n in fpair]),spar['NAME'],e))

# make post-cal qa page
					if parameters['QA_CONTINUOUS']==True: 
						qa.makeQApage(parameters['DRIVER_FILE'],log_file=parameters['LOG_FILE'],verbose=parameters['VERBOSE'])
						if parameters['VERBOSE']==True: logger.info(' QA page update with extracted {} spectra'.format(x.lower()))


############################
## COMBINE SPECTRAL FILES ##
############################


	if parameters['COMBINE']==True:

		reqkeys = {'STANDARDS': STANDARD_PARAMETERS_REQUIRED,'TARGETS': TARGET_PARAMETERS_REQUIRED}
		for x in ['STANDARDS','TARGETS']:
			if x in list(parameters.keys()):
				if len(parameters[x]['FILES'])==0: logger.warning('No {} files to reduce'.format((x.lower())[-1]))
				for i,fset in enumerate(parameters[x]['FILES']):
					spar = {}
					for k in list(parameters[x].keys()): spar[k] = parameters[x][k][i]
					for k in list(reqkeys.keys()):
						if k not in list(spar.keys()): spar[k] = reqkeys[k]
					for k in list(EXTRACTION_PARAMETERS_OPTIONAL.keys()):
						if k not in list(spar.keys()): spar[k] = EXTRACTION_PARAMETERS_OPTIONAL[k]['default']

# check for existing file
					tmp = re.split('[,-]',spar['FILES'])
					fsuf = '{}-{}'.format(tmp[0],tmp[-1])
					outfile = '{}{}'.format(parameters['COMBINED_SPECTRA_FILE_PREFIX'],fsuf)
					if os.path.exists(os.path.join(parameters['PROC_FOLDER'],'{}.fits'.format(outfile)))==True and parameters['OVERWRITE']==False:
						if parameters['VERBOSE']==True: logger.info(' Combined spectral file {}.fits already created, skipping (use --overwrite option to remake)'.format(outfile))
					else:

# combine spectra from combined image extraction
						if spar['IMCOMBINE']==True:
							ps.combine.combine(
								'{}{}.fits'.format(parameters['COMBINED_SPECTRA_FILE_PREFIX'],fsuf),
								outfile,
								scale_spectra=True,
		#						correct_spectral_shape=False,
								scale_order=spar['SCALE_ORDER'],
								scale_wavelengthrange=spar['SCALE_WAVELENGTH_RANGE'],
								qa_write=True,
								verbose=parameters['VERBOSE'],
							)

# normal combination
						else:
# check that all input files are present - skip any they are missing with a warning
							indexinfo = {'nint': setup.state['nint'], 'prefix': parameters['SPECTRA_FILE_PREFIX'], 'suffix': '', 'extension': '.fits'}
							fnums =  extract_filestring(spar['FILES'],'index')
							fnumstr = ''
							spfiles = []
							for nnn in fnums:
								file = make_full_path(parameters['PROC_FOLDER'], [nnn], indexinfo=indexinfo,exist=False)[0]
								if os.path.exists(file)==True: 
									fnumstr+='{},'.format(int(nnn))
									spfiles.append(file)
								else: logger.warning(' Could not find file {}, not including in combine'.format(os.path.basename(file)))

# no files - skip
							if fnumstr=='': 
								if parameters['VERBOSE']==True: logger.info(' No files available to combine; skipping {}'.format(fsuf))
	# combine
							else:
								fnumstr=fnumstr[:-1]
								checkSignal(spfiles)
								if ',' not in fnumstr and str(spar['NOD']).upper()!='A-B' and spar['NAPS']>1:
									raise pySpextoolError('Only one image of {} {} with {} apertures; combining it would average different sources'.format(spar['NAME'],spar['FILES'],spar['NAPS']))
								ps.combine.combine(
									[parameters['SPECTRA_FILE_PREFIX'],fnumstr],
									outfile,
		#							correct_spectral_shape=False,
									scale_spectra=True,
									scale_order=spar['SCALE_ORDER'],
									scale_wavelengthrange=spar['SCALE_WAVELENGTH_RANGE'],
									qa_write=True,
									verbose=parameters['VERBOSE'],
								)


# make post-cal qa page
					if parameters['QA_CONTINUOUS']==True: 
						qa.makeQApage(parameters['DRIVER_FILE'],log_file=parameters['LOG_FILE'],verbose=verbose)
						if parameters['VERBOSE']==True: logger.info(' QA page update with combined spectra')




####################
## FLUX CALIBRATE ##
####################

	if parameters['FLUXTELL']==True:

		x = 'TARGETS'
		if x in list(parameters.keys()):
			if len(parameters[x]['FILES'])==0: logger.warning('No {} files to calibrate'.format((x[-1]).lower()))
			for i,fset in enumerate(parameters[x]['FILES']):
				spar = {}
				for k in list(parameters[x].keys()): spar[k] = parameters[x][k][i]
				for k in list(STANDARD_PARAMETERS_REQUIRED.keys()):
					if k not in list(spar.keys()): spar[k] = STANDARD_PARAMETERS_REQUIRED[k]
				for k in list(EXTRACTION_PARAMETERS_OPTIONAL.keys()):
					if k not in list(spar.keys()): spar[k] = EXTRACTION_PARAMETERS_OPTIONAL[k]['default']

# standard information 
				standard_data = {'id': spar['STD_NAME'], 'sptype': spar['STD_SPT'], 'bmag':np.nan, 'vmag':np.nan}
				if spar['STD_FILES'] in parameters['STANDARDS']['FILES']:
					for k in ['bmag','vmag']: standard_data[k] = pd.to_numeric(parameters['STANDARDS'][k.upper()][parameters['STANDARDS']['FILES'].index(spar['STD_FILES'])],errors='coerce')

# check for existing file
				tmp = re.split('[,-]',spar['FILES'])
				tsuf = '{}-{}'.format(tmp[0],tmp[-1])
				tmp = re.split('[,-]',spar['STD_FILES'])
				csuf = '{}-{}'.format(tmp[0],tmp[-1])
				outfile = '{}{}'.format(parameters['CALIBRATED_FILE_PREFIX'],tsuf)
				if os.path.exists(os.path.join(parameters['PROC_FOLDER'],outfile+'.fits'))==True and parameters['OVERWRITE']==False:
					if parameters['VERBOSE']==True: logger.info(' {}.fits already created, skipping (use --overwrite option to remake)'.format(outfile))
				else:
# prep file names
					objfile = '{}{}.fits'.format(parameters['COMBINED_SPECTRA_FILE_PREFIX'],tsuf)
					stdfile = '{}{}.fits'.format(parameters['COMBINED_SPECTRA_FILE_PREFIX'],csuf)
					tellfile = '{}{}'.format(parameters['TELLURIC_FILE_PREFIX'],csuf)

# depends on fixed or moving source which method we use
# the option telluric= overrides this: A0V, reflectance, or basic (any standard with a known type and V magnitude)
					fixmove = (spar['FIX-MOVE'].split('-')[0]).strip()
					if fixmove not in ['fixed','moving']:
						if parameters['VERBOSE']==True: logger.warning(' Target type {} not recognized, skipping flux/telluric correction'.format(spar['FIX-MOVE']))
						continue
					correction_type = spar['TELLURIC'] if spar['TELLURIC'] in TELLURIC_TYPES else {'moving':'reflectance','fixed':'A0 V'}[fixmove]
					if correction_type=='A0 V' and standardClass(spar['STD_SPT'])=='G':
						logger.warning(' {} is type {}, but the A0 V correction is used for {}; use telluric=basic or telluric=reflectance'.format(spar['STD_NAME'],spar['STD_SPT'],spar['NAME']))
					if parameters['VERBOSE']==True: logger.info(' {} target; doing {} telluric correction'.format(fixmove,correction_type))
# raise error if the magnitudes that are needed are nan
					need = {'A0 V': ['bmag','vmag'], 'basic': ['vmag'], 'reflectance': []}[correction_type]
					if any([str(standard_data[k])=='nan' for k in need]):
						raise pySpextoolError('One of the B = {:.2f} or V = {:.2f} magnitude of {} is nan; please correct the driver file'.format(standard_data['bmag'],standard_data['vmag'],standard_data['id']))

# NOTE: NEED TO PARAMETERIZE DEFAULTS FOR WRITE TELLURIC AND WRITE MODEL
#				print(objfile,stdfile,standard_data,tellfile,outfile,correction_type)
					ps.telluric.telluric(
						objfile,
						stdfile,
						standard_data,
						tellfile,
						outfile,
						correction_type=correction_type,
						write_model_spectra=True,
						qa_show=False,
						qa_write=True,
						verbose=parameters['VERBOSE'])

# Calibrate all individual files
					if spar['INDIVIDUAL']==True and spar['IMCOMBINE']==False and os.path.exists(os.path.join(parameters['PROC_FOLDER'],'{}.fits'.format(tellfile))):
# only include files that were extracted; with one aperture there is one spectrum for each pair
						indexinfo = {'nint': setup.state['nint'], 'prefix': parameters['SPECTRA_FILE_PREFIX'], 'suffix': '', 'extension': '.fits'}
						fnums = [n for n in extract_filestring(spar['FILES'],'index') if os.path.exists(make_full_path(parameters['PROC_FOLDER'], [n], indexinfo=indexinfo,exist=False)[0])]
						ps.telluric.correct_spectra(
							[parameters['SPECTRA_FILE_PREFIX'],','.join([str(int(n)) for n in fnums])],
							'{}.fits'.format(tellfile),
							parameters['CALIBRATED_FILE_PREFIX'],
							qa_write=True,
							verbose=parameters['VERBOSE'])
					elif parameters['VERBOSE']==True and spar['INDIVIDUAL']==True: 
						logger.info('\nNot applying flux calibration to individual files {}; check for telluric file {}'.format(tsuf,os.path.join(parameters['PROC_FOLDER'],tellfile)))
					else: pass
					# indexinfo = {'nint': setup.state['nint'], 'prefix': spar['SPECTRA_FILE_PREFIX'], 'suffix': '', 'extension': '.fits'}
					# fnums =  extract_filestring(spar['TARGET_FILES'],'index')
					# fnumstr = ''
					# for nnn in fnums:
					# 	objfile = make_full_path(spar['PROC_FOLDER'], [nnn], indexinfo=indexinfo,exist=False)[0]
					# 	if os.path.exists(objfile)==True: 
					# 		outfile = objfile.replace(spar['SPECTRA_FILE_PREFIX'],spar['CALIBRATED_FILE_PREFIX']).replace('.fits','')
					# 		ps.telluric.telluric(objfile,stdfile,standard_data,outfile,correction_type=correction_type,write_telluric_spectra=True,qa_write=False,verbose=parameters['VERBOSE'])
					# 	else: logger.info('WARNING: could not find file {}, not conducting telluric calibration'.format(os.path.basename(file)))


# make post-cal qa page
	if parameters['QA_CONTINUOUS']==True: 
		qa.makeQApage(parameters['DRIVER_FILE'],log_file=parameters['LOG_FILE'],verbose=verbose)
		if parameters['VERBOSE']==True: logger.info(' QA page update with calibrated spectra')


#####################
## MERGING SXD/LXD ##
#####################

	if parameters['MERGE']==True:

		x = 'TARGETS'
		if x in list(parameters.keys()):
			if len(parameters[x]['FILES'])==0: logger.warning('No {} files to calibrate'.format((x[-1]).lower()))
			for i,fset in enumerate(parameters[x]['FILES']):
				spar = {}
				for k in list(parameters[x].keys()): spar[k] = parameters[x][k][i]
				for k in list(STANDARD_PARAMETERS_REQUIRED.keys()):
					if k not in list(spar.keys()): spar[k] = STANDARD_PARAMETERS_REQUIRED[k]
				for k in list(EXTRACTION_PARAMETERS_OPTIONAL.keys()):
					if k not in list(spar.keys()): spar[k] = EXTRACTION_PARAMETERS_OPTIONAL[k]['default']


# DO COMBINED FILES
				if spar['MODE'] not in ['Prism','LowRes15']:
					if parameters['VERBOSE']==True: logger.info(' Merging orders for {}'.format(spar['NAME']))

					tmp = re.split('[,-]',spar['FILES'])
					fsuf = '{}-{}'.format(tmp[0],tmp[-1])
					infile = '{}{}.fits'.format(parameters['CALIBRATED_FILE_PREFIX'],fsuf)
					outfile = '{}{}'.format(parameters['MERGED-ORDERS_FILE_PREFIX'],fsuf)

					ps.merge.merge(
						infile,
						outfile,
						qa_show=False,
						qa_write=True,
						verbose=parameters['VERBOSE'])

# DO INDIVIDUAL FILES
					if spar['INDIVIDUAL']==True:
						indexinfo = {'nint': setup.state['nint'], 'prefix': parameters['CALIBRATED_FILE_PREFIX'], 'suffix': '', 'extension': '.fits'}
						fnums =  extract_filestring(spar['FILES'],'index')
						fnumstr = ''
						for nnn in fnums:
							infile = make_full_path('', [nnn], indexinfo=indexinfo,exist=False)[0]
							if os.path.exists(os.path.join(parameters['PROC_FOLDER'],infile))==True: 
								outfile = infile.replace(parameters['CALIBRATED_FILE_PREFIX'],parameters['MERGED-ORDERS_FILE_PREFIX']).replace('.fits','')
								ps.merge.merge(
									infile,
									outfile,
									qa_show=False,
									qa_write=False,
									verbose=parameters['VERBOSE'])
							else: logger.warning(' Could not find file {}, not conducting merging'.format(os.path.basename(infile)))


# make post-cal qa page
	if parameters['QA_CONTINUOUS']==True: 
		qa.makeQApage(parameters['DRIVER_FILE'],log_file=parameters['LOG_FILE'],verbose=verbose)
		if parameters['VERBOSE']==True: logger.info(' QA page update with merged SXD spectra')


##################
## RENAME FILES ##
##################

	if parameters['RENAME']==True:

		x = 'TARGETS'
		if x in list(parameters.keys()):
			if len(parameters[x]['FILES'])==0: logger.warning('No {} files to calibrate'.format((x[-1]).lower()))
			for i,fset in enumerate(parameters[x]['FILES']):
				spar = {}
				for k in list(parameters[x].keys()): spar[k] = parameters[x][k][i]
				for k in list(STANDARD_PARAMETERS_REQUIRED.keys()):
					if k not in list(spar.keys()): spar[k] = STANDARD_PARAMETERS_REQUIRED[k]
				for k in list(EXTRACTION_PARAMETERS_OPTIONAL.keys()):
					if k not in list(spar.keys()): spar[k] = EXTRACTION_PARAMETERS_OPTIONAL[k]['default']

# fix for distributed file list
				tmp = re.split('[,-]',spar['FILES'])
				tsuf = '{}-{}'.format(tmp[0],tmp[-1])
				name=str(spar['NAME'])
				for k in [' ','_','/']: name=name.replace(k,'-')
				for k in [',',':',';','.','#']: name=name.replace(k,'')
				date = formatDate(parameters['UT_DATE'])

# combined, calibrated data
				infile = '{}{}.fits'.format(parameters['CALIBRATED_FILE_PREFIX'],tsuf)
				if os.path.exists(os.path.join(parameters['PROC_FOLDER'],infile))==True:
					outfile = '{}-{}_{}_{}_{}_{}.fits'.format(parameters['INSTRUMENT'],spar['MODE'].lower(),name,date,parameters['PROGRAM'],tsuf)
					if os.path.exists(os.path.join(parameters['PROC_FOLDER'],outfile))==True and parameters['OVERWRITE']==False:
						if parameters['VERBOSE']==True: logger.info(' {} already created, skipping (use --overwrite option to remake)'.format(outfile))	
					else:
						shutil.copy2(os.path.join(parameters['PROC_FOLDER'],infile),os.path.join(parameters['PROC_FOLDER'],outfile))
						if parameters['VERBOSE']==True: logger.info(' Copied {} to {} in {}'.format(infile,outfile,parameters['PROC_FOLDER']))
					if os.path.exists(os.path.join(parameters['QA_FOLDER'],outfile.replace('.fits',parameters['PLOT_TYPE'])))==False:
						plot_spectra(
							os.path.join(parameters['PROC_FOLDER'],infile),
							ytype='flux and uncertainty',
							title=os.path.basename(os.path.basename(outfile)),
							output_fullpath=os.path.join(parameters['QA_FOLDER'],os.path.basename(outfile).replace('.fits',parameters['PLOT_TYPE']))
						)
# CSV file
					if os.path.exists(os.path.join(parameters['PROC_FOLDER'],outfile.replace('.fits','.csv')))==True and parameters['OVERWRITE']==False:
						if parameters['VERBOSE']==True: logger.info(' {} already created, skipping (use --overwrite option to remake)'.format(outfile.replace('.fits','.csv')))
					else:
						sp,info = read_spectra_fits(os.path.join(parameters['PROC_FOLDER'],outfile))
						writeCSV(os.path.join(parameters['PROC_FOLDER'],outfile),sp,info)
						if parameters['VERBOSE']==True: logger.info(' wrote out csv file {}'.format(outfile.replace('.fits','.csv')))
# copy QA files - skipping
				# qafold = parameters['QA_FOLDER']
				# qainfile = '{}{}{}'.format(parameters['CALIBRATED_FILE_PREFIX'],tsuf,parameters['PLOT_TYPE'])
				# qainfull = os.path.join(qafold,qainfile)
				# if os.path.exists(qainfull)==False:
				# 	qafold = os.path.join(qafold,QA_IMAGE_FOLDER)
				# 	qainfull = os.path.join(qafold,qainfile)
				# if os.path.exists(qainfull)==True:
				# 	qaoutfile = '{}-{}_{}_{}_{}_{}{}'.format(parameters['INSTRUMENT'],spar['MODE'].lower(),name,date,parameters['PROGRAM'],tsuf,parameters['PLOT_TYPE'])
				# 	qaoutfull = os.path.join(qafold,qaoutfile)
				# 	shutil.copy2(qainfull,qaoutfull)
				# 	if parameters['VERBOSE']==True: logger.info(' Copied {} to {}'.format(qainfull,qaoutfull))
				else: logger.warning(' Could not find calibrated file {} in {}, skipping renaming'.format(infile,parameters['PROC_FOLDER']))

# merged and combined data
				infile = '{}{}.fits'.format(parameters['MERGED-ORDERS_FILE_PREFIX'],tsuf)
				if os.path.exists(os.path.join(parameters['PROC_FOLDER'],infile))==True:
					outfile = '{}-{}_{}_{}_{}_{}-{}.fits'.format(parameters['INSTRUMENT'],spar['MODE'].lower(),name,date,parameters['PROGRAM'],tsuf,parameters['MERGED-ORDERS_FILE_SUFFIX'])
					if os.path.exists(os.path.join(parameters['PROC_FOLDER'],outfile))==True and parameters['OVERWRITE']==False:
						if parameters['VERBOSE']==True: logger.info(' {} already created, skipping (use --overwrite option to remake)'.format(outfile))	
					else:
						shutil.copy2(os.path.join(parameters['PROC_FOLDER'],infile),os.path.join(parameters['PROC_FOLDER'],outfile))
						if parameters['VERBOSE']==True: logger.info(' Copied {} to {} in {}'.format(infile,outfile,parameters['PROC_FOLDER']))
					if os.path.exists(os.path.join(parameters['QA_FOLDER'],outfile.replace('.fits',parameters['PLOT_TYPE'])))==False:
						plot_spectra(
							os.path.join(parameters['PROC_FOLDER'],infile),
							ytype='flux and uncertainty',
							title=os.path.basename(os.path.basename(outfile)),
							output_fullpath=os.path.join(parameters['QA_FOLDER'],os.path.basename(outfile).replace('.fits',parameters['PLOT_TYPE']))
						)
# CSV file
					if os.path.exists(os.path.join(parameters['PROC_FOLDER'],outfile.replace('.fits','.csv')))==True and parameters['OVERWRITE']==False:
						if parameters['VERBOSE']==True: logger.info(' {} already created, skipping (use --overwrite option to remake)'.format(outfile.replace('.fits','.csv')))
					else:
						sp,info = read_spectra_fits(os.path.join(parameters['PROC_FOLDER'],outfile))
						writeCSV(os.path.join(parameters['PROC_FOLDER'],outfile),sp,info)
						if parameters['VERBOSE']==True: logger.info(' wrote out csv file {}'.format(outfile.replace('.fits','.csv')))
# copy QA files -skipping
					# qafold = spar['QA_FOLDER']
					# qainfile = '{}{}{}'.format(spar['MERGED-ORDERS_FILE_PREFIX'],tsuf,parameters['PLOT_TYPE'])
					# qainfull = os.path.join(qafold,qainfile)
					# if os.path.exists(qainfull)==False:
					# 	qafold = os.path.join(qafold,QA_IMAGE_FOLDER)
					# 	qainfull = os.path.join(qafold,qainfile)
					# if os.path.exists(qainfull)==True:
					# 	qaoutfile = '{}-{}_{}_{}_{}_{}-{}{}'.format(parameters['INSTRUMENT'],spar['MODE'].lower(),name,date,parameters['PROGRAM'],tsuf,spar['MERGED-ORDERS_FILE_SUFFIX'],parameters['PLOT_TYPE'])
					# 	qaoutfull = os.path.join(qafold,qaoutfile)
					# 	shutil.copy2(qainfull,qaoutfull)
					# 	if parameters['VERBOSE']==True: logger.info(' Copied {} to {}'.format(qainfull,qaoutfull))
				elif spar['MODE'] not in ['Prism','LowRes15']: logger.warning(' Could not find merged file {} in {}, skipping renaming'.format(infile,parameters['PROC_FOLDER']))


# DO INDIVIDUAL FILES
				if spar['INDIVIDUAL']==True:
# calibrated data
					indexinfo = {'nint': setup.state['nint'], 'prefix': parameters['CALIBRATED_FILE_PREFIX'], 'suffix': '', 'extension': '.fits'}
					fnums =  extract_filestring(spar['FILES'],'index')
					fnumstr = ''
					for nnn in fnums:
						infile = make_full_path(parameters['PROC_FOLDER'], [nnn], indexinfo=indexinfo,exist=False)[0]
						if os.path.exists(infile)==True:
							indexinfo_out = {'nint': setup.state['nint'], 'prefix': '{}-{}_{}_{}_{}_'.format(parameters['INSTRUMENT'],spar['MODE'].lower(),name,date,parameters['PROGRAM']), 'suffix': '', 'extension': '.fits'}
							outfile = make_full_path(parameters['PROC_FOLDER'], [nnn], indexinfo=indexinfo_out,exist=False)[0]
	#						outfile = os.path.join(spar['PROC_FOLDER'],'{}-{}_{}_{}_{}_{}.fits'.format(parameters['INSTRUMENT'],spar['MODE'].lower(),name,date,parameters['PROGRAM'],nnn))
							if os.path.exists(outfile)==True and parameters['OVERWRITE']==False:
								if parameters['VERBOSE']==True: logger.info(' {} already created, skipping renaming (use --overwrite option to remake)'.format(os.path.basename(outfile)))
							else:
								shutil.copy2(infile,outfile)
								if parameters['VERBOSE']==True: logger.info(' Copied {} to {}'.format(os.path.basename(infile),os.path.basename(outfile)))
							if os.path.exists(os.path.join(parameters['QA_FOLDER'],outfile.replace('.fits',parameters['PLOT_TYPE'])))==False:
								plot_spectra(
									infile,
									ytype='flux and uncertainty',
									title=os.path.basename(os.path.basename(outfile)),
									output_fullpath=os.path.join(parameters['QA_FOLDER'],os.path.basename(outfile).replace('.fits',parameters['PLOT_TYPE']))
								)
# CSV file
# NOTE: THIS MAY NOT BE SAVING MULTIORDER CORRECTLY
							if os.path.exists(outfile.replace('.fits','.csv'))==True and parameters['OVERWRITE']==False:
								if parameters['VERBOSE']==True: logger.info(' {} already created, skipping (use --overwrite option to remake)'.format(outfile.replace('.fits','.csv')))
							else:
								sp,info = read_spectra_fits(outfile)
								writeCSV(outfile,sp,info)
								if parameters['VERBOSE']==True: logger.info(' wrote out csv file {}'.format(outfile.replace('.fits','.csv')))
								else:
									if parameters['VERBOSE']==True: logger.info(' Individual calibrated file {} does not exist, skipping renaming'.format(os.path.basename(infile)))
						else: logger.warning(' Could not find individual calibrated file {}, skipping renaming'.format(infile))

# copy QA files - NOT CURRENTLY SAVING SO SKIPPING
					# qafold = setup.state['qa_path']
					# qainfile = '{}{}{}'.format(spar['CALIBRATED_FILE_PREFIX'],tsuf,parameters['PLOT_TYPE'])
					# qainfull = os.path.join(qafold,qainfile)
					# if os.path.exists(qainfull)==False:
					# 	qafold = os.path.join(spar['QA_FOLDER'],'images')
					# 	qainfull = os.path.join(qafold,qainfile)
					# if os.path.exists(qainfull)==True:
					# 	qaoutfile = '{}-{}_{}_{}_{}_{}-{}{}'.format(parameters['INSTRUMENT'],spar['MODE'].lower(),name,date,parameters['PROGRAM'],tsuf,spar['MERGED-ORDERS_FILE_PREFIX'],parameters['PLOT_TYPE'])
					# 	qaoutfull = os.path.join(qafold,qainfile)
					# 	shutil.copy2(qainfull,qaoutfull)
					# 	if parameters['VERBOSE']==True: logger.info(' Copied {} to {}'.format(qainfull,qaoutfull))

# merged data
					indexinfo = {'nint': setup.state['nint'], 'prefix': parameters['MERGED-ORDERS_FILE_PREFIX'], 'suffix': '', 'extension': '.fits'}
					fnums =  extract_filestring(spar['FILES'],'index')
					fnumstr = ''
					for nnn in fnums:
						infile = make_full_path(parameters['PROC_FOLDER'], [nnn], indexinfo=indexinfo,exist=False)[0]
						if os.path.exists(infile)==True:
							indexinfo_out = {'nint': setup.state['nint'], 'prefix': '{}-{}_{}_{}_{}_'.format(parameters['INSTRUMENT'],spar['MODE'].lower(),name,date,parameters['PROGRAM']), 'suffix': parameters['MERGED-ORDERS_FILE_SUFFIX'], 'extension': '.fits'}
							outfile = make_full_path(parameters['PROC_FOLDER'], [nnn], indexinfo=indexinfo_out,exist=False)[0]
	#						outfile = os.path.join(spar['PROC_FOLDER'],'{}-{}_{}_{}_{}_{}.fits'.format(parameters['INSTRUMENT'],spar['MODE'].lower(),name,date,parameters['PROGRAM'],nnn))
							if os.path.exists(outfile)==True and parameters['OVERWRITE']==False:
								if parameters['VERBOSE']==True: logger.info(' {} already created, skipping renaming (use --overwrite option to remake)'.format(os.path.basename(outfile)))
							else:
								shutil.copy2(infile,outfile)
								if parameters['VERBOSE']==True: logger.info(' Copied {} to {}'.format(os.path.basename(infile),os.path.basename(outfile)))
							if os.path.exists(os.path.join(parameters['QA_FOLDER'],outfile.replace('.fits',parameters['PLOT_TYPE'])))==False:
								plot_spectra(
									infile,
									ytype='flux and uncertainty',
									title=os.path.basename(os.path.basename(outfile)),
									output_fullpath=os.path.join(parameters['QA_FOLDER'],os.path.basename(outfile).replace('.fits',parameters['PLOT_TYPE']))
								)
# CSV file
# NOTE: THIS MAY NOT BE SAVING MULTIORDER CORRECTLY
							if os.path.exists(outfile.replace('.fits','.csv'))==True and parameters['OVERWRITE']==False:
								if parameters['VERBOSE']==True: logger.info(' {} already created, skipping (use --overwrite option to remake)'.format(outfile.replace('.fits','.csv')))
							else:
								sp,info = read_spectra_fits(outfile)
								writeCSV(outfile,sp,info)
								if parameters['VERBOSE']==True: logger.info(' wrote out csv file {}'.format(outfile.replace('.fits','.csv')))
								else:
									if parameters['VERBOSE']==True: logger.info(' Individual calibrated file {} does not exist, skipping renaming'.format(os.path.basename(infile)))
						elif spar['MODE'] not in ['Prism','LowRes15']: logger.warning(' Could not find individual merged file {}, skipping renaming'.format(infile))


# combine the sets of sources that are split in the driver
	if parameters['RENAME']==True and 'TARGETS' in list(parameters.keys()):
		for group in combinedSets(parameters): combineSets(group,parameters)

# make post-cal qa page
	if parameters['QA_CONTINUOUS']==True: 
		qa.makeQApage(parameters['DRIVER_FILE'],log_file=parameters['LOG_FILE'],verbose=verbose)
		if parameters['VERBOSE']==True: logger.info(' QA page update with final spectra')



# END OF BATCH
	return



# external function call
if __name__ == '__main__':
	if len(sys.argv) < 4:
		logger.info('Call this function from the command line as python batch.py [data_folder] [cals_folder] [proc_folder]')
	else:
#		dp = processFolder(sys.argv[1])
		dp = processFolder(sys.argv[1])
		if len(sys.argv) > 4: log_file = sys.argv[4]
		else: log_file = sys.argv[3]+'log.html'
		logger.info('\nWriting log to {}'.format(log_file))
		writeLog(dp,log_file)
		if len(sys.argv) > 5: driver_file = sys.argv[5]
		else: driver_file = sys.argv[3]+'driver.txt'
		logger.info('\nWriting batch driver file to {}'.format(driver_file))
		writeDriver(dp,driver_file,data_folder=sys.argv[1],cals_folder=sys.argv[2],proc_folder=sys.argv[3])
		txt = input('\nCheck the driver file {} and press return when ready to proceed...\n')
		par = readDriver(driver_file)
		logger.info('\nReducing spectra')
		batchReduce(par)
		logger.info('\nReduction complete: processed files are in {}'.format(sys.argv[3]))

