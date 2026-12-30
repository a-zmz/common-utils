"""
generic meta setup for data analysis
"""

import time

'''
mice
'''
# tests
msc = [
    "HFR20",
]
tom = [
    "TF061",
]

# estrous
oes_cohort_1 = [
    "ESCN00",
    "ESCN02",
    "ESCN03",
]

# vision in darkness
vd_cohort_1 = [ # female
    "WDAN00", # no neural data
    "WDAN01", # dual acute
]
vd_cohort_2 = [
    "WDAN03", # dual acute
    "WDAN04", # no histology
]
vd_cohort_3 = [ # female
    "WDAN05", # dual acute
    "WDAN06", # apollo 1.0 chronic
    "WDAN07", # dual acute
]
vd_cohort_4 = [
    "VDCN01", # apollo 2.0 chronic
    "VDCN02", # apollo 2.0 chronic
    "VDCN04", # apollo 2.0 alpha chronic
]
vd_cohort_5 = [ # female
    "VDCN05", # apollo 2.0 alpha chronic
    "VDCN09", # apollo 2.0 alpha chronic
]

# food restricted chronic apollo npx 1.0
fr_cohort_1 = [
    "FRCN00",
    "FRCN01",
    "FRCN02", # no post
]
fr_cohort_2 = [
    "FRCN03",
    "FRCN04",
    "FRCN05",
]

'''
directories
'''
# data
ardbeg = "~/rochefortlab/arthur/"
storage = "~/storage/data/"
processed = "~/processed/"
interim = "~/interim/"
running = "~/running_data/"
server_w = "~/w/arthur/"
server_v = "~/v/arthur/"
datastore = "~/datastore/arthur/"
synology = "~/synology/arthur/"
external = "/media/amz/az_backup/"

# meta
oestrus_meta = "~/w/arthur/JSONs/"
# generic/standard meta file for vr
standard_vr_meta_dir = "~/interim/behaviour/virmen_data/az_standard_meta.csv"

# histology
#hist_dir = "/home/amz/datastore/arthur/data/histology/" # raw & processed
vd_hist_dir = processed + "histology/vision-in-darkness/" # local processed

# figures
fig_dir = f"{datastore}plots/"
local_fig_dir = f"~/Pictures/plots/"
# TODO jan 3 mice is not defined, how to preset prefix here?
#fig_prefix = f"{time.strftime('%Y%m%d')}_{'_'.join(mice)}_"

# testing
test_data = "~/running_data/npx/"
test_interim = "~/running_data/npx/interim/"

'''
misc
'''
session_date_fmt = "%Y%m%d" # datetime format yyyymmdd
