import numpy as np
from astropy.table import Table
import sys
import os

# Input
njn = 100

# Paths
root = "/mnt/home/project/csatsangi.chetan/projects"
data_dir = root + "/JackKnife/rsd_results"

# Load galaxy positions and jackknife assignments
gpos_jn = Table.read(
    f'{data_dir}/gpos_jackknife_rsd_{njn}.fits'
)

regions = np.asarray(gpos_jn['col3'], dtype=int)

# Identify jackknife regions
unique_regions = np.unique(regions)
assert len(unique_regions) == njn

# Count galaxies
N_total = len(regions)

N_removed = np.array([
    np.sum(regions == reg) for reg in unique_regions
])

N_remaining = N_total - N_removed

# Simulation volume
Lbox = 200.0
Vbox = Lbox**3

# Equal-volume jackknife regions
V_remaining = Vbox * (njn - 1) / njn

# Number density
ng_full = N_total / Vbox
ng_realizations = N_remaining / V_remaining

# Construct output table
output = Table()

output['region'] = unique_regions
output['N_removed'] = N_removed
output['N_remaining'] = N_remaining
output['V_remaining'] = np.full(njn, V_remaining)
output['ng'] = ng_realizations

# Store metadata
output.meta['N_TOTAL'] = N_total
output.meta['LBOX'] = Lbox
output.meta['VBOX'] = Vbox
output.meta['N_JK'] = njn
output.meta['NG_FULL'] = ng_full
output.meta['LOS'] = 1
output.meta['METHOD'] = 'Equal-volume delete-one-region JK'

# Save
outfile = f'{data_dir}/ng_results_{njn}.fits'

output.write(outfile, overwrite=True)

print(f"Saved: {outfile}")
print(f"Full number density: {ng_full:.6e}")
print(f"Mean JK number density: {np.mean(ng_realizations):.6e}")
print(f"Number of realizations: {len(ng_realizations)}")
