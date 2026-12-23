from astropy.table import Table
import numpy as np
import os
import sys

root = "/mnt/home/project/csatsangi.chetan/projects"
sys.path.insert(0, os.path.join(root, "scripts"))
from voronoi import Voronoi
root = "/mnt/home/project/csatsangi.chetan/projects"
sys.path.insert(0, os.path.join(root, "Derivatives"))
from hod_utils import HODFits_BGS

def compute_vvf_percentiles(gpos, Lbox, ran_fac=10000):
    vvf_helper = Voronoi(gpos, Lbox=Lbox)
    y = vvf_helper.voronoi_periodic_box(ran_fac=ran_fac)

    percentiles = [2.5, 16.0, 50.0, 84.0, 97.5]
    return np.percentile(y, percentiles)


def get_positions(centrals, satellites):

    c = np.column_stack([
        centrals['x'],
        centrals['y'],
        centrals['z']
    ])

    s = np.column_stack([
        satellites['x'],
        satellites['y'],
        satellites['z']
    ])

    return np.concatenate([c, s])


if __name__ == '__main__':

    param = sys.argv[1] if len(sys.argv) > 1 else 'sigma'
    head = '5'
    suff = 'rsd'
    Lbox = 200

    data_dir = os.path.join(root, 'Derivatives')

    print(f"Checking VVF variation for {param}", flush=True)

    # Load catalogues
    centrals_plus = Table.read(
        f'{data_dir}/plus_{head}/centrals_{suff}_{param}.fits'
    )

    centrals_minus = Table.read(
        f'{data_dir}/minus_{head}/centrals_{suff}_{param}.fits'
    )

    satellites_plus = Table.read(
        f'{data_dir}/plus_{head}/satellites_{suff}_{param}.fits'
    )

    satellites_minus = Table.read(
        f'{data_dir}/minus_{head}/satellites_{suff}_{param}.fits'
    )

    # Construct galaxy position arrays
    pos_plus = get_positions(centrals_plus, satellites_plus)
    pos_minus = get_positions(centrals_minus, satellites_minus)

    print(f"Plus catalogue shape: {pos_plus.shape}", flush=True)
    print(f"Minus catalogue shape: {pos_minus.shape}", flush=True)

    # Fiducial HOD parameter values
    hod_fits = HODFits_BGS()
    params = hod_fits.get_hod_params_dict(-18.0)

    if param in ['logM1', 'logMcut']:
        delta = 0.05 / np.log(10)
    else:
        delta = 0.05 * params[param]

    print(f"Parameter: {param}", flush=True)
    print(f"Finite-difference step: {delta}", flush=True)

    # Compute VVF percentiles
    print("Computing plus VVF...", flush=True)
    y_plus = compute_vvf_percentiles(pos_plus, Lbox)

    print("Computing minus VVF...", flush=True)
    y_minus = compute_vvf_percentiles(pos_minus, Lbox)

    # Differences and derivatives
    difference = y_plus - y_minus
    derivative = difference / (2 * delta)

    print("\nVVF percentiles (+):", y_plus, flush=True)
    print("VVF percentiles (-):", y_minus, flush=True)
    print("Absolute difference:", difference, flush=True)
    print("Derivative:", derivative, flush=True)

    # Save diagnostic output
    np.savetxt(
        f'vvf_diagnostic_{param}.txt',
        np.column_stack([y_plus, y_minus, difference, derivative]),
        header='VVF_plus VVF_minus Difference Derivative'
    )

    print("\nDiagnostic completed.", flush=True)
