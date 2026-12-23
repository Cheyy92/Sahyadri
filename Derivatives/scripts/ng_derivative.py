from astropy.table import Table
import sys
import numpy as np
import os

if __name__ == '__main__':
    
    root = "/mnt/home/project/csatsangi.chetan/projects"
    data_dir = root + '/Derivatives/'
    
    print('Initializing number-density derivative calculation')

    Lbox = 200
    param_to_vary = sys.argv[1]
    percent = float(sys.argv[2])
    rsd = sys.argv[3].lower() in ['true', '1', 't', 'y', 'yes']

    if percent == 2.5:
        head = '2_5'
    else:
        head = '5'

    suff = 'rsd' if rsd else 'real'

    os.makedirs(data_dir + f'derivatives/{head}', exist_ok=True)

    # Load fiducial HOD parameters
    from hod_utils import HODFits_BGS

    hod_fits = HODFits_BGS()
    params = hod_fits.get_hod_params_dict(-18.0)

    # Calculate the parameter variation
    if param_to_vary in ["logM1", "logMcut"]:
        f = percent / 100
        delta = f / np.log(10)
    else:
        delta = percent * params[param_to_vary] / 100.0

    file_param = (
        param_to_vary.replace('log', '')
        if param_to_vary.startswith('log')
        else param_to_vary
    )

    # Load plus/minus catalogues
    centrals_plus = Table.read(
        data_dir + f'plus_{head}/centrals_{suff}_{file_param}.fits'
    )
    satellites_plus = Table.read(
        data_dir + f'plus_{head}/satellites_{suff}_{file_param}.fits'
    )

    centrals_minus = Table.read(
        data_dir + f'minus_{head}/centrals_{suff}_{file_param}.fits'
    )
    satellites_minus = Table.read(
        data_dir + f'minus_{head}/satellites_{suff}_{file_param}.fits'
    )

    # Total galaxy counts
    N_plus = len(centrals_plus) + len(satellites_plus)
    N_minus = len(centrals_minus) + len(satellites_minus)

    # Number densities
    Vbox = Lbox**3

    ng_plus = N_plus / Vbox
    ng_minus = N_minus / Vbox

    # Central finite-difference derivative
    dng_dparam = (ng_plus - ng_minus) / (2 * delta)

    print(f'N_plus  = {N_plus}')
    print(f'N_minus = {N_minus}')
    print(f'ng_plus  = {ng_plus}')
    print(f'ng_minus = {ng_minus}')
    print(f'dng/d{param_to_vary} = {dng_dparam}')

    # Save derivative
    out_table = Table(
        [[dng_dparam]],
        names=[f'dng_d{param_to_vary}']
    )

    output_file = (
       data_dir + f'derivatives/{head}/dng_d{param_to_vary}_{suff}.fits'
    )

    out_table.write(output_file, overwrite=True)

    print(f'Saved derivative to {output_file}')
