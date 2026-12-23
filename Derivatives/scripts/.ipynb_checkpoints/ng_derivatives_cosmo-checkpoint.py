from astropy.table import Table
import sys
import numpy as np
import os

if __name__ == '__main__':
    
    root = "/mnt/home/project/csatsangi.chetan/projects"
    data_dir = root + '/Derivatives/'

    print('Initializing cosmological number-density derivative calculation')

    Lbox = 200
    Vbox = Lbox**3

    param_to_vary = sys.argv[1]  # 'Om', 'h', 'ns', or 'As'
    rsd = sys.argv[2].lower() in ['true', '1', 't', 'y', 'yes']

    suff = 'rsd' if rsd else 'real'

    os.makedirs(data_dir + 'derivatives/cosmo', exist_ok=True)

    # Cosmological step sizes
    cosmo_deltas = {
        'Om': 0.01569,
        'ns': 0.048245,
        'h': 0.03368,
        'As': 2.0989e-10,
        'w': 0.5,
        'Ok': 0.05
    }

    if param_to_vary not in cosmo_deltas:
        raise ValueError(
            f"Delta for {param_to_vary} is missing from cosmo_deltas."
        )

    delta = cosmo_deltas[param_to_vary]

    # Load plus and minus catalogues
    print(f'Loading catalogues for {param_to_vary}...')

    centrals_plus = Table.read(
        data_dir + f'var_{param_to_vary}_p2048/centrals_{suff}.fits'
    )
    centrals_minus = Table.read(
        data_dir + f'var_{param_to_vary}_m2048/centrals_{suff}.fits'
    )

    satellites_plus = Table.read(
        data_dir + f'var_{param_to_vary}_p2048/satellites_{suff}.fits'
    )
    satellites_minus = Table.read(
        data_dir + f'var_{param_to_vary}_m2048/satellites_{suff}.fits'
    )

    # Count total galaxies
    N_plus = len(centrals_plus) + len(satellites_plus)
    N_minus = len(centrals_minus) + len(satellites_minus)

    # Calculate number densities
    ng_plus = N_plus / Vbox
    ng_minus = N_minus / Vbox

    print(f'N_plus  = {N_plus}')
    print(f'N_minus = {N_minus}')
    print(f'ng_plus  = {ng_plus}')
    print(f'ng_minus = {ng_minus}')

    # Central finite-difference derivative
    derivative = (ng_plus - ng_minus) / (2 * delta)

    print(f'dng/d{param_to_vary} = {derivative}')

    # Save derivative
    out_table = Table(
        [[derivative]],
        names=[f'dng_d{param_to_vary}']
    )

    output_file = (
        data_dir + f'derivatives/cosmo/dng_d{param_to_vary}_{suff}.fits'
    )

    out_table.write(output_file, overwrite=True)

    print(f'Derivative saved to {output_file}')