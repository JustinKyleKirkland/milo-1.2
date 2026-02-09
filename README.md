## Please cite Milo 1.2.0 as:
Milo, Revision 1.2.0, A. J. Schaefer, M. S. Teynor, N. Wohlgemuth, M. T. Davenport, N. K. Morgan, K. Quirion, L. Carlson, J. Huang, S. L. Pugh, B. O. Grant, R. S. Hamilton, R. Carlsen, D. H. Ess, Brigham Young University, Provo UT, 2026.

### Requirements
#### Python:
Milo is expected to work with Python 3.6+, but will not work with Python 3.5 or older.

#### QM Software:
Milo can interface with Gaussian 16 or 09, ORCA 5 or 6, Psi4, Q-Chem, BAGEL, ASE, or xTB to perform force calculation. See the manual for details on specifying which program you are interfacing with

#### Operating System:
Milo works on both Unix-based and Windows 10+ operating systems through the command line. To install on windows, a C/C++ compiler (e.g. Microsoft Visual Studio) is required.

### Installation Guide
1. On the command line, run `python -m pip install /path/to/milo-1.2.0.tar.gz`
2. It may be helpful to add milo's tools, such as `parse_frequencies.py`, to your path.
These tools might already be in your path. If not, find where milo is installed by running
   ```
   python -c "import os, inspect, milo; print(os.path.dirname(inspect.getfile(milo)))"
   ```
    * On Linux/MacOS, add the output of that, plus '/tools', to your ~/.bashrc or ~/.zsh file (or similar, if using a different shell):
      
        ```sh
        export PATH=$PATH:/output/from/the/above/command/tools
        ```
    * On Windows 10+, search for "Environment Variables" in the Windows Search Bar, and use the GUI to add milo's tools folder to your PATH variable.
3. NOTE: milo must be installed using the same Python you intend to use to run milo.

You are now ready to run your first Milo job.

### Using Milo
To run a Milo job with Gaussian 16 in a Bash environment:
```sh
module load python
module load g16
python -m milo job.in -e g16 > job.out
```

To run a Milo job with ORCA in a Bash environment:
```sh
module load python/3.8`
module load orca`
orca_exe=`which orca`
python -m milo -e $orca_exe job.in > job.out`
```

Interfacing with other programs follows the same pattern: specify the executable with `-e`.
The input file (`job.in` in the above example) should also have the `program` option in the `$job` section.
See the manual for more details.


