#!/apps/python/3.12.2/gcc-11.4.1/bin/python
# -*- coding: utf-8 -*-
"""Create SLURM submission scripts for each .in file in current directory."""

import argparse
import os

template = ("""#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=%CPU%
#SBATCH --cpus-per-task=1
#SBATCH --mem=%MEM%gb
#SBATCH -t %TIME%
#SBATCH --job-name=%JOB_NAME%

echo start time: `date`
echo node: `hostname`
echo job id: $SLURM_JOB_ID
echo submitted from: $SLURM_SUBMIT_DIR

export TEMPORARY_DIR=/tmp/$USER/$SLURM_JOB_ID
echo temp dir: "$TEMPORARY_DIR"
mkdir -p "$TEMPORARY_DIR"
cd "$TEMPORARY_DIR"

function cleanup {
  echo "---"
  echo "Starting clean up"
  for f in "$SLURM_SUBMIT_DIR"/*.{out,xyz,txt}; do
    [ -e $f ] || continue
    cp -vp $f "$SLURM_SUBMIT_DIR"
  done

  mkdir -p "$SLURM_SUBMIT_DIR/com_log_files"
  echo "Archiving .in and .out files"
  tar -cf ${SLURM_JOB_NAME}_${SLURM_JOB_ID}.tar *.{in,out}
  cp -v ${SLURM_JOB_NAME}_${SLURM_JOB_ID}.tar "$SLURM_SUBMIT_DIR/com_log_files"

  cd "$SLURM_SUBMIT_DIR"
  rm -fr "$TEMPORARY_DIR"
  echo "clean up finished at `date`"
}

module load libfabric
module load spack
module load gcc
module load openmpi/4.1
openmpi_lib=`which mpirun | sed 's/bin\\/mpirun/lib/'`
export LD_LIBRARY_PATH=$openmpi_lib:$LD_LIBRARY_PATH
export PATH=/home/quirion/orca_6_0_0:$PATH

orca=`which orca`
python -m milo "$SLURM_SUBMIT_DIR/$SLURM_JOB_NAME.in" -e $orca > "$SLURM_SUBMIT_DIR/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out" &
pid=$!
trap "kill $pid; cleanup; exit 1" TERM SIGTERM KILL SIGKILL
wait $pid

cleanup
""")


def main():
    """Serve as main."""
    parser = argparse.ArgumentParser(description="Make SLURM submission "
                                     "scripts for each .in file.\n")
    parser.add_argument("-t", "--time", required=True,
                        help="Amount of time the submission script should "
                        "request, formatted as HH:MM:SS.")
    parser.add_argument("-m", "--memory", required=True,
                        help="Amount of memory, in GB, the submission script "
                        "should request.")
    parser.add_argument("-p", "--processors", required=True,
                        help="Number of processors the submission script "
                        "should request.")
    parser.add_argument('in_files', nargs='*',
                        help="Milo input file(s). All .in files in current "
                        "directory by default.")
    args = parser.parse_args()

    script = template.replace("%CPU%", args.processors)
    script = script.replace("%MEM%", args.memory)
    script = script.replace("%TIME%", args.time)

    if not args.in_files:
        in_files = [f for f in os.listdir('.') if os.path.isfile(f)
                    and f.endswith('.in')]
    else:
        in_files = args.in_files

    for in_file in in_files:
        basename, ext = os.path.splitext(in_file)
        with open(basename + ".sh", "w") as file:
            file.write(script.replace("%JOB_NAME%", basename))


if __name__ == "__main__":
    main()
