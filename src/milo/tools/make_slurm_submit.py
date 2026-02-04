#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create SLURM submission scripts for each .in file in current directory."""

import argparse
import os

template = ("""#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=%CPU%
#SBATCH --mem=%MEM%G
#SBATCH -t %TIME%
#SBATCH -C 'avx2'

export JOB_NAME=%JOB_NAME%

export TEMPORARY_DIR=/tmp/$SLURM_JOB_ID
export JOB_SOURCE_DIR="$SLURM_SUBMIT_DIR"

function cleanup
{
  echo "---"
  echo "Starting clean up"

  for file in "$TEMPORARY_DIR"/*.{out,xyz,txt,json}; do
    [ -e $file ] || continue
    cp -vp $file "$JOB_SOURCE_DIR"
  done

  mkdir -p "$JOB_SOURCE_DIR/log_files/"
  echo "Archiving .com and .log files"
  tar -cf ${JOB_NAME}_${SLURM_JOB_ID}_gaussian_files.tar *.{com,log}
  cp -v ${JOB_NAME}_${SLURM_JOB_ID}_gaussian_files.tar """
            + """"${JOB_SOURCE_DIR}/log_files/"

  if compgen -G "packmol_*.out" > /dev/null; then
      echo "Archiving Packmol files"
      tar -cf ${JOB_NAME}_${SLURM_JOB_ID}_packmol_files.tar """
            + """packmol*.{xyz,inp,out}
      cp -v ${JOB_NAME}_${SLURM_JOB_ID}_packmol_files.tar """
            + """"${JOB_SOURCE_DIR}/log_files/"
  fi

  cd "$JOB_SOURCE_DIR"
  rm -fr "$TEMPORARY_DIR"

  echo "Clean up finished at `date`"
}

echo "---"
echo "Milo SLURM Diagnostic Information"
echo "---"
echo "Start date and time: `date`"
echo "---"
echo "Nodes assigned:"
cat `/fslapps/fslutils/generate_pbs_nodefile`
echo "---"
echo "Job Source Directory: $JOB_SOURCE_DIR"
echo "Temporary Directory: $TEMPORARY_DIR"
mkdir $TEMPORARY_DIR
cp -v "$JOB_SOURCE_DIR/$JOB_NAME.in" "$TEMPORARY_DIR"
cd "$TEMPORARY_DIR"
echo "---"
echo "Starting Milo run"

module load g16
python -m milo "$JOB_NAME.in" -e g16 > "$JOB_SOURCE_DIR/${JOB_NAME}_${SLURM_JOB_ID}.out" &
pid=$!
# Associate the function "cleanup" with the TERM signal, which is usually
# how jobs get killed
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
    parser.add_argument("--gaussian09", action="store_true",
                        help="Uses 'module load g09' in the submission script,"
                        " instead of 'module load g16' (the default).")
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
        with open(in_file.replace(".in", ".sh"), "w") as file:
            file.write(script.replace("%JOB_NAME%", in_file.split(".")[0]))


if __name__ == "__main__":
    main()
